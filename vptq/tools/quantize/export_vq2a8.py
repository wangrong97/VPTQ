# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. --------------------------------------------------------------------------
"""Export VPTQ tile 方案量化产物 → vq2_mixed_gs32 source-v3 checkpoint。

输入:源 BF16 ckpt + run.py 的量化产物(.parts / quant_layer 文件)+
     fallback_list.json(full / down_only)。
输出:vllm-ascend(work/eplb/vllm-ascend,vq2a8 分支)可直接部署的
     source-v3 目录(再经 tools/repack_vq2a8_non_routed.py --quantize-fp8
     即为最终交付格式)。

v3 契约(与 vllm_ascend/quantization/methods/w2a8/vq2a8_gs32_format.py
及参考 checkpoint ...-vq2a8-mixed-gs32-repack 逐字段核对):

  layer_NN.safetensors(顶层平铺,1103 布局:完整层混装)
    layers.N.ffn.experts.E.w13.packed_indices  U8   [N/32, K/16, 16, 8]
    layers.N.ffn.experts.E.w13.codebooks       F8E4M3 [N/32, K/32, 16, 2]
    layers.N.ffn.experts.E.w13.out_dim_scale   U64  [N](低 32 位 = fp32 位型,
                                                 尾数低 13 位为 0,scale13zero)
    (w2 同理;回退专家字段为 weight U8 [N,K/2] + scale E8M0 [N,K/32])
    layers.N.attn.* / ffn.shared_experts.* / ffn.gate.* / *_norm.weight /
    hc_* / attn_sink / ape —— 该层非路由张量(原 dtype 原字节混装)
  non_routed.safetensors           全局 6 张(embed/head/norm/hc_head)
  model.safetensors.index.json     根索引(层张量→layer_NN,全局→non_routed)
  config.json(quantization_config: vq2a8 / v3)+ experts.json(回退摘要)

布局映射(本仓库 tile 方案 → v3):
  * 我们的 tile 枚举是 group-major(K-major):tile = k_tile*(N/32)+n_tile;
    v3 是 N-major —— permute 完成;
  * w13 = w1(gate)tiles 在前 + w3(up)tiles 在后 = natural_gate_then_up;
  * packed_indices(spec 3.1 竖条约定,与 native DecodeW2Lut 逐位一致):
    字节 [k16, ki, b] 的低 nibble 查行对 2b(行 4b..4b+1)、高 nibble 查
    行对 2b+1(行 4b+2..4b+3),列 j = 16*k16 + ki —— 一字节覆盖同一输入
    列上连续 4 个输出行;ki 是块内输入列、b 是行方向字节偏移;
  * out_dim_scale = QuantizedWeight.row_scale(fp32 位型放 int64 低 32 位);
  * 回退专家(absorbed 路线):W 已在吸收基,直接 MXFP4 ceil_x(7.25)编码;
    rest/fallback 全部取自 --ckpt 吸收版 ckpt(attention 等已折叠旋转)。

自检(--self-check k):抽样专家用「v3 字段→稠密」对比
「QuantizedWeight→稠密」参考解码 —— 信息相同,必须逐位一致(验证布局
数学)。上线前仍建议跑 vllm 侧 tools/inspect_vq2a8_checkpoint.py +
1 token 冒烟(核对 nibble 顺序 / E8M0 偏置两侧约定一致)。
"""

import argparse
import json
import logging
import os
import re

import torch
from safetensors.torch import load_file, save_file

from vptq.tools.quantize.hadamard import apply_wrap_rotation  # noqa: F401(absorbed 路线不再使用,保留导入以防外部引用)
from vptq.tools.quantize.mxfp4_ceilx import mxfp4_ceilx_encode

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("vptq.quantize.export_vq2a8")

V = 2           # tile 方案向量长(v3 codebooks 末维)
TILE = 32

# DeepSeek-V4-Flash 投影几何(N=out 行,K=in 列)
PROJ = {
    "w13": (("w1", "w3"), 2 * 2048, 4096),   # gate 行在前,up 行在后
    "w2": (("w2",), 4096, 2048),
}


# ---------------------------------------------------------------- 加载
def load_quant_weights(quant_dir, layer, expert):
    """读某专家 w1/w2/w3 的 QuantizedWeight:专家分片 .parts 目录优先
    (run.py 按 expert-range 分片:quant_layer_XXXX_e{lo}_{hi}.parts,
    文件名带 .weight),合并的 quant_layer_XXXX.pt 兜底。"""
    import glob
    # 找到含该专家的分片目录(expert ∈ [e_lo, e_hi))
    cand = None
    for d in sorted(glob.glob(
            os.path.join(quant_dir, f"quant_layer_{layer:04d}_e*_*.parts"))):
        m = re.search(r"_e(\d+)_(\d+)\.parts$", d)
        if m and int(m.group(1)) <= expert < int(m.group(2)):
            cand = d
            break
    merged_path = os.path.join(quant_dir, f"quant_layer_{layer:04d}.pt")
    blob = None
    if cand:
        blob = {}
        for w in ("w1", "w2", "w3"):
            # parts 落盘文件名带 .weight(run.py: short=ffn.experts.N.wX.weight)
            pf = os.path.join(cand, f"ffn.experts.{expert}.{w}.weight.pt")
            if os.path.exists(pf):
                blob[w] = torch.load(pf, weights_only=False, mmap=True)
    elif os.path.exists(merged_path):
        blob = torch.load(merged_path, weights_only=False, mmap=True)
    if not blob:
        raise SystemExit(f"缺少量化产物:layer {layer} expert {expert}")
    return blob


def _read_bf16(wmap, ckpt, key):
    from safetensors import safe_open
    with safe_open(os.path.join(ckpt, wmap[key]),
                   framework="pt") as f:
        return f.get_tensor(key).float()


# ---------------------------------------------------------------- vq2 字段
def _nibble_pack(idx_tp):
    """idx_tp (32 列, 16 行对) uint16 4bit → (2, 16, 8) 字节。

    spec 3.1 竖条约定(native DecodeW2Lut 同款):字节 [half, ki, b] 的
    低 nibble = 行对 2b、高 nibble = 行对 2b+1;列 j = 16*half + ki,
    即一字节覆盖同一输入列上连续 4 个输出行。"""
    x = idx_tp.to(torch.int32)                  # (cols=32, nvec=16)
    lo = x[:, 0::2]                             # 行对 0,2,…,14
    hi = x[:, 1::2]                             # 行对 1,3,…,15
    byte = (lo | (hi << 4)).to(torch.uint8)     # (32 列, 8 字节)
    return byte.reshape(2, 16, 8)               # 列 0..15 → half 0


def _vq_fields(qw_list, n_in):
    """qw_list:沿 N 维拼接的 QuantizedWeight 列表。
    返回 (codebooks, packed_indices, out_dim_scale),N-major tile。"""
    k_tiles = n_in // TILE
    cb_grids, pk_grids, scales = [], [], []
    for qw in qw_list:
        T, k, v = qw.centroids.shape
        if v != V or k != 16:
            raise SystemExit(f"tile 方案不匹配:k={k} v={v}(要求 16/{V})")
        n_tiles = T // k_tiles
        if n_tiles * k_tiles != T:
            raise SystemExit(f"tile 数 {T} 不能整除 {k_tiles} 列组")
        cb = qw.centroids.view(k_tiles, n_tiles, k, v)   # K-major 网格
        cb_grids.append(cb)
        per = torch.stack([
            _nibble_pack(qw.indices[t]) for t in range(T)
        ])                                                # (T,2,16,8) 字节
        pk_grids.append(per.view(k_tiles, n_tiles, 2, 16, 8))
        s = qw.row_scale
        if s is None or not bool((s > 0).all()):
            raise SystemExit("row_scale 缺失或非正(需要 --row-fp8)")
        scales.append(s.float())
    codebooks = torch.cat(cb_grids, dim=1).permute(
        1, 0, 2, 3).contiguous()            # (N/32, K/32, 16, 2)
    # spec 3.1:每 k32 tile 的 32 列拆成两个 k16 存储块(half 0/1),
    # 块内 [ki, b]:ki 块内输入列,b 行方向字节偏移
    packed = torch.cat(pk_grids, dim=1).permute(
        1, 0, 2, 3, 4)                      # (N/32, k_tiles, 2, 16, 8)
    n_t = packed.shape[0]
    packed = packed.reshape(n_t, k_tiles * 2, 16, 8).contiguous()
    # (N/32, K/16, 16, 8)
    scale = torch.cat(scales)
    ods = _scale_to_u64(scale)
    return codebooks, packed, ods


def _scale_to_u64(scale):
    """fp32 scale → uint64(低 32 位 = fp32 位型,高位 0)。

    契约(repack U64 + vq2a8_gs32 ABI scale13zero):FP32 尾数低 13 位
    必须为 0 —— truncate 不进位(官方 20261113 导出同款,
    `uint64 & 0xFFFFFFFFFFFFE000`,最大相对偏差 ~0.08%)。
    先 & 0xFFFFFFFF 去掉 int32 符号扩展,再清低 13 位。
    """
    ods = (scale.view(torch.int32).to(torch.int64)
           & 0xFFFFFFFF & ~0x1FFF).to(torch.uint64)
    if bool((ods.view(torch.int64) >> 32).any()):
        raise SystemExit("scale 位型越界")
    return ods


def _u64_to_scale(ods):
    return (ods & 0xFFFFFFFF).to(torch.int32).view(torch.float32)


def _mxfp4_fields(W):
    """W:吸收域 (out,in) fp32 → MXFP4 ceil_x 编码(absorbed 路线:权重已在
    旋转基,不再做任何旋转)。"""
    codes, scale = mxfp4_ceilx_encode(W.detach().float())
    return codes.contiguous(), scale.contiguous()


# ---------------------------------------------------------------- 自检解码
def _decode_vq(cb, pk, ods, n_out, n_in):
    """自检解码(spec 3.1 竖条):v3 字段 → 稠密(乘回 row_scale)。

    字节 (k16, ki, b):低 nibble 查行对 2b(行 4b..4b+1),高 nibble 查
    行对 2b+1(行 4b+2..4b+3),列 j = 16*k16 + ki;与 native
    DecodeW2Lut 的布局逐位一致。"""
    out = torch.empty(n_out, n_in, dtype=torch.float32)
    b = pk.long()
    lo = b & 0xF
    hi = b >> 4
    for n in range(pk.shape[0]):
        for k16 in range(pk.shape[1]):
            lut = cb[n, k16 // 2].float()     # (16 码字, 2)
            v_lo = lut[lo[n, k16]]            # (ki, b, 2)
            v_hi = lut[hi[n, k16]]
            tile = torch.empty(TILE, 16)
            tile[0::4] = v_lo[:, :, 0].t()   # (b, ki)
            tile[1::4] = v_lo[:, :, 1].t()
            tile[2::4] = v_hi[:, :, 0].t()
            tile[3::4] = v_hi[:, :, 1].t()
            out[n * TILE:(n + 1) * TILE,
                16 * k16:16 * k16 + 16] = tile
    return out * _u64_to_scale(ods)[:, None]


def _decode_ref(qw_list, n_in):
    """参考解码:直接从 QuantizedWeight(K-major,行对主序)。"""
    k_tiles = n_in // TILE
    parts = []
    for qw in qw_list:
        T = qw.indices.shape[0]
        n_tiles = T // k_tiles
        m = torch.empty(n_tiles * TILE, n_in, dtype=torch.float32)
        for t in range(T):
            k_t, n_t = t // n_tiles, t % n_tiles
            vals = qw.centroids[t].float()[
                qw.indices[t].long()]                     # (cols,nvec,v)
            m[n_t * TILE:n_t * TILE + TILE,
              k_t * TILE:(k_t + 1) * TILE] = \
                vals.permute(1, 2, 0).reshape(TILE, TILE)
        parts.append(m * qw.row_scale.float()[:, None])
    return torch.cat(parts, 0)


# ---------------------------------------------------------------- 主流程
def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ckpt", required=True)
    p.add_argument("--quant-dir", required=True)
    p.add_argument("--fallback-list", required=True)
    p.add_argument("--output", required=True, help="全新目录(不可已存在)")
    p.add_argument("--layer-range", default="0:43")
    p.add_argument("--self-check", type=int, default=3,
                   help="抽样自检的专家数(0 关闭)")
    args = p.parse_args()

    from vptq.tools.deepseek_v4.loader import ShardedWeightLoader
    wmap = ShardedWeightLoader(args.ckpt).weight_map

    with open(args.fallback_list, encoding="utf-8") as f:
        fb = json.load(f)
    full = {tuple(x) for x in fb["full"]}
    down = {tuple(x) for x in fb["down_only"]}

    lo, hi = (int(x) for x in args.layer_range.split(":"))
    if os.path.exists(args.output):
        raise SystemExit(f"{args.output} 已存在;请换全新目录")
    # 1103 布局:顶层平铺完整层文件(专家 + 该层非路由张量混装),
    # 全局张量单独 non_routed.safetensors;不再拆 vq2_mixed_gs32/ 与 rest/
    os.makedirs(args.output)

    per_layer, global_rest = _plan_rest(wmap)
    index = {}
    counts = {"w13_vq": 0, "w13_mxfp4": 0, "w2_vq": 0, "w2_mxfp4": 0}
    mx_by_layer = {}      # layer -> {"w13_mxfp4": [...], "w2_mxfp4": [...]}
    n_check = 0
    torch.manual_seed(0)

    for layer in range(lo, hi):
        tensors = {}
        layer_rel = f"layer_{layer:02d}.safetensors"
        for name, _shard in per_layer.get(layer, []):
            tensors[name] = _read_raw(wmap, args.ckpt, name)
            index[name] = layer_rel      # 混装张量同步进根索引
        mx_by_layer.setdefault(layer, {"w13_mxfp4": [], "w2_mxfp4": []})
        for e in range(256):
            qws = load_quant_weights(args.quant_dir, layer, e)
            is_full = (layer, e) in full
            is_down = (layer, e) in down
            for proj, (mats, n_out, n_in) in PROJ.items():
                base = f"layers.{layer}.ffn.experts.{e}.{proj}"
                use_mx = is_full or (is_down and proj == "w2")
                if use_mx:
                    W = torch.cat([
                        _read_bf16(
                            wmap, args.ckpt,
                            f"layers.{layer}.ffn.experts.{e}.{m}.weight")
                        for m in mats], dim=0)
                    codes, scale = _mxfp4_fields(W)
                    tensors[f"{base}.weight"] = codes
                    tensors[f"{base}.scale"] = scale
                    counts[f"{proj}_mxfp4"] += 1
                    if is_full:
                        mx_by_layer[layer]["w13_mxfp4"].append(e)
                    mx_by_layer[layer]["w2_mxfp4"].append(e)
                    for f_ in ("weight", "scale"):
                        index[f"{base}.{f_}"] = layer_rel
                else:
                    qw_list = [qws[m] for m in mats]
                    cb, pk, ods = _vq_fields(qw_list, n_in)
                    tensors[f"{base}.codebooks"] = cb.to(
                        torch.float8_e4m3fn)
                    tensors[f"{base}.packed_indices"] = pk
                    tensors[f"{base}.out_dim_scale"] = ods
                    # 不写 perm(量化无列置换;repack 拒绝 perm 字段)
                    counts[f"{proj}_vq"] += 1
                    for f_ in ("codebooks", "packed_indices",
                               "out_dim_scale"):
                        index[f"{base}.{f_}"] = layer_rel
                    if (n_check < args.self_check
                            and torch.rand(1).item() < 3 / 256):
                        got = _decode_vq(cb, pk, ods, n_out, n_in)
                        ref = _decode_ref(qw_list, n_in)
                        err = (got - ref).abs().max().item()
                        if err > 1e-3:
                            raise SystemExit(
                                f"self-check FAILED L{layer}E{e}{proj}: "
                                f"max|Δ|={err}")
                        logger.info(
                            "self-check OK L%d E%d %s:max|Δ|=%.2e",
                            layer, e, proj, err)
                        n_check += 1
        save_file(
            tensors,
            os.path.join(args.output, layer_rel),
            metadata={"format_version": "3", "layer": str(layer),
                      "format": "vq2_mixed_gs32_source",
                      "quant_method": "vq2a8",
                      "row_order": "natural_gate_then_up"})
        logger.info("layer %d:%d tensors → %s",
                    layer, len(tensors), layer_rel)

    n_rest = _write_globals(args, wmap, index, global_rest)
    _write_sidecars(args, index, counts, mx_by_layer, full, down)
    logger.info("完成:counts=%s,non_routed %d 张,自检 %d 项",
                counts, n_rest, n_check)


def _plan_rest(wmap):
    """非路由张量按层分组(1103 布局)。

    layers.N.* → 并入 layer_NN.safetensors;无层前缀的全局张量
    (embed/head/norm/hc_head 等 6 张)→ non_routed.safetensors。
    """
    per_layer, globals_ = {}, []
    for name, shard in wmap.items():
        if re.search(r"ffn\.experts\.\d+\.", name):
            continue
        if name.startswith("mtp."):
            continue   # MTP(DSpark 投机解码草稿头)不入 v3,与 1103 一致
        m = re.match(r"layers\.(\d+)\.", name)
        if m:
            per_layer.setdefault(int(m.group(1)), []).append((name, shard))
        else:
            globals_.append((name, shard))
    return per_layer, globals_


_SHARD_HANDLES = {}


def _read_raw(wmap, ckpt, key):
    """按原 dtype 原字节读取(rest 张量保持 BF16/F32,不转 float)。

    shard 句柄缓存(≤48 个 mmap,常驻):避免同层张量反复 safe_open
    同一分片 —— NFS 上重复打开大文件是混装导出的主要瓶颈。
    """
    from safetensors import safe_open
    path = os.path.join(ckpt, wmap[key])
    handle = _SHARD_HANDLES.get(path)
    if handle is None:
        handle = safe_open(path, framework="pt")
        _SHARD_HANDLES[path] = handle
    return handle.get_tensor(key)


def _write_globals(args, wmap, index, global_rest):
    """全局张量(无层前缀)→ non_routed.safetensors(与 1103 一致)。"""
    out = {n: _read_raw(wmap, args.ckpt, n) for n, _ in global_rest}
    save_file(out, os.path.join(args.output, "non_routed.safetensors"))
    for n in out:
        index[n] = "non_routed.safetensors"
    return len(out)


def _write_sidecars(args, index, counts, mx_by_layer, full, down):
    out = args.output
    # experts.json:MXFP4 回退布局摘要(与 1103 同款;loader 不读,纯记录)
    experts = {
        "format": "vq2_mixed_gs32_source",
        "format_version": 3,
        "w13_row_order": "natural_gate_then_up",
        "note": "Expert identity is the id in the tensor name. "
                "This list is only a summary.",
        "n_full": len(full),
        "n_down_only": len(down),
        "layers": {str(layer): {
            "w13_mxfp4": sorted(mx_by_layer[layer]["w13_mxfp4"]),
            "w2_mxfp4": sorted(mx_by_layer[layer]["w2_mxfp4"]),
        } for layer in sorted(mx_by_layer)},
    }
    with open(os.path.join(out, "experts.json"), "w") as f:
        json.dump(experts, f, indent=1)
    with open(os.path.join(out, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": 0},
                   "weight_map": index}, f)
    with open(os.path.join(args.ckpt, "config.json"),
              encoding="utf-8") as f:
        cfg = json.load(f)
    # 剔除 MTP 段的 compress_ratios(源 ckpt 含 3 个 DSpark MTP 模块,
    # ratios 长度 46 > num_hidden_layers 43;repack 只支持主模型 43 段)
    ratios = cfg.get("compress_ratios")
    n_layers = cfg.get("num_hidden_layers")
    if ratios and n_layers and len(ratios) > n_layers:
        cfg["compress_ratios"] = ratios[:n_layers]
    cfg["quantization_config"] = {"quant_method": "vq2a8",
                                  "format": "vq2_mixed_gs32_source",
                                  "format_version": 3}
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    for f_ in ("tokenizer.json", "tokenizer_config.json",
               "generation_config.json"):
        src = os.path.join(args.ckpt, f_)
        if os.path.exists(src):
            os.system(f"cp '{src}' '{out}/'")


if __name__ == "__main__":
    main()
