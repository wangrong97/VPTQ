# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. --------------------------------------------------------------------------
"""把 DeepSeek-V4-Flash-0731 原生发布格式重生成为稠密 BF16 源 ckpt。

0731 发布格式的权重是块量化的(vendored 模型只支持 BF16 推理,
collect_hessian / run.py / rebuild_bf16 都吃稠密 BF16 —— 旧管线用的
/mnt/share/weight/DeepSeek-V4-Flash-BF16 已不存在,需按本工具重建):

  routed experts(fp4):
    layers.N.ffn.experts.E.{w1,w2,w3}.weight  I8 [out, in//2]  (FP4-E2M1 打包)
    layers.N.ffn.experts.E.{w1,w2,w3}.scale   E8M0 [out, in//32](每行每 32 列)
    → W[r, c] = e2m1(nibble) × 2^(scale[r, c//32] − 127)
  其余 FP8(shared experts / attn 等):
    weight F8E4M3 [out, in],scale E8M0 [⌈out/128⌉, ⌈in/128⌉](128×128 块)
    → W = fp8(weight) × 块尺度展开
  无 scale 的张量(BF16 参数 / hc_* / norm 等):原样复制。

E2M1 打包约定:偶数元素在低 nibble(torch float4_e2m1fn_x2 标准,
与 0731 inference/kernel.py 的 FP4 GEMM 消费格式一致)。
CPU torch 无 fp4x2 的 copy kernel,故用查表手工解码;
--nibble-order 可切换(high = 奇数元素在低 nibble)以备约定不符。

输出:逐 shard 镜像源分片(去掉 .scale 键)+ 重建索引 + config/tokenizer
+ inference/config.json(拷贝)。逐 shard 幂等(.done 标记,被 killer 杀后
重跑即续),并写 rotation.safetensors(wrap 模式仅作启用开关用)。

用法:
  python -m vptq.tools.deepseek_v4.regen_bf16 \
      --src /mnt/share/w00608002/weight/DeepSeek-V4-Flash-0731 \
      --output /mnt/share/w00608002/weights/DeepSeek-V4-Flash-0731-bf16-dense
"""

import argparse
import json
import logging
import os

import torch
from safetensors.torch import load_file, save_file

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("vptq.deepseek_v4.regen_bf16")

_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def decode_fp4(w_i8, high_first=False):
    """(out, in//2) int8 → (out, in) float32。偶元素低 nibble(默认)。"""
    b = w_i8.view(torch.uint8).to(torch.int64)
    lo, hi = b & 0xF, b >> 4

    def val(c):
        v = _E2M1[c & 7]
        return torch.where(c >= 8, -v, v)

    first, second = (val(hi), val(lo)) if high_first else (val(lo), val(hi))
    out = torch.empty(b.shape[0], b.shape[1] * 2, dtype=torch.float32)
    out[:, 0::2] = first
    out[:, 1::2] = second
    return out


def expand_e8m0_1d(scale, n_in, block):
    """E8M0 (out, in//block) → float32 (out, n_in)。"""
    return scale.to(torch.float32).repeat_interleave(block, dim=1)[:, :n_in]


def regen_tensor(name, tensors, high_first):
    """单张量重生成;返回 None 表示丢弃(scale 键)。
    注意 scale 的键是 `<linear>.scale`(如 w1.scale),不是
    `<linear>.weight.scale` —— 参数挂在 Linear 模块上。"""
    if name.endswith(".scale"):
        return None
    w = tensors[name]
    skey = None
    if name.endswith(".weight"):
        skey = name[: -len(".weight")] + ".scale"
    if skey is None or skey not in tensors:
        return w                                   # 原样(BF16/fp32 参数)
    s = tensors[skey]
    if w.dtype in (torch.int8, torch.uint8):
        # routed experts:FP4 打包 + 每 32 列尺度
        n_in = w.shape[1] * 2
        wf = decode_fp4(w, high_first)
        return (wf * expand_e8m0_1d(s, n_in, 32)).to(torch.bfloat16)
    # FP8-E4M3 + 128×128 二维块尺度
    sf = (s.to(torch.float32)
          .repeat_interleave(128, 0)
          .repeat_interleave(128, 1))[: w.shape[0], : w.shape[1]]
    return (w.to(torch.float32) * sf).to(torch.bfloat16)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--src", required=True, help="0731 发布目录")
    p.add_argument("--output", required=True, help="输出目录(自动创建)")
    p.add_argument("--nibble-order", default="low",
                   choices=["low", "high"],
                   help="偶数元素所在 nibble(默认 low,torch 标准)")
    p.add_argument("--shards", default=None,
                   help="只处理指定 shard(逗号分隔;调试用)")
    args = p.parse_args()
    high_first = args.nibble_order == "high"

    idx_path = os.path.join(args.src, "model.safetensors.index.json")
    with open(idx_path) as f:
        index = json.load(f)
    wm = index["weight_map"]
    shards = sorted(set(wm.values()))
    if args.shards:
        shards = [s for s in shards if s in set(args.shards.split(","))]

    os.makedirs(args.output, exist_ok=True)
    state_dir = os.path.join(args.output, ".regen_done")
    os.makedirs(state_dir, exist_ok=True)

    new_wm = {}
    for shard in shards:
        marker = os.path.join(state_dir, shard + ".done")
        if os.path.exists(marker):
            logger.info("skip %s (done)", shard)
        else:
            tensors = load_file(os.path.join(args.src, shard))
            out = {}
            for name in tensors:
                t = regen_tensor(name, tensors, high_first)
                if t is not None:
                    out[name] = t
            tmp = os.path.join(args.output, shard + ".tmp")
            save_file(out, tmp)
            os.replace(tmp, os.path.join(args.output, shard))
            with open(marker, "w") as f:
                f.write(str(len(out)))
            logger.info("regen %s:%d tensors(源 %d)", shard, len(out),
                        len(tensors))
            del tensors, out
    # 重建索引
    for name, shard in wm.items():
        if name.endswith(".scale"):
            continue
        new_wm[name] = shard
    with open(os.path.join(args.output,
                           "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": index.get("metadata", {}),
                   "weight_map": new_wm}, f)
    # sidecars
    for f_ in ("config.json", "generation_config.json",
               "tokenizer.json", "tokenizer_config.json",
               "configuration.json"):
        src = os.path.join(args.src, f_)
        if os.path.exists(src):
            os.system(f"cp '{src}' '{args.output}/'")
    inf = os.path.join(args.output, "inference")
    os.makedirs(inf, exist_ok=True)
    # config 只保留 vendored ModelArgs 认识的字段(0731 官方 config 带
    # dspark_* 等新键,vendored ModelArgs 不认识会直接 TypeError)
    try:
        import dataclasses
        import sys
        sys.path.insert(0, os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
        from vptq.tools.deepseek_v4.model import ModelArgs
        known = {f.name for f in dataclasses.fields(ModelArgs)}
        cfg = json.load(open(os.path.join(args.src,
                                          "inference/config.json")))
        drop = [k for k in cfg if k not in known]
        for k in drop:
            cfg.pop(k)
        json.dump(cfg, open(os.path.join(inf, "config.json"), "w"),
                  indent=1)
        if drop:
            logger.info("config 已剔除 vendored 不识别的键:%s", drop)
    except Exception as err:  # noqa: BLE001
        logger.warning("config 过滤失败(%s),退回原样拷贝", err)
        os.system(f"cp '{args.src}/inference/config.json' '{inf}/'")
    # rotation.safetensors(wrap 模式只作启用开关;写入真实派生矩阵备查)
    from safetensors.torch import save_file as st_save
    from vptq.tools.quantize.hadamard import wrap_rotation
    st_save({"global_rotation": wrap_rotation(4096)},
            os.path.join(args.output, "rotation.safetensors"))
    n_scale = sum(1 for k in wm if k.endswith(".scale"))
    logger.info("完成:%d 张量(丢弃 %d 个 scale),索引已重建 → %s",
                len(new_wm), n_scale, args.output)


if __name__ == "__main__":
    main()
