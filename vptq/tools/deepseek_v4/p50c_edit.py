# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. --------------------------------------------------------------------------
"""p50c OverThinking 抑制权重编辑 —— DeepSeek-V4-Flash(Ascend NPU)适配版。

依《OverThinking抑制算法.md》(p50c) 的五步闭式编辑,适配本仓库的
vendored 原生模型(vptq/tools/deepseek_v4/model.py):

  collect: 8 条前缀对齐探针(4 对:偶=有效续写, 奇=重复续写)逐条
           teacher-forced 前向(streamed_forward,带 act-ckpt 断点续跑);
           钩子只保留尾窗均值 —— 每层:
             ffn_in[ℓ]  MoE 输入(ffn_norm 后的单副本残差, d 维)
             ffn_out[ℓ] MoE 输出(y, d 维, 即该层 FFN 的写入)
             w2in       每个被路由专家 + 共享专家的 w2(down_proj)输入
                        尾窗均值(MoE 用 torch.where 升序取行,位置可精确恢复)
  score:  纯 CPU。δ = 四对(重复−有效)尾窗均值差;
          u_ℓ = unit(δ_ffn_in[ℓ+1])(读到本层写入的状态;HC 混合后的近似,
          --u-source own_out 可切换为该层自身输出方向);
          目标打分 q = u·(W₂·Δa)(Δa 为 w2 输入的 T_u 配对差),取最大 L 个
          (目标 = (层, 专家) 或共享专家);
  edit:   s_j = Δa_j(T_s 窗)·(uᵀW₂[:,j]),每目标 TopK k 列,
          W₂ ← W₂ − α·u·cᵀ (c = mask ⊙ uᵀW₂);产物落盘 safetensors,
          --patch 可原地改写 ckpt 分片(先备份)。

与量化管线的关系:rebuild_bf16(wrap 模式)产出的部署权重已折回原始坐标
系 —— 本工具在原始坐标系闭环(测量与编辑同一份权重),无需处理旋转;
编辑部署 BF16 后无需再量化。若编辑源 ckpt,则需重跑量化管线。

MoE 现实:routed 专家只在被路由到尾窗时才有统计,配对缺一边即弃该对
(pair_mask);共享专家恒有全量 token。这天然把目标集中在重复尾巴上
真正活跃的专家。

用法:
  python -m vptq.tools.deepseek_v4.p50c_edit collect \
      --ckpt /mnt/share/weight/DeepSeek-V4-Flash-BF16 \
      --probes probes.json --work-dir ./p50c_work \
      --residency map --devices npu:0,...,npu:7
  python -m vptq.tools.deepseek_v4.p50c_edit score  --ckpt ... --work-dir ...
  python -m vptq.tools.deepseek_v4.p50c_edit edit   --ckpt ... --work-dir ... [--patch]
"""

import argparse
import json
import logging
import os
import re

import torch

from vptq.tools.deepseek_v4.loader import build_model, streamed_forward

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("vptq.deepseek_v4.p50c")

RE_ROUTED = re.compile(r"layers\.(\d+)\.ffn\.experts\.(\d+)\.w2\.weight$")
RE_SHARED = re.compile(r"layers\.(\d+)\.ffn\.shared_experts\.w2\.weight$")


# =========================================================================
# 阶段 1:测量
# =========================================================================
def load_probes(path):
    with open(path, encoding="utf-8") as f:
        pairs = json.load(f)["pairs"]
    seqs = []            # 交错:i=2p 有效, i=2p+1 重复
    for p in pairs:
        seqs.append(p["prefix"] + p["valid"])
        seqs.append(p["prefix"] + p["repeat"])
    return seqs


class ProbeCollector:
    """单条序列前向期间,按层缓存尾窗均值;on_layer_done 落盘部分结果。"""

    def __init__(self, model, tu, ts, n_i):
        self.tu, self.ts, self.n_i = tu, ts, n_i
        self.per_layer = {}          # layer_idx -> dict
        self.gate_idx = {}           # layer_idx -> (T, topk) 最近一次路由
        self.handles = []
        self._attach(model)

    def _attach(self, model):
        for li, layer in enumerate(model.layers):
            ffn = layer.ffn
            self.handles.append(
                ffn.register_forward_pre_hook(self._mk_ffn_in(li))
            )
            self.handles.append(ffn.register_forward_hook(self._mk_ffn_out(li)))
            self.handles.append(
                ffn.gate.register_forward_hook(self._mk_gate(li))
            )
            shared_w2 = ffn.shared_experts.w2
            self.handles.append(
                shared_w2.register_forward_pre_hook(self._mk_w2(li, "shared"))
            )
            for ei, expert in enumerate(ffn.experts):
                if expert is None:
                    continue
                self.handles.append(
                    expert.w2.register_forward_pre_hook(self._mk_w2(li, ei))
                )

    # ---- 基础小工具 ----
    def _tail_mean(self, x, win):
        """x: (T, m) 已展平的激活;取真实长度 n_i 的最后 win 个 token。"""
        w = min(win, self.n_i)
        return x[self.n_i - w:].float().mean(0).cpu()

    def _mk_ffn_in(self, li):
        def hook(_m, args):
            x = args[0]                    # (1, T, d)
            self._cur_ffn_in = self._tail_mean(x[0], self.tu)
        return hook

    def _mk_ffn_out(self, li):
        def hook(_m, _args, out):
            y = out                        # (1, T, d)
            self._cur_ffn_out = self._tail_mean(y[0], self.tu)
        return hook

    def _mk_gate(self, li):
        def hook(_m, _args, output):
            weights, indices = output      # (T, topk) gate 返回
            self.gate_idx[li] = indices.detach()
        return hook

    def _mk_w2(self, li, key):
        def hook(_m, args):
            x = args[0]                    # (n_tok, m)
            if key == "shared":
                pos = torch.arange(x.shape[0], device=x.device)
            else:
                idx = self.gate_idx.get(li)
                if idx is None:
                    return
                pos = (idx == key).nonzero().flatten()   # 升序 = MoE 取行序
                if x.shape[0] != pos.numel():
                    return                 # 行序不符(理论不发生),放弃
            rec = self._cur_w2.setdefault(key, {})
            for name, win in (("tu", self.tu), ("ts", self.ts)):
                wm = pos >= (self.n_i - min(win, self.n_i))
                if wm.any():
                    rec[name] = x[wm].float().mean(0).cpu()
        return hook

    # ---- streamed_forward 回调:每层结束把该层统计归档 ----
    def on_layer_start(self, li):
        self._cur_ffn_in = None
        self._cur_ffn_out = None
        self._cur_w2 = {}

    def on_layer_done(self, li):
        self.per_layer[li] = {
            "ffn_in": self._cur_ffn_in,
            "ffn_out": self._cur_ffn_out,
            "w2": self._cur_w2,
        }


def phase_collect(args):
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    seqs = load_probes(args.probes)
    os.makedirs(args.work_dir, exist_ok=True)
    done = [i for i in range(len(seqs))
            if os.path.exists(f"{args.work_dir}/probe_{i:02d}.pt")]
    todo = [i for i in range(len(seqs)) if i not in done]
    if not todo:
        logger.info("全部 %d 条探针已采集", len(seqs))
        return
    logger.info("待采集序列:%s(已完成 %s)", todo, done or "无")

    try:
        tok = AutoTokenizer.from_pretrained(args.ckpt)
    except Exception as err:  # noqa: BLE001
        logger.warning("AutoTokenizer 失败(%s),回退 tokenizer.json", err)
        tok = PreTrainedTokenizerFast(
            tokenizer_file=os.path.join(args.ckpt, "tokenizer.json"))

    device = torch.device(args.device if args.residency == "map" else "cpu")
    model = build_model(args.ckpt, max_seq_len=args.max_seq_len,
                        device=str(device))
    if args.residency == "map":
        devices = [torch.device(d.strip()) for d in args.devices.split(",")]
        n_layers = len(model.layers)
        base, rem = divmod(n_layers, len(devices))
        start = 0
        for di, dev in enumerate(devices):
            cnt = base + (1 if di < rem else 0)
            for i in range(start, start + cnt):
                model.layers[i].to(dev)
            start += cnt
        model.embed.to(devices[-1])
    elif args.residency != "cpu":
        # stream 模式:build_model 已持有 keepalive 设备
        pass

    for i in todo:
        ids = tok(seqs[i], return_tensors=None).input_ids
        n_i = len(ids)
        if n_i < max(args.tu, args.ts):
            # 显式失败:静默跳过会让外层看门狗永远凑不齐 8 条
            raise SystemExit(
                f"探针序列 {i} 长度 {n_i} < 窗口 max("
                f"{args.tu},{args.ts});请修 probes.json")
        samples = torch.tensor([ids], dtype=torch.long)
        act_ckpt = f"{args.work_dir}/act_ckpt_{i:02d}.pt"
        partial = f"{args.work_dir}/probe_{i:02d}.partial.pt"
        col = ProbeCollector(model, args.tu, args.ts, n_i)
        # 断点续跑:act ckpt 恢复到层 k 时,k 之前的统计从 partial 取
        prior = {}
        if os.path.exists(partial):
            try:
                prior = torch.load(partial, weights_only=False)
            except Exception as err:  # noqa: BLE001
                logger.warning("partial 不可读(%s),忽略", err)
        col.prior = prior          # partial 落盘 = prior ∪ 本次已完成的层
        streamed_forward(
            model, samples, torch.device(args.device),
            residency=args.residency, batch_size=1,
            on_layer_start=col.on_layer_start,
            on_layer_done=lambda li, c=col, p=partial: _save_partial(c, li, p),
            act_ckpt_path=act_ckpt,
        )
        merged = dict(prior)
        merged.update(col.per_layer)
        max_li = max(merged)
        payload = {
            "n_i": n_i,
            "ffn_in": torch.stack(
                [merged[li]["ffn_in"] for li in range(max_li + 1)]),
            "ffn_out": torch.stack(
                [merged[li]["ffn_out"] for li in range(max_li + 1)]),
            "w2": {li: merged[li]["w2"] for li in range(max_li + 1)},
        }
        tmp = f"{args.work_dir}/probe_{i:02d}.pt.tmp"
        torch.save(payload, tmp)
        os.replace(tmp, f"{args.work_dir}/probe_{i:02d}.pt")
        for f in (partial, act_ckpt):
            if os.path.exists(f):
                os.remove(f)
        logger.info("序列 %d 采集完成(n_i=%d)", i, n_i)


def _save_partial(col, li, path):
    # on_layer_done 已把该层统计归档进 col.per_layer;落盘 = prior ∪ 本次
    # 已完成层(若只存本次,断点再被杀会丢掉 act-ckpt 之前层的统计)
    if col.per_layer.get(li) is None:
        return
    merged = dict(getattr(col, "prior", {}))
    merged.update(col.per_layer)
    tmp = path + ".tmp"
    torch.save(merged, tmp)
    os.replace(tmp, path)


def _gather(rows):
    """rows: list of (m,) 张量或 None → (x, pair_mask)。
    全齐 → (stack, None);有缺 → NaN 占位 + 有效对掩码;全缺 → (None, None)。"""
    if len(rows) % 2:                      # 奇数行:末行无配对,弃之
        rows = rows[:-1]
    if all(r is not None for r in rows):
        return torch.stack(rows), None
    valid = torch.tensor([r is not None for r in rows])
    pm = valid[0::2] & valid[1::2]
    if not pm.any():
        return None, None
    ref = next(r for r in rows if r is not None)
    x = torch.full((len(rows), ref.numel()), float("nan"))
    for i, r in enumerate(rows):
        if r is not None:
            x[i] = r
    return x, pm


# =========================================================================
# 权重读取(score/edit 共用;只打开需要的分片)
# =========================================================================
def _weight_map(ckpt_dir):
    from vptq.tools.deepseek_v4.loader import ShardedWeightLoader
    return ShardedWeightLoader(ckpt_dir).weight_map


def read_w2(weight_map, ckpt_dir, key):
    from safetensors import safe_open
    shard = weight_map[key]
    with safe_open(os.path.join(ckpt_dir, shard),
                   framework="pt", device="cpu") as f:
        return f.get_tensor(key).float()     # (d, m) = (4096, 2048)


# =========================================================================
# 阶段 2:打分
# =========================================================================
def paired_diff(x, pair_mask=None):
    """x: (n_seq, ...);偶=有效,奇=重复。返回 (奇−偶) 等权平均或 None。"""
    d = x[1::2] - x[0::2]
    if pair_mask is not None:
        d = d[pair_mask]
        if d.shape[0] == 0:
            return None
    return d.mean(0)


def _w2_rec(probe, li, kind, ei):
    """取某探针在某层的 w2 输入统计;兼容 int/str 两种 dict key。"""
    layer = probe["w2"].get(li, probe["w2"].get(str(li), {}))
    if kind == "shared":
        return layer.get("shared")
    return layer.get(ei, layer.get(str(ei)))


def phase_score(args):
    n_seq = len(json.load(open(args.probes, encoding="utf-8"))["pairs"]) * 2
    probes = []
    for i in range(n_seq):
        p = f"{args.work_dir}/probe_{i:02d}.pt"
        if not os.path.exists(p):
            raise SystemExit(f"缺少 {p};先跑 collect")
        probes.append(torch.load(p, weights_only=False, mmap=True))

    ffn_in = torch.stack([p["ffn_in"] for p in probes])    # (n, L, d)
    delta_in = paired_diff(ffn_in)                          # (L, d)
    delta_out = paired_diff(torch.stack(
        [p["ffn_out"] for p in probes]))                    # (L, d)
    n_layers = ffn_in.shape[1]

    wmap = _weight_map(args.ckpt)
    keys = {}
    for key in wmap:
        m = RE_ROUTED.search(key)
        if m:
            keys[key] = (int(m.group(1)), int(m.group(2)), "routed")
            continue
        m = RE_SHARED.search(key)
        if m:
            keys[key] = (int(m.group(1)), -1, "shared")
    if not args.include_shared:
        keys = {k: v for k, v in keys.items() if v[2] != "shared"}
    logger.info("候选目标:%d 个(routed+shared=%s)",
                len(keys), args.include_shared)

    scored = []
    for key, (li, _ei, kind) in keys.items():
        # 目标方向 u:默认下一层 ffn 输入(读到本层写入的状态)
        if args.u_source == "own_out" or li + 1 >= n_layers:
            vec = delta_out[li]
        else:
            vec = delta_in[li + 1]
        nu = vec.norm()
        if not torch.isfinite(nu) or nu == 0:
            continue
        u = vec / nu

        rows_tu = []
        for p in probes:
            rec = _w2_rec(p, li, kind, _ei)
            rows_tu.append(rec.get("tu") if rec else None)
        a_tu, pm = _gather(rows_tu)
        if a_tu is None:
            continue                        # 没有任何完整配对(routed 常态)
        da_tu = paired_diff(a_tu, pm)
        W2 = read_w2(wmap, args.ckpt, key)
        proj = u @ W2                                        # (m,)
        q = float(proj @ da_tu)
        scored.append({"key": key, "layer": li, "kind": kind, "q": q,
                       "shape": list(W2.shape), "pairs": int(
                           len(rows_tu) if pm is None else pm.sum())})

    scored.sort(key=lambda t: t["q"], reverse=True)
    sel = scored[: args.top_targets]
    out = {"u_source": args.u_source, "tu": args.tu, "ts": args.ts,
           "n_probes": n_seq, "scored": len(scored),
           "selection": [t["key"] for t in sel],
           "targets": scored}
    with open(f"{args.work_dir}/score.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    logger.info("打分完成:%d 个目标有完整配对统计,保留 %d:", len(scored),
                len(sel))
    for t in scored[:10]:
        logger.info("  q=%9.4f  L%-3d %-7s %s", t["q"], t["layer"],
                    t["kind"], t["key"])


# =========================================================================
# 阶段 3:写回
# =========================================================================
def phase_edit(args):
    with open(f"{args.work_dir}/score.json", encoding="utf-8") as f:
        score = json.load(f)
    sel = score["selection"]
    if not sel:
        raise SystemExit("score.json 无选中目标")
    n_seq = score["n_probes"]
    probes = [torch.load(f"{args.work_dir}/probe_{i:02d}.pt",
                         weights_only=False, mmap=True)
              for i in range(n_seq)]
    ffn_in = torch.stack([p["ffn_in"] for p in probes])
    delta_in = paired_diff(ffn_in)
    delta_out = paired_diff(torch.stack([p["ffn_out"] for p in probes]))

    wmap = _weight_map(args.ckpt)
    from safetensors.torch import save_file
    edited, meta = {}, {"alpha": args.alpha, "cols": args.cols,
                        "targets": {}}
    for key in sel:
        info = next(t for t in score["targets"] if t["key"] == key)
        li, kind = info["layer"], info["kind"]
        _ei = RE_ROUTED.search(key)
        ei = int(_ei.group(2)) if _ei else -1
        if args.u_source == "own_out" or li + 1 >= ffn_in.shape[1]:
            vec = delta_out[li]
        else:
            vec = delta_in[li + 1]
        u = vec / vec.norm()

        rows_ts = []
        for p in probes:
            rec = _w2_rec(p, li, kind, ei)
            rows_ts.append(rec.get("ts") if rec else None)
        a_ts, pm_ts = _gather(rows_ts)
        if a_ts is None:
            logger.warning("%s 无 T_s 窗配对统计,跳过编辑", key)
            continue

        W2 = read_w2(wmap, args.ckpt, key)                  # (d, m)
        proj = u @ W2
        da_ts = paired_diff(a_ts, pm_ts)
        s = da_ts * proj
        cols = torch.topk(s, min(args.cols, s.numel())).indices
        c = torch.zeros_like(proj)
        c[cols] = proj[cols]
        W_new = W2 - args.alpha * torch.outer(u, c)
        edited[key] = W_new.to(torch.bfloat16)
        meta["targets"][key] = {
            "q": info["q"], "layer": li, "kind": kind,
            "cols": cols.tolist(),
            "u_absmean": float(u.abs().mean()),
            "proj_sel_absmean": float(proj[cols].abs().mean()),
        }
        logger.info("edit %s: q=%.4f, %d 列, u|mean|=%.4f", key, info["q"],
                    len(cols), meta["targets"][key]["u_absmean"])

    out_path = f"{args.work_dir}/p50c_edits.safetensors"
    save_file(edited, out_path)
    with open(f"{args.work_dir}/edit_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    logger.info("编辑张量已写入 %s(%d 个)", out_path, len(edited))

    if args.patch:
        _patch_ckpt(args.ckpt, wmap, edited)


def _patch_ckpt(ckpt_dir, wmap, edited):
    """原地改写受影响分片(首次备份为 <shard>.p50c_bak)。"""
    from safetensors.torch import load_file, save_file
    shards = sorted({wmap[k] for k in edited if k in wmap})
    for shard in shards:
        path = os.path.join(ckpt_dir, shard)
        bak = path + ".p50c_bak"
        if not os.path.exists(bak):
            os.replace(path, bak)          # 备份即原子
            src = bak
        else:
            src = bak                      # 重跑时始终从备份改写
        tensors = load_file(src)
        n = 0
        for k, v in edited.items():
            if wmap.get(k) == shard:
                tensors[k] = v
                n += 1
        tmp = path + ".tmp"
        save_file(tensors, tmp)
        os.replace(tmp, path)
        logger.info("patched %s(%d 个张量,备份 %s)", shard, n, bak)


# =========================================================================
def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("phase", choices=["collect", "score", "edit"])
    p.add_argument("--ckpt", required=True)
    p.add_argument("--probes", required=True,
                   help="JSON:4 对 {prefix, valid, repeat}")
    p.add_argument("--work-dir", default="./p50c_work")
    p.add_argument("--tu", type=int, default=36)
    p.add_argument("--ts", type=int, default=24)
    p.add_argument("--top-targets", type=int, default=2)
    p.add_argument("--cols", type=int, default=64)
    p.add_argument("--alpha", type=float, default=6.0)
    p.add_argument("--u-source", default="next_in",
                   choices=["next_in", "own_out"])
    p.add_argument("--include-shared", action="store_true", default=True)
    p.add_argument("--routed-only", dest="include_shared",
                   action="store_false")
    p.add_argument("--device", default="npu")
    p.add_argument("--residency", default="stream",
                   choices=["cpu", "stream", "map"])
    p.add_argument("--devices", default=None,
                   help="map 模式:npu:0,npu:1,...,npu:7")
    p.add_argument("--max-seq-len", type=int, default=8192)
    p.add_argument("--patch", action="store_true",
                   help="edit 后原地改写 ckpt 分片(自动备份)")
    args = p.parse_args()
    if args.phase == "collect":
        phase_collect(args)
    elif args.phase == "score":
        phase_score(args)
    else:
        phase_edit(args)


if __name__ == "__main__":
    main()
