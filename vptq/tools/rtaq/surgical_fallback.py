# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""RTAQ stage 4': surgical MXFP4 fallback on a DEPLOY copy.

Replaces the full re-export (S4) + repack (S5) path: repack copies
routed-expert tensors byte-for-byte (repack_report "routed_copy"),
so editing a copy of the DEPLOY directory is equivalent for fallback
changes and avoids rewriting ~2x90GB (2026-12-21 user directive).

For every (layer, expert) in fallback_list.json:
  full      = w13 + w2: drop VQ2 triple (packed_indices/codebooks/
              out_dim_scale), write MXFP4 fields (.weight U8 [out,in/2]
              + .scale E8M0 [out,in/32]) encoded from the ABSORBED BF16
              ckpt (same domain as export_vq2a8's fallback path);
  down_only = w2 only.
Projections already MXFP4 in the source DEPLOY (the historical hotspot
set) are skipped untouched. Untouched layer files / non_routed /
configs are hardlinked. experts.json lists are extended (existing
order preserved, new ids appended deduped); n_full / n_down_only
recomputed as unique (layer, expert) counts.

Self-check per edited projection: MXFP4 decode vs absorbed BF16 source
cosine similarity (4-bit ceil_x grid, expect ~0.98+), plus absence of
leftover VQ2 fields. Report -> <output>/surgical_fallback_report.json.

Idempotent: re-run rewrites affected layer files (cheap); skip the
whole stage via the pipeline's s4_surgical.done marker.

Usage:
  python -m vptq.tools.rtaq.surgical_fallback \
      --deploy /path/to/deploy-vq2a8 --ckpt /path/to/absorbed-bf16 \
      --fallback-list output/rtaq/fallback_list.json \
      --output /path/to/new-deploy
"""

import argparse
import json
import logging
import os

import torch
from safetensors.torch import load_file, save_file

from vptq.tools.quantize.mxfp4_ceilx import mxfp4_ceilx_encode
from vptq.tools.rtaq.deploy_dequant import decode_mxfp4

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("rtaq.surgical_fallback")

VQ2_FIELDS = ("packed_indices", "codebooks", "out_dim_scale")


class AbsorbedReader:
    """吸收版 BF16 ckpt(HF 分片)按名取张量,shard 句柄缓存。"""

    def __init__(self, ckpt_dir):
        from safetensors import safe_open

        self.dir = ckpt_dir
        with open(
            os.path.join(ckpt_dir, "model.safetensors.index.json"),
            encoding="utf-8",
        ) as f:
            self._map = json.load(f)["weight_map"]
        self._open = safe_open
        self._handles = {}

    def get(self, name):
        shard = self._map[name]
        h = self._handles.get(shard)
        if h is None:
            h = self._open(os.path.join(self.dir, shard), framework="pt")
            self._handles[shard] = h
        return h.get_tensor(name)


def encode_projection(reader, layer, expert, proj):
    """吸收域源权重 → (dense_fp32, codes, scale)。

    w13 = cat(w1, w3)(natural_gate_then_up:前半 gate=w1,后半 up=w3);
    w2 直接取。
    """
    base = f"layers.{layer}.ffn.experts.{expert}"
    if proj == "w13":
        W = torch.cat(
            [
                reader.get(f"{base}.w1.weight").float(),
                reader.get(f"{base}.w3.weight").float(),
            ],
            dim=0,
        )
    else:
        W = reader.get(f"{base}.w2.weight").float()
    codes, scale = mxfp4_ceilx_encode(W)
    return W, codes.contiguous(), scale.contiguous()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--deploy", required=True, help="源 DEPLOY(只读)")
    ap.add_argument("--ckpt", required=True, help="吸收版 BF16 ckpt")
    ap.add_argument("--fallback-list", required=True)
    ap.add_argument("--output", required=True, help="新 DEPLOY 目录")
    args = ap.parse_args()

    with open(args.fallback_list, encoding="utf-8") as f:
        fb = json.load(f)
    full = {tuple(x) for x in fb["full"]}
    down = {tuple(x) for x in fb["down_only"]}
    layers_todo = sorted({l for l, _ in full | down})
    logger.info(
        "fallback: full=%d down_only=%d,涉及层 %d",
        len(full), len(down), len(layers_todo),
    )

    if os.path.exists(args.output):
        raise SystemExit(f"输出目录已存在:{args.output}(先删除再重跑)")
    os.makedirs(args.output)

    reader = AbsorbedReader(args.ckpt)
    report = {"edited": [], "skipped_mxfp4": 0, "cos": {}}

    # ---- 逐层:拷贝 + 替换 ----
    n_layers = 1 + max(
        int(p.split("_")[1].split(".")[0])
        for p in os.listdir(args.deploy)
        if p.startswith("layer_") and p.endswith(".safetensors")
    )
    for li in range(n_layers):
        src_path = os.path.join(args.deploy, f"layer_{li:02d}.safetensors")
        dst_path = os.path.join(args.output, f"layer_{li:02d}.safetensors")
        if li not in layers_todo:
            os.link(src_path, dst_path)
            continue
        tensors = load_file(src_path)
        from safetensors import safe_open

        with safe_open(src_path, framework="pt") as _f:
            src_metadata = _f.metadata()
        for e in sorted({e for l, e in full | down if l == li}):
            for proj in (("w13", "w2") if (li, e) in full else ("w2",)):
                base = f"layers.{li}.ffn.experts.{e}.{proj}"
                if f"{base}.weight" in tensors \
                        and f"{base}.packed_indices" not in tensors:
                    report["skipped_mxfp4"] += 1
                    continue  # 已是 MXFP4(存量热点集),不动
                W, codes, scale = encode_projection(reader, li, e, proj)
                # 自检:MXFP4 回解 vs 吸收域源
                Wd = decode_mxfp4(
                    codes, scale, codes.shape[0], codes.shape[1] * 2
                )
                cos = torch.nn.functional.cosine_similarity(
                    W.flatten(), Wd.flatten(), dim=0
                ).item()
                report["cos"][f"{li}.{e}.{proj}"] = round(cos, 5)
                if cos < 0.95:
                    raise SystemExit(
                        f"自检失败:{base} cos={cos:.4f} < 0.95"
                    )
                for f_ in VQ2_FIELDS:
                    tensors.pop(f"{base}.{f_}", None)
                tensors[f"{base}.weight"] = codes
                tensors[f"{base}.scale"] = scale
                report["edited"].append([li, e, proj])
        save_file(tensors, dst_path, metadata=src_metadata)
        logger.info("layer %d 完成(%d tensors)", li, len(tensors))

    # ---- 其余文件硬链接(index.json 单独同步,不硬链接) ----
    for name in os.listdir(args.deploy):
        if name.startswith("layer_") or name in (
            "experts.json",
            "model.safetensors.index.json",
        ):
            continue
        s = os.path.join(args.deploy, name)
        if os.path.isfile(s):
            os.link(s, os.path.join(args.output, name))

    # ---- experts.json 更新 ----
    with open(os.path.join(args.deploy, "experts.json"),
              encoding="utf-8") as f:
        experts = json.load(f)
    n_full_total, n_down_total = set(), set()
    for li_str, fields in experts["layers"].items():
        li = int(li_str)
        w13 = list(fields.get("w13_mxfp4", []))
        w2 = list(fields.get("w2_mxfp4", []))
        add_full = sorted(e for l, e in full if l == li)
        add_down = sorted(
            e for l, e in (full | down) if l == li
        )
        w13 = w13 + [e for e in add_full if e not in w13]
        w2 = w2 + [e for e in add_down if e not in w2]
        fields["w13_mxfp4"] = w13
        fields["w2_mxfp4"] = w2
        n_full_total.update((li, e) for e in w13)
        n_down_total.update((li, e) for e in set(w2) - set(w13))
    experts["n_full"] = len(n_full_total)
    experts["n_down_only"] = len(n_down_total)
    with open(os.path.join(args.output, "experts.json"), "w",
              encoding="utf-8") as f:
        json.dump(experts, f, indent=1)

    # ---- model.safetensors.index.json 同步 ----
    # 编辑过的投影:weight_map 删 VQ2 三字段、增 MXFP4 两字段。
    # 缺失此步导致 vllm Source-v3 index/header inventory mismatch
    # (2026-12-23 S6 起服失败根因)。
    with open(os.path.join(args.deploy, "model.safetensors.index.json"),
              encoding="utf-8") as f:
        index = json.load(f)
    wm = index["weight_map"]
    for li, e, proj in report["edited"]:
        base = f"layers.{li}.ffn.experts.{e}.{proj}"
        shard = f"layer_{li:02d}.safetensors"
        for f_ in VQ2_FIELDS:
            wm.pop(f"{base}.{f_}", None)
        wm[f"{base}.weight"] = shard
        wm[f"{base}.scale"] = shard
    # 自检:涉及层的 index 声明 == 实际 header(加载器硬约束)
    from safetensors import safe_open

    for li in layers_todo:
        shard = f"layer_{li:02d}.safetensors"
        with safe_open(os.path.join(args.output, shard),
                       framework="pt") as _f:
            keys = set(_f.keys())
        expected = {n for n, s in wm.items() if s == shard}
        if keys != expected:
            raise SystemExit(
                f"index/header 自检失败:{shard} "
                f"(缺 {sorted(expected - keys)[:3]},多 {sorted(keys - expected)[:3]})"
            )
    with open(os.path.join(args.output, "model.safetensors.index.json"),
              "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2)
    logger.info("index.json 已同步并通过涉及层自检")

    with open(os.path.join(args.output, "surgical_fallback_report.json"),
              "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    cos_vals = list(report["cos"].values())
    logger.info(
        "完成:编辑 %d 投影,跳过已有 MXFP4 %d,cos min=%.4f max=%.4f → %s",
        len(report["edited"]), report["skipped_mxfp4"],
        min(cos_vals) if cos_vals else 1.0,
        max(cos_vals) if cos_vals else 1.0,
        args.output,
    )


if __name__ == "__main__":
    main()
