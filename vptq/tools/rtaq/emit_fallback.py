# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""RTAQ stage 3: knee-above experts -> MXFP4 fallback list.

Reads termination_scores.json (analyze_knee) and emits the
fallback_list.json contract consumed by
vptq/tools/quantize/export_vq2a8.py --fallback-list:

    {"full": [[layer, expert], ...], "down_only": [[layer, expert], ...]}

`full` marks both w13 and w2 of the expert for MXFP4 encoding;
`down_only` only the w2 (down projection). RTAQ's protection intent is
full-expert fallback for the selected termination-aware experts
(default), matching the paper's "preserve at higher precision".

--merge-existing merges the fallback experts already present in a v3
checkpoint's experts.json (the historical hot-expert fallback set), so
the re-export keeps both protection sets. experts.json lists contain
one entry per matrix occurrence (duplicated ids) — deduped here.

Usage:
  python -m vptq.tools.rtaq.emit_fallback \
      --work output/rtaq/rtaq_work \
      --merge-existing /path/to/v3/experts.json \
      --output output/rtaq/fallback_list.json
"""

import argparse
import json
import logging
import os

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("rtaq.emit_fallback")


def load_selected(path, override_top=None):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    sel = [
        (u["layer"], u["expert"])
        for u in d["units"]
        if u["selected"]
    ]
    if override_top is not None:
        sel = [
            (u["layer"], u["expert"])
            for u in d["units"][:override_top]
        ]
    return sorted(set(sel)), d


def load_existing(experts_json):
    """v3 experts.json -> (full, down_only) 两个 (layer, expert) 集合。

    契约:w13_mxfp4 ⊆ w2_mxfp4;full = w13 ∩ w2 = w13,
    down_only = w2 − w13(已与存量 v3 的 n_full/n_down_only
    声明值核对一致)。清单里 id 按矩阵出现次数重复,去重。
    """
    with open(experts_json, encoding="utf-8") as f:
        d = json.load(f)
    full, down = set(), set()
    for li, fields in d.get("layers", {}).items():
        w13 = set(fields.get("w13_mxfp4", []))
        w2 = set(fields.get("w2_mxfp4", []))
        for e in w13:
            full.add((int(li), int(e)))
        for e in w2 - w13:
            down.add((int(li), int(e)))
    return full, down


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", required=True,
                    help="含 termination_scores.json 的目录")
    ap.add_argument("--mode", default="full",
                    choices=["full", "down_only"],
                    help="选中专家的 MXFP4 粒度(默认 full=w13+w2)")
    ap.add_argument("--merge-existing", default=None,
                    help="已有 v3 experts.json;合并其 MXFP4 专家集")
    ap.add_argument("--override-top", type=int, default=None,
                    help="绕过拐点,直接取分数前 N")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    sel, meta = load_selected(
        os.path.join(args.work, "termination_scores.json"),
        args.override_top,
    )
    rtaq_set = set(sel)
    # RTAQ 选中专家的粒度由 --mode 决定;合并存量时保留其原粒度
    # (full/down_only),被 RTAQ 命中的 down_only 专家按 --mode 升级。
    fb_full, fb_down = set(), set()
    if args.mode == "full":
        fb_full |= rtaq_set
    else:
        fb_down |= rtaq_set
    if args.merge_existing:
        ex_full, ex_down = load_existing(args.merge_existing)
        fb_full |= ex_full
        fb_down |= ex_down - fb_full   # 被升级的不再重复出现
        logger.info(
            "合并存量:full %d + down_only %d",
            len(ex_full), len(ex_down),
        )

    fb = {
        "full": sorted(list(x) for x in fb_full),
        "down_only": sorted(list(x) for x in fb_down),
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(fb, f, indent=1)
    logger.info(
        "写出 %s:full=%d down_only=%d (RTAQ 选中 %d, knee rank=%s, "
        "rho@knee=%.4f)",
        args.output, len(fb["full"]), len(fb["down_only"]),
        len(rtaq_set), meta["knee"]["rank"], meta["knee"]["rho_at_knee"],
    )
    print("\n后续步骤(export 产全新 v3,再 repack 起服):")
    print("  python -m vptq.tools.quantize.export_vq2a8 \\")
    print("      --ckpt <吸收版 BF16 ckpt> --quant-dir <量化产物目录> \\")
    print(f"      --fallback-list {args.output} \\")
    print("      --output <全新 v3 目录>")
    print("  python3 tools/repack_vq2a8_non_routed.py \\")
    print("      --source <新 v3 目录> --output <deploy 目录> --quantize-fp8")


if __name__ == "__main__":
    main()
