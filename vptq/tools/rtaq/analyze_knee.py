# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""RTAQ stage 2: termination-expert scoring, knee selection, plot archive.

Aggregates closing_capture hits into the per-(layer, expert) activation
rate at closing positions (paper Eq. 7):

    rho_e = (1/N_closed) * sum_i I[e in T_{i, closing_pos}]

over all L x E routed-expert units, sorts descending, and picks the
knee point of the curve — units above the knee are the
termination-aware experts (paper used a fixed tau=0.8 threshold, Eq. 8;
here the threshold is data-driven per the user's requirement).

Artifacts (all under --work):
  termination_scores.json  full sorted unit list + knee metadata
  termination_knee.png     descending rho curve, knee marker, uniform
                           reference (topk/E), per-layer hit-count panel
Usage:
  python -m vptq.tools.rtaq.analyze_knee --work output/rtaq/rtaq_work \
      --knee-method max-distance
"""

import argparse
import glob
import json
import logging
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from vptq.tools.rtaq.knee import knee_curvature, knee_max_distance

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("rtaq.analyze_knee")

N_EXPERTS = 256
TOPK = 6


def aggregate(work):
    """hits shards -> (rho[L,E], wmean[L,E], n_closed, n_total).

    rho   = 二值命中率(论文 Eq. 7):每条已收尾序列里专家出现在
            闭位置 top-k 即记 1;
    wmean = 门控权重均值(2026-12-25 新增,--score-mode weights):
            同样本取闭位置 router softmax 权重求和再除 N_closed。
            与 rho 同量纲([0,1]),但区分"高频低权"与"低频高权"——
            高门控权重的专家对 logit 影响更大,保护优先级更高。
    """
    counts = None
    wsums = None
    n_closed = 0
    n_total = 0
    for path in sorted(glob.glob(os.path.join(work, "hits", "seq_*.pt"))):
        rec = torch.load(path, weights_only=False)
        n_total += 1
        if not rec.get("terminated"):
            continue
        n_closed += 1
        weights_map = rec.get("weights") or {}
        for li, experts in rec["hits"].items():
            li = int(li)
            if counts is None:
                n_layers = max(int(k) for k in rec["hits"]) + 1
                counts = torch.zeros(n_layers, N_EXPERTS)
                wsums = torch.zeros(n_layers, N_EXPERTS)
            ws = weights_map.get(li) or weights_map.get(str(li))
            for k, e in enumerate(experts):
                e = int(e)
                counts[li, e] += 1
                if ws is not None and k < len(ws):
                    wsums[li, e] += float(ws[k])
    if counts is None or n_closed == 0:
        raise SystemExit("没有已收尾序列的命中记录,无法统计")
    return counts / n_closed, wsums / n_closed, n_closed, n_total


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", required=True)
    ap.add_argument("--knee-method", default="max-distance",
                    choices=["max-distance", "curvature", "threshold"],
                    help="threshold = 论文原版 tau 门限(--tau)")
    ap.add_argument("--smooth", type=int, default=1,
                    help="curvature 的移动平均窗口")
    ap.add_argument("--tau", type=float, default=0.8,
                    help="threshold 模式的门限(论文取 0.8)")
    ap.add_argument("--topk", type=int, default=TOPK)
    ap.add_argument("--score-mode", default="hits",
                    choices=["hits", "weights"],
                    help="hits=二值命中率(论文 Eq. 7);"
                         "weights=门控权重均值(闭位置 router softmax)")
    args = ap.parse_args()

    rho, wmean, n_closed, n_total = aggregate(args.work)
    score = wmean if args.score_mode == "weights" else rho
    other = rho if args.score_mode == "weights" else wmean
    n_layers, n_experts = score.shape
    logger.info(
        "closed=%d/%d, units=%d (L=%d x E=%d), score-mode=%s",
        n_closed, n_total, n_layers * n_experts, n_layers, n_experts,
        args.score_mode,
    )

    flat = score.flatten()
    other_flat = other.flatten()
    order = torch.argsort(flat, descending=True)
    rho_sorted = flat[order]

    if args.knee_method == "max-distance":
        knee0 = knee_max_distance(rho_sorted)
    elif args.knee_method == "curvature":
        knee0 = knee_curvature(rho_sorted, args.smooth) - 1
    else:
        above = int((rho_sorted >= args.tau).sum().item()) - 1
        knee0 = max(above, 0)
    knee0 = int(knee0)
    rho_knee = float(rho_sorted[knee0])
    # 守卫:拐点不允许落在 rho=0 的长尾上(小样本下 max-distance
    # 常见),否则会把从未命中的零值专家选进保护集。
    if rho_knee <= 0.0:
        nz = int((rho_sorted > 0).sum().item())
        if nz == 0:
            raise SystemExit("全部单元 rho=0,无法选择")
        logger.warning(
            "拐点落在 rho=0 区,回收到最后一个 rho>0(rank %d)", nz
        )
        knee0 = nz - 1
        rho_knee = float(rho_sorted[knee0])
    n_selected = knee0 + 1
    logger.info(
        "knee(%s) @ rank %d (0 基 %d), rho=%.4f -> 选中 %d/%d 专家 (%.2f%%)",
        args.knee_method, knee0 + 1, knee0, rho_knee, n_selected,
        flat.numel(), 100.0 * n_selected / flat.numel(),
    )

    units = []
    rho_flat = rho.flatten()
    wmean_flat = wmean.flatten()
    for rank, o in enumerate(order.tolist()):
        li, e = divmod(o, n_experts)
        units.append({
            "layer": li,
            "expert": e,
            "rho": float(rho_flat[o]),
            "weight": float(wmean_flat[o]),
            "rank": rank + 1,
            "selected": rank <= knee0,
        })

    out = {
        "terminator": "</think>",
        "score_mode": args.score_mode,
        "n_seq_total": n_total,
        "n_closed": n_closed,
        "n_layers": n_layers,
        "n_experts": n_experts,
        "topk": args.topk,
        "uniform_rate": args.topk / n_experts,
        "knee": {
            "method": args.knee_method,
            "smooth": args.smooth if args.knee_method == "curvature"
            else None,
            "tau": args.tau if args.knee_method == "threshold" else None,
            "rank": knee0 + 1,
            "rho_at_knee": rho_knee,
            "n_selected": n_selected,
        },
        "units": units,
    }
    jpath = os.path.join(args.work, "termination_scores.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    logger.info("写出 %s", jpath)

    # ---- 绘图存档 ----
    fig, axes = plt.subplots(
        1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [3, 2]}
    )
    ax = axes[0]
    xs = range(1, flat.numel() + 1)
    ax.plot(xs, rho_sorted.tolist(), lw=0.9, color="#3366aa",
            label=f"score ({args.score_mode})")
    # 双口径对照:另一口径按主口径的排名顺序灰线叠画
    other_sorted = other_flat[order]
    ax.plot(xs, other_sorted.tolist(), lw=0.5, color="#999999",
            label="weights" if args.score_mode == "hits" else "hits",
            alpha=0.7)
    ax.axvline(knee0 + 1, color="#cc3333", ls="--", lw=1,
               label=f"knee rank={knee0 + 1}")
    ax.axhline(args.topk / n_experts, color="#888888", ls=":", lw=1,
               label=f"uniform k/E={args.topk / n_experts:.4f}")
    ax.set_yscale("log")
    ax.set_xlabel(f"rank (descending {args.score_mode} score)")
    ax.set_ylabel("score at closing positions (log)")
    ax.set_title(
        f"RTAQ termination experts — {args.knee_method}"
        f" [{args.score_mode}]\n"
        f"closed {n_closed}/{n_total} seqs, selected {n_selected} "
        f"({100.0 * n_selected / flat.numel():.2f}%)"
    )
    ax.legend()
    ax.grid(alpha=0.3)

    ax2 = axes[1]
    im = ax2.imshow(
        score.numpy(), aspect="auto", cmap="viridis", origin="lower"
    )
    ax2.set_xlabel("expert id")
    ax2.set_ylabel("layer")
    ax2.set_title(f"{args.score_mode} heatmap (layer x expert)")
    fig.colorbar(im, ax=ax2, fraction=0.046)
    fig.tight_layout()
    ppath = os.path.join(args.work, "termination_knee.png")
    fig.savefig(ppath, dpi=160)
    logger.info("写出 %s", ppath)


if __name__ == "__main__":
    main()
