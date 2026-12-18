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
    """hits shards -> (rho[L,E], n_closed, n_total, per-layer counts)."""
    counts = None
    n_closed = 0
    n_total = 0
    for path in sorted(glob.glob(os.path.join(work, "hits", "seq_*.pt"))):
        rec = torch.load(path, weights_only=False)
        n_total += 1
        if not rec.get("terminated"):
            continue
        n_closed += 1
        for li, experts in rec["hits"].items():
            li = int(li)
            if counts is None:
                n_layers = max(int(k) for k in rec["hits"]) + 1
                counts = torch.zeros(n_layers, N_EXPERTS)
            for e in experts:
                counts[li, int(e)] += 1
    if counts is None or n_closed == 0:
        raise SystemExit("没有已收尾序列的命中记录,无法统计")
    return counts / n_closed, n_closed, n_total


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
    args = ap.parse_args()

    rho, n_closed, n_total = aggregate(args.work)
    n_layers, n_experts = rho.shape
    logger.info(
        "closed=%d/%d, units=%d (L=%d x E=%d)",
        n_closed, n_total, n_layers * n_experts, n_layers, n_experts,
    )

    flat = rho.flatten()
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
    for rank, o in enumerate(order.tolist()):
        li, e = divmod(o, n_experts)
        units.append({
            "layer": li,
            "expert": e,
            "rho": float(flat[o]),
            "rank": rank + 1,
            "selected": rank <= knee0,
        })

    out = {
        "terminator": "</think>",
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
    ax.plot(xs, rho_sorted.tolist(), lw=0.9, color="#3366aa")
    ax.axvline(knee0 + 1, color="#cc3333", ls="--", lw=1,
               label=f"knee rank={knee0 + 1}")
    ax.axhline(args.topk / n_experts, color="#888888", ls=":", lw=1,
               label=f"uniform k/E={args.topk / n_experts:.4f}")
    ax.set_yscale("log")
    ax.set_xlabel("rank (descending rho)")
    ax.set_ylabel("activation rate at closing positions (log)")
    ax.set_title(
        f"RTAQ termination experts — {args.knee_method}\n"
        f"closed {n_closed}/{n_total} seqs, selected {n_selected} "
        f"({100.0 * n_selected / flat.numel():.2f}%)"
    )
    ax.legend()
    ax.grid(alpha=0.3)

    ax2 = axes[1]
    im = ax2.imshow(
        rho.numpy(), aspect="auto", cmap="viridis", origin="lower"
    )
    ax2.set_xlabel("expert id")
    ax2.set_ylabel("layer")
    ax2.set_title("rho heatmap (layer x expert)")
    fig.colorbar(im, ax=ax2, fraction=0.046)
    fig.tight_layout()
    ppath = os.path.join(args.work, "termination_knee.png")
    fig.savefig(ppath, dpi=160)
    logger.info("写出 %s", ppath)


if __name__ == "__main__":
    main()
