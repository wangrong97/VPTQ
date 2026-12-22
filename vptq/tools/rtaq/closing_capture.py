# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""RTAQ stage 1: closing-position router capture.

For each AIME output sequence that contains the reasoning terminator
(default </think>, token 128822), find the closing position t (the
position whose next token is the terminator, paper Eq. 6), run a
teacher-forced prefill over the capture weights (layer-streamed
dequant, same memory model as overthinking/quant_measure.py), and record
the router top-k indices at position t for every MoE layer
(paper Eq. 7's I[e in T_{i,t}]).

Capture domain (--weights-format):
  deploy = DEPLOY quantized weights (1103 layout, DeployDequant);
  native = official DeepSeek-V4-Flash-0731 release (int8 x E8M0
           microscaling, NativeDequant) — paper-faithful: identify
           termination experts on the ORIGINAL model, protect the
           quantized one (2026-12-21 user directive).

Input: evalscope predictions JSONL (model_output.choices[0].message
.content = [{type: reasoning, reasoning: ...}, {type: text, text: ...}]
plus messages[0] = user prompt). Sequences without the terminator are
counted as non-terminated and skipped (paper keeps only closed traces).

Idempotency (killer ~20-25min): per-sequence hits shard
work/hits/seq_NNN.pt + work/state/seq_NNN.done; finished sequences are
skipped on restart. --shard k:n strides sequences for multi-NPU
parallel runs (one process per NPU, ASCEND_RT_VISIBLE_DEVICES set by
the driver).

Usage:
  python -m vptq.tools.rtaq.closing_capture \
      --predictions preds/aime25_default.jsonl \
      --deploy /path/to/deploy-vq2a8 \
      --work output/rtaq/rtaq_work --device npu --shard 0:8
"""

import argparse
import glob
import json
import logging
import os
import sys
import time

import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("rtaq.closing_capture")

DEFAULT_CONFIG_DIR = (
    "/mnt/share/w00608002/weights/DeepSeek-V4-Flash-0731"
    "-bf16-absorbed-block32"
)


def load_records(patterns):
    """evalscope predictions JSONL -> [(seq_id, prompt, reasoning, answer)].

    seq_id is "<file_stem>#<index>" so multiple datasets can mix without
    collisions.
    """
    records = []
    for pat in patterns:
        files = sorted(glob.glob(pat)) or [pat]
        for path in files:
            stem = os.path.splitext(os.path.basename(path))[0]
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    segs = rec["model_output"]["choices"][0]["message"][
                        "content"
                    ]
                    reasoning = "".join(
                        s.get("reasoning") or "" for s in segs
                    )
                    answer = "".join(
                        s.get("text") or ""
                        for s in segs
                        if s.get("type") == "text"
                    )
                    msgs = rec.get("messages") or []
                    prompt = next(
                        (
                            m.get("content") or ""
                            for m in msgs
                            if m.get("role") == "user"
                        ),
                        "",
                    )
                    records.append(
                        (
                            f"{stem}#{rec.get('index', len(records))}",
                            prompt,
                            reasoning,
                            answer,
                        )
                    )
    return records


def build_ids(tok, prompt, reasoning, answer, close_id):
    """Reconstruct the served token stream and the closing position.

    Served stream (reasoning parser strips <think>/</think> from the
    returned text):
        [chat-templated prompt] [reasoning] </think> [answer] <eos>
    The ckpt tokenizer ships no chat template, so the prompt is encoded
    plain (same convention as overthinking/quant_measure.py); the close
    token is re-inserted at the reasoning/answer boundary, which makes
    its position exact by construction. Re-encoding long generated text
    is deterministic up to rare BPE boundary differences — the closing
    position only depends on the prefix length, so the risk is a ±1
    token shift, acceptable for a top-6/256 hit statistic.
    """
    prompt_ids = tok(prompt, add_special_tokens=True).input_ids
    reasoning_ids = tok(reasoning, add_special_tokens=False).input_ids
    answer_ids = tok(answer, add_special_tokens=False).input_ids
    if not answer_ids:
        return None, -1  # never closed -> not a closing trace
    ids = prompt_ids + reasoning_ids + [close_id] + answer_ids
    closing_pos = len(prompt_ids) + len(reasoning_ids) - 1
    return ids, closing_pos


class GroupCollector:
    """Layer-major (A'') collector: one hook set, per-sequence slots.

    The group loop forwards sequences one at a time inside each layer
    visit; `current` selects which sequence's closing position the
    hook extracts. Snapshot/restore mirrors the per-sequence collector.
    """

    def __init__(self, model, slots):
        # slots: {key: closing_pos}
        self.data = {k: {"hits": {}, "weights": {}} for k in slots}
        self.pos = dict(slots)
        self.current = None
        self.handles = []
        for li, layer in enumerate(model.layers):
            gate = getattr(layer.ffn, "gate", None)
            if gate is None:
                continue
            self.handles.append(gate.register_forward_hook(self._make(li)))

    def _make(self, li):
        def hook(_mod, _inp, out):
            _w, idx = out
            d = self.data[self.current]
            pos = self.pos[self.current]
            d["hits"][li] = idx[pos].detach().to("cpu").tolist()
            d["weights"][li] = (
                _w[pos].detach().to("cpu", torch.float32).tolist()
            )

        return hook

    def snapshot(self):
        return self.data

    def restore(self, data):
        for k, v in data.items():
            if k in self.data:
                self.data[k]["hits"].update(v.get("hits", {}))
                self.data[k]["weights"].update(v.get("weights", {}))

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--predictions", nargs="+", required=True,
                    help="evalscope predictions JSONL(支持 glob/多个)")
    ap.add_argument("--deploy", required=True,
                    help="采集权重目录(1103 布局或原生 HF 格式,"
                         "由 --weights-format 决定)")
    ap.add_argument("--weights-format", default="deploy",
                    choices=["deploy", "native"],
                    help="deploy=DEPLOY 量化权重;native=官方原生 "
                         "int8xE8M0 权重(2026-12-21 用户指示:采集用原生)")
    ap.add_argument("--config-dir", default=DEFAULT_CONFIG_DIR,
                    help="vendored 结构 config 目录(inference/config.json)")
    ap.add_argument("--work", required=True, help="输出目录")
    ap.add_argument("--device", default="npu")
    ap.add_argument("--terminator", default="</think>",
                    help="推理终止符文本(默认 </think>)")
    ap.add_argument("--shard", default="0:1",
                    help="k:n —— 只处理 record_index %% n == k 的序列")
    ap.add_argument("--max-seq-len", type=int, default=135000)
    ap.add_argument("--layer-limit", type=int, default=None,
                    help="冒烟用:只跑前 N 层")
    ap.add_argument("--limit", type=int, default=None,
                    help="冒烟用:只取前 N 条记录")
    args = ap.parse_args()

    if args.device.startswith("npu"):
        import torch_npu  # noqa: F401

    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    # 空模型/填充/释放助手与权重域无关,定义在 deploy_dequant 里
    from vptq.tools.rtaq.deploy_dequant import (
        build_empty_model,
        fill_layer,
        release_layer,
    )

    k_shard, n_shard = (int(x) for x in args.shard.split(":"))
    hits_dir = os.path.join(args.work, "hits")
    state_dir = os.path.join(args.work, "state")
    os.makedirs(hits_dir, exist_ok=True)
    os.makedirs(state_dir, exist_ok=True)

    if args.weights_format == "native":
        from vptq.tools.rtaq.native_dequant import NativeDequant as Provider
    else:
        from vptq.tools.rtaq.deploy_dequant import DeployDequant as Provider

    try:
        tok = AutoTokenizer.from_pretrained(args.config_dir)
    except Exception:
        tok = PreTrainedTokenizerFast(
            tokenizer_file=os.path.join(args.config_dir, "tokenizer.json")
        )
    close_ids = tok(args.terminator, add_special_tokens=False).input_ids
    if len(close_ids) != 1:
        raise SystemExit(
            f"终止符 {args.terminator!r} 不是单 token: {close_ids}"
        )
    close_id = close_ids[0]
    logger.info("terminator %r -> token id %d", args.terminator, close_id)

    records = load_records(args.predictions)
    if args.limit:
        records = records[: args.limit]
    todo = [
        (i, r) for i, r in enumerate(records) if i % n_shard == k_shard
    ]
    logger.info(
        "records=%d, shard %d/%d -> %d 条",
        len(records), k_shard, n_shard, len(todo),
    )

    model = build_empty_model(
        args.config_dir, args.max_seq_len, args.layer_limit
    )
    dq = Provider(args.deploy)
    model.embed.weight.data = dq.global_tensor("embed.weight").to(
        model.embed.weight.dtype
    )
    dev = torch.device(args.device)

    # 序列内断点(优化 D)+ 逐层组处理(优化 A'',2026-12-22):
    # 同一分片的序列共享每层的权重填充/搬运(各自原长前向,不 padding),
    # 权重开销从"每条序列一遍"摊薄为"每组一遍";组级 act ckpt(hidden
    # 字典 + next_layer)+ hits 快照,killer 杀后从下一层续跑。
    acts_dir = os.path.join(args.work, "acts")
    os.makedirs(acts_dir, exist_ok=True)

    n_layers = len(model.layers)
    # 组内待采序列:逐序列 done 跳过 / 未收尾剔除 / 超长截断
    pending = []
    for i, (seq_id, prompt, reasoning, answer) in todo:
        done_path = os.path.join(state_dir, f"seq_{i:04d}.done")
        if os.path.exists(done_path):
            continue
        ids, pos = build_ids(tok, prompt, reasoning, answer, close_id)
        if ids is None:
            atomic_save(
                {"seq_id": seq_id, "terminated": False},
                os.path.join(hits_dir, f"seq_{i:04d}.pt"),
            )
            open(done_path, "w").write("nonterm\n")
            logger.info("seq %d (%s): 未收尾,跳过", i, seq_id)
            continue
        if len(ids) > args.max_seq_len:
            logger.warning(
                "seq %d (%s): 长度 %d 超 max_seq_len,截断到 closing "
                "之后 8 token", i, seq_id, len(ids),
            )
            ids = ids[: pos + 9]
        pending.append((i, seq_id, ids, pos))

    if pending:
        keys = [i for i, _, _, _ in pending]
        ids_by = {
            i: torch.tensor([ids], dtype=torch.long)
            for i, _, ids, _ in pending
        }
        pos_by = {i: pos for i, _, _, pos in pending}
        lens = {k: ids_by[k].shape[1] for k in keys}

        col = GroupCollector(model, pos_by)
        act_path = os.path.join(acts_dir, f"shard_{k_shard:02d}.act.pt")
        snap_path = os.path.join(acts_dir, f"shard_{k_shard:02d}.hits.pt")

        start_layer = 0
        hidden = None
        if os.path.exists(act_path):
            try:
                ck = torch.load(act_path, weights_only=False)
                if ck.get("keys") == keys and ck.get("lens") == lens:
                    hidden = ck["hidden"]
                    start_layer = ck["next_layer"]
                    if os.path.exists(snap_path):
                        snap = torch.load(snap_path, weights_only=False)
                        col.restore(snap["hits_data"])
                    logger.info(
                        "组断点恢复:从 layer %d 续跑(%d 序列)",
                        start_layer, len(keys),
                    )
                else:
                    logger.warning("组断点序列集/长度不匹配,从头开始")
            except Exception as err:
                logger.warning("组断点不可读(%s),从头开始", err)
        if hidden is None:
            hidden = {}
            # inference_mode 与旧 streamed_forward(loader.py:297)一致:
            # 否则 autograd 图持有每层中间激活,单序列 ~25GB/层 → NPU OOM
            # (2026-12-22 A'' 上线事故)
            with torch.inference_mode():
                for k in keys:
                    model.embed.to(dev)
                    h = model.embed(ids_by[k].to(dev))
                    h = h.unsqueeze(2).repeat(1, 1, model.hc_mult, 1)
                    model.embed.to(torch.device("cpu"))
                    hidden[k] = h.cpu()
            logger.info("embedding 完成:%d 序列", len(keys))

        cpu = torch.device("cpu")
        with torch.inference_mode():
            for li in range(start_layer, n_layers):
                fill_layer(model, li, dq.layer_tensors(li))
                layer = model.layers[li].to(dev)
                t0 = time.time()
                for k in keys:
                    col.current = k
                    hidden[k] = layer(
                        hidden[k].to(dev), 0, ids_by[k].to(dev)
                    ).cpu()
                layer.to(cpu)
                release_layer(model, li)
            atomic_save({"hits_data": col.snapshot()}, snap_path)
            atomic_save(
                {
                    "hidden": hidden,
                    "next_layer": li + 1,
                    "keys": keys,
                    "lens": lens,
                },
                act_path,
            )
            logger.info(
                "layer %d/%d 完成(%d 序列, %.0fs)",
                li + 1, n_layers, len(keys), time.time() - t0,
            )

        col.close()
        for i, seq_id, ids, pos in pending:
            atomic_save(
                {
                    "seq_id": seq_id,
                    "terminated": True,
                    "n_tokens": len(ids),
                    "closing_pos": pos,
                    "hits": col.data[i]["hits"],
                    "weights": col.data[i]["weights"],
                },
                os.path.join(hits_dir, f"seq_{i:04d}.pt"),
            )
            open(
                os.path.join(state_dir, f"seq_{i:04d}.done"), "w"
            ).write("ok\n")
            logger.info(
                "seq %d (%s): n=%d, closing@%d, 层覆盖 %d/%d",
                i, seq_id, len(ids), pos,
                len(col.data[i]["hits"]), n_layers,
            )
        for p_ in (act_path, snap_path):
            if os.path.exists(p_):
                os.remove(p_)
    logger.info("shard %d/%d 完成", k_shard, n_shard)


if __name__ == "__main__":
    main()
