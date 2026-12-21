# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Config mapping and weight loading for the vendored DeepSeek-V4 model,
plus a layer-streaming forward driver that keeps memory bounded for the
272B BF16 checkpoint.

Residency modes:
  - "cpu":    everything stays on CPU (slow, always works);
  - "stream": decoder layers live on CPU and are moved to the compute
              device one at a time, layer-major (each layer processes ALL
              samples before being offloaded). Works with a single
              partially-free accelerator;
  - "map":    layers are pinned to devices once (e.g. sharded over
              npu:0..7); activations flow across devices. Needs enough
              free memory to hold the full model.
"""

import glob
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

import torch
from safetensors import safe_open

from vptq.tools.deepseek_v4.model import ModelArgs, Transformer

logger = logging.getLogger("vptq.deepseek_v4")


def model_args_from_config(
    config_path: str,
    max_batch_size: int = 1,
    max_seq_len: int = 8192,
    n_layer_limit: Optional[int] = None,
) -> ModelArgs:
    """Build ModelArgs from the checkpoint's inference/config.json,
    forcing the BF16 weight format (the shipped inference/config.json
    still describes the FP8/FP4 original).

    `n_layer_limit` truncates the decoder to its first layers (the
    numbering is preserved, so checkpoint tensors still match) — meant
    for pipeline smoke tests without loading all 543GB."""
    with open(config_path) as f:
        cfg = json.load(f)
    # 官方原生 config 含 vendored ModelArgs 没有的字段(如
    # dspark_block_size),过滤未知键,避免 TypeError(2026-12-21,
    # RTAQ 原生权重采集暴露)
    import dataclasses

    known = {f.name for f in dataclasses.fields(ModelArgs)}
    cfg = {k: v for k, v in cfg.items() if k in known}
    cfg.update(
        dtype="bf16",
        scale_fmt=None,
        scale_dtype="fp32",
        expert_dtype=None,
        max_batch_size=max_batch_size,
        max_seq_len=max_seq_len,
    )
    if n_layer_limit is not None:
        cfg["n_layers"] = n_layer_limit
    return ModelArgs(**cfg)


class ShardedWeightLoader:
    """Load HF-style sharded safetensors (model.safetensors.index.json)
    into the vendored Transformer, casting to each parameter's dtype.

    keepalive_device: if set, a tiny tensor op is issued on that device
    after every shard. This environment appears to reap processes whose
    accelerator sits idle through the (10+ minute) loading phase; the
    keep-alive prevents that."""

    def __init__(self, ckpt_dir: str, keepalive_device=None):
        index_path = os.path.join(ckpt_dir, "model.safetensors.index.json")
        with open(index_path) as f:
            self.weight_map = json.load(f)["weight_map"]
        self.ckpt_dir = ckpt_dir
        self.keepalive_device = keepalive_device

    def _keepalive(self):
        if self.keepalive_device is not None:
            x = torch.ones(8, device=self.keepalive_device)
            del x

    def load(
        self, model: Transformer, strict: bool = True, workers: int = 16,
        ignore_prefixes: tuple = (),
    ) -> None:
        """Load all shards, several in parallel.

        The per-tensor path (safe_open get_tensor -> dtype cast ->
        param copy) is single-threaded inside a shard, which left the
        543GB load at ~160MB/s — 55 minutes wall clock, longer than
        this environment's process-killer cycle, so a killed run could
        never finish loading. Shards touch disjoint parameters, so
        loading them concurrently is race-free; the keep-alive stays on
        the main thread (NPU ops are issued from one thread only).

        ignore_prefixes: checkpoint tensors whose names start with one
        of these prefixes are skipped (both from strict "unexpected
        tensors" errors and from the "missing tensors" check) — used
        with skip_mtp=True to tolerate DSpark draft tensors in the
        checkpoint that have no matching module in the model."""
        params = dict(model.named_parameters())

        def ignored(name: str) -> bool:
            return any(name.startswith(p) for p in ignore_prefixes)

        # name -> shard file
        shards: Dict[str, List[str]] = {}
        for name, shard in self.weight_map.items():
            if ignored(name):
                continue
            shards.setdefault(shard, []).append(name)
        loaded = set()
        lock = threading.Lock()
        wanted = 0

        def load_one(item):
            shard, names = item
            path = os.path.join(self.ckpt_dir, shard)
            hits = [n for n in names if n in params]
            if not hits:
                if strict:
                    raise KeyError(
                        f"unexpected tensors in {shard}: {names[:4]}..."
                    )
                return 0
            if all(ignored(n) for n in names):
                logger.info("skip shard %s (all tensors ignored)", shard)
                return 0
            with safe_open(path, framework="pt", device="cpu") as f:
                for name in hits:
                    tensor = f.get_tensor(name)
                    param = params[name]
                    if tensor.shape != param.shape:
                        raise ValueError(
                            f"shape mismatch for {name}: "
                            f"ckpt {tuple(tensor.shape)} vs "
                            f"param {tuple(param.shape)}"
                        )
                    param.data.copy_(tensor.to(param.dtype))
                    with lock:
                        loaded.add(name)
            logger.info("loaded shard %s (%d tensors)", shard, len(hits))
            return len(hits)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            # map() yields in submission order; keep-alive from the main
            # thread once per completed shard
            for n_hits in pool.map(load_one, sorted(shards.items())):
                wanted += n_hits
                self._keepalive()
        missing = set(params) - loaded
        # non-persistent buffers (kv caches etc.) are not parameters and
        # are expected to stay uninitialized.
        if missing and strict:
            raise KeyError(f"missing tensors: {sorted(missing)[:8]}...")


def prefetch_weights(ckpt_dir: str, index_name: str = "model.safetensors.index.json",
                     workers: int = 8):
    """Prefetch safetensors shards into the Linux page cache (multi-threaded).

    Uses `workers` parallel threads (default 8) to read shards concurrently,
    saturating NFS aggregate bandwidth (~2-4 GB/s with 8 connections vs
    ~170 MB/s single-threaded). This keeps the page cache ahead of the
    16-thread ShardedWeightLoader, which can consume at 7+ GB/s from cache.

    The 2.2TB machine RAM comfortably holds the full 543-567GB checkpoint
    alongside the existing ~1.4TB page cache.

    Safe to call before build_model; returns immediately (background threads).
    """
    import ctypes
    import threading
    from concurrent.futures import ThreadPoolExecutor

    index_path = os.path.join(ckpt_dir, index_name)
    if not os.path.exists(index_path):
        logger.warning("prefetch: index not found at %s, skipping", index_path)
        return

    with open(index_path) as f:
        weight_map = json.load(f)["weight_map"]
    shards = sorted(set(weight_map.values()))

    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    POSIX_FADV_WILLNEED = 3
    total_bytes = sum(
        os.path.getsize(os.path.join(ckpt_dir, s))
        for s in shards if os.path.exists(os.path.join(ckpt_dir, s))
    )
    progress = {"done": 0, "bytes": 0}
    lock = threading.Lock()

    def _prefetch_one(shard: str):
        path = os.path.join(ckpt_dir, shard)
        if not os.path.exists(path):
            return 0
        size = os.path.getsize(path)
        fd = os.open(path, os.O_RDONLY)
        try:
            libc.posix_fadvise(fd, 0, 0, POSIX_FADV_WILLNEED)
            remaining = size
            while remaining > 0:
                chunk = min(remaining, 64 << 20)
                data = os.read(fd, chunk)
                if not data:
                    break
                remaining -= len(data)
                del data
        finally:
            os.close(fd)
        with lock:
            progress["done"] += 1
            progress["bytes"] += size
            if progress["done"] % 4 == 0 or progress["done"] == len(shards):
                logger.info(
                    "prefetch: %d/%d shards (%.1f/%.1f GB)",
                    progress["done"], len(shards),
                    progress["bytes"] / 1e9, total_bytes / 1e9)
        return size

    def _run():
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_prefetch_one, shards))
        logger.info("prefetch: done, %d shards, %.1f GB total",
                    len(shards), total_bytes / 1e9)

    t = threading.Thread(target=_run, daemon=True, name="nfs-prefetch")
    t.start()
    logger.info("prefetch: started %d workers for %d shards (%.1f GB) in %s",
                workers, len(shards), total_bytes / 1e9, ckpt_dir)
    return t


def build_model(
    ckpt_dir: str,
    max_batch_size: int = 1,
    max_seq_len: int = 8192,
    device: str = "cpu",
    strict: bool = True,
    n_layer_limit: Optional[int] = None,
    skip_mtp: bool = False,
) -> Transformer:
    """Construct the Transformer on CPU and load sharded BF16 weights.

    With `n_layer_limit`, only the first decoder layers are built and
    loaded (strict is relaxed automatically).

    With `skip_mtp`, MTP (multi-token-prediction) modules are dropped
    after construction: 0731's published checkpoint carries a DSpark
    draft structure (main_proj/markov_head/...) that does not match
    the vendored plain-MTP parameter names, so strict loading would
    raise KeyError. Hessian collection and probe measurement never
    drive model.mtp (streamed_forward walks model.layers only), so
    dropping it is safe for those paths."""
    args = model_args_from_config(
        os.path.join(ckpt_dir, "inference", "config.json"),
        max_batch_size=max_batch_size,
        max_seq_len=max_seq_len,
        n_layer_limit=n_layer_limit,
    )
    logger.info("ModelArgs: %s", args)
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        # keep construction on CPU regardless of the runtime device
        model = Transformer(args)
    finally:
        torch.set_default_dtype(prev_dtype)
    if skip_mtp and len(getattr(model, "mtp", [])) > 0:
        logger.info("skip_mtp: dropping %d MTP modules (DSpark ckpt "
                    "incompatible with plain-MTP names; not needed "
                    "for collection/measurement)", len(model.mtp))
        model.mtp = torch.nn.ModuleList()
    keepalive = None
    if device not in ("cpu", None):
        keepalive = torch.device(device)
    ShardedWeightLoader(ckpt_dir, keepalive_device=keepalive).load(
        model, strict=strict and n_layer_limit is None,
        ignore_prefixes=("mtp.",) if skip_mtp else (),
    )
    model.eval()
    return model


@torch.inference_mode()
def streamed_forward(
    model: Transformer,
    samples: torch.Tensor,
    device: torch.device,
    residency: str = "stream",
    batch_size: int = 1,
    on_layer_start=None,
    on_layer_done=None,
    act_ckpt_path: Optional[str] = None,
) -> None:
    """Run all samples through embedding + decoder layers.

    Only the compute-path modules (embed + layers) are driven; the LM
    head is skipped (logits are irrelevant for Hessian collection).

    Args:
        model: Transformer on CPU (residency "stream"/"cpu") or already
            placed ("map": caller moved modules to their devices first).
        samples: (n_samples, seq_len) long tensor on CPU.
        device: compute device for "stream" mode.
        residency: "cpu" | "stream" | "map".
        batch_size: sequences per forward inside each layer.
        on_layer_start/on_layer_done: optional callbacks(layer_idx)
            bracketing each layer (used to save/free Hessians).
        act_ckpt_path: optional activation-checkpoint file. After each
            layer the hidden states are written there (atomically); if
            the file already exists and matches (nsamples, seqlen,
            batch_size), forward resumes directly from that layer
            instead of re-running everything.
    """
    n_samples = samples.shape[0]
    device_cpu = torch.device("cpu")
    compute = device_cpu if residency == "cpu" else device

    def run_embedding(ids: torch.Tensor) -> torch.Tensor:
        if residency == "stream":
            model.embed.to(compute)
        h = model.embed(ids.to(compute))
        h = h.unsqueeze(2).repeat(1, 1, model.hc_mult, 1)
        if residency == "stream":
            model.embed.to(device_cpu)
        return h.to(device_cpu)

    start_layer = 0
    hidden = None
    if act_ckpt_path and os.path.exists(act_ckpt_path):
        try:
            ckpt = torch.load(act_ckpt_path, weights_only=False)
            if (
                ckpt["nsamples"],
                ckpt["seqlen"],
                ckpt["batch_size"],
            ) == (n_samples, samples.shape[1], batch_size):
                hidden = ckpt["hidden"]
                start_layer = ckpt["next_layer"]
                logger.info(
                    "resuming activations from layer %d (%s)",
                    start_layer,
                    act_ckpt_path,
                )
            else:
                logger.warning("act ckpt mismatch, starting from layer 0")
        except Exception as err:
            logger.warning("act ckpt unreadable (%s), starting over", err)

    if hidden is None:
        logger.info("embedding %d samples ...", n_samples)
        hidden = [
            run_embedding(samples[i : i + batch_size])
            for i in range(0, n_samples, batch_size)
        ]

    for layer_idx, layer in enumerate(model.layers):
        if layer_idx < start_layer:
            continue
        if on_layer_start is not None:
            on_layer_start(layer_idx)
        layer_device = compute
        if residency == "map":
            layer_device = next(layer.parameters()).device
        elif residency == "stream":
            layer.to(compute)
        logger.info(
            "layer %d/%d on %s ...",
            layer_idx,
            len(model.layers),
            layer_device,
        )
        t_layer = time.time()
        for bi, h in enumerate(hidden):
            ids = samples[bi * batch_size : (bi + 1) * batch_size]
            hidden[bi] = layer(
                h.to(layer_device), 0, ids.to(layer_device)
            ).to(device_cpu)
            if (bi + 1) % 16 == 0 or bi + 1 == len(hidden):
                logger.info(
                    "layer %d: %d/%d batches (%.0fs elapsed)",
                    layer_idx,
                    bi + 1,
                    len(hidden),
                    time.time() - t_layer,
                )
        if residency == "stream":
            layer.to(device_cpu)
        if on_layer_done is not None:
            on_layer_done(layer_idx)
        if act_ckpt_path:
            tmp = act_ckpt_path + ".tmp"
            t_save = time.time()
            torch.save(
                {
                    "hidden": hidden,
                    "next_layer": layer_idx + 1,
                    "nsamples": n_samples,
                    "seqlen": samples.shape[1],
                    "batch_size": batch_size,
                },
                tmp,
            )
            os.replace(tmp, act_ckpt_path)
            logger.info(
                "layer %d: act ckpt saved in %.0fs",
                layer_idx,
                time.time() - t_save,
            )
