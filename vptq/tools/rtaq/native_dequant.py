# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""RTAQ capture provider for the NATIVE DeepSeek-V4-Flash-0731 weights.

Native release format (see vptq/tools/deepseek_v4/regen_bf16.py):
  routed experts: weight I8 [out, in//2] = FP4-E2M1 packed (even element
                  in low nibble) + scale E8M0 [out, in//32] (block 32);
  shared experts / attention etc.: weight F8_E4M3 + scale E8M0 in
                  128x128 blocks;
  everything else (BF16 params / norms / hc_* / tid2eid): no scale
                  sibling, passthrough.

Decoding reuses regen_bf16.regen_tensor (the same code that produced
the dense BF16 source ckpts), so the capture domain is bit-identical
to the old pipeline's view of the native model.

Same interface as DeployDequant (global_tensor / layer_tensors) so
closing_capture can swap capture domains (paper-faithful: identify
termination experts on the ORIGINAL model, protect the quantized one;
2026-12-21 user directive).

Memory model: shards stay in page cache (~270GB); like DeployDequant,
one layer is materialized at a time by streamed_forward.
"""

import json
import os

import torch  # noqa: F401  (regen_bf16 依赖 torch 环境)

from vptq.tools.deepseek_v4.regen_bf16 import regen_tensor


class NativeDequant:
    """Native HF safetensors -> one layer's params (BF16 semantics).

    Keys align with the layer's named_parameters, identical to
    DeployDequant.layer_tensors: tails of `layers.{li}.` (e.g.
    attn.wq_a.weight / ffn.experts.0.w1.weight). Decode rule comes from
    regen_bf16.regen_tensor with the default nibble order (low-first).
    """

    def __init__(self, native_dir):
        from safetensors import safe_open

        self.dir = native_dir
        with open(
            os.path.join(native_dir, "model.safetensors.index.json"),
            encoding="utf-8",
        ) as f:
            self._map = json.load(f)["weight_map"]
        self._open = safe_open
        self._handles = {}

    def _handle(self, shard):
        h = self._handles.get(shard)
        if h is None:
            h = self._open(os.path.join(self.dir, shard), framework="pt")
            self._handles[shard] = h
        return h

    def _tensor(self, name):
        return self._handle(self._map[name]).get_tensor(name)

    def _regen(self, name):
        tensors = {name: self._tensor(name)}
        if name.endswith(".weight"):
            skey = name[: -len(".weight")] + ".scale"
            if skey in self._map:
                tensors[skey] = self._tensor(skey)
        out = regen_tensor(name, tensors, high_first=False)
        assert out is not None
        return out

    def global_tensor(self, name):
        return self._regen(name)

    def layer_tensors(self, li):
        prefix = f"layers.{li}."
        keys = [
            k
            for k in sorted(self._map)
            if k.startswith(prefix)
            and not k[len(prefix):].endswith(".scale")
        ]
        # 每层 ~789 个张量,单线程顺序读是 S1 主瓶颈之一;
        # safe_open 只读句柄线程安全(对照 DeployDequant 同款池化),
        # 16 线程读盘+解码(2026-12-21 优化 B)
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=16) as pool:
            results = pool.map(
                lambda k: (k[len(prefix):], self._regen(k)), keys
            )
        return dict(results)
