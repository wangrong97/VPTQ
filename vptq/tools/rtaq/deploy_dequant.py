# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""DEPLOY (vq2a8 1103 layout) per-layer dequant into the vendored model.

Adapted from vllm-ascend-vq2a8/tools/overthinking/quant_measure.py
(2026-12) to make the VPTQ repo self-contained for RTAQ capture:
VQ2 spec-3.1 vectorized decode, MXFP4 decode, FP8 block128 dequant,
plus the empty-model / fill_layer / release_layer streaming helpers.

Memory model: DEPLOY stays in page cache (~90GB); each layer's dequant
result is filled on on_layer_start and released on on_layer_done, so
CPU RAM peak is about one layer (~13GB).
"""

import os
from concurrent.futures import ThreadPoolExecutor

import torch

TILE = 32
# MXFP4 ceil_x grid (msmodelslim MXWeightPerBlockCeilX): sign * v * 2^s.
_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def decode_vq2_fast(cb, pk, ods, n_out, n_in):
    """cb (N/32,K/32,16,2) pk (N/32,K/16,16,8) ods (N,) -> (N,K) fp32.

    Bit-exact with the spec-3.1 "4x1 vertical strip" layout: byte
    [k16, ki, b] low nibble -> row pair 2b, high nibble -> row pair
    2b+1, column j = 16*k16 + ki.
    """
    lut = cb.float()  # (N32,K32,16,2)
    b = pk.long()  # (N32,K16,ki,b)
    lo = b & 0xF
    hi = b >> 4
    n32s, k16s = b.shape[0], b.shape[1]
    n_idx = torch.arange(n32s)[:, None, None, None]
    k32 = (torch.arange(k16s) // 2)[None, :, None, None]
    v_lo = lut[n_idx, k32, lo]  # (N32,K16,ki,b,2)
    v_hi = lut[n_idx, k32, hi]
    # row = 32*n32 + 4*b + d: d=0,1 <- lo; d=2,3 <- hi
    rows = torch.stack(
        [v_lo[..., 0], v_lo[..., 1], v_hi[..., 0], v_hi[..., 1]], dim=-1
    )  # (N32,K16,ki,b,4)
    W = rows.permute(0, 3, 4, 1, 2).reshape(n_out, n_in)
    scale = (ods & 0xFFFFFFFF).to(torch.int32).view(torch.float32)
    return W * scale[:, None]


def decode_mxfp4(codes, scale_bytes, n_out, n_in):
    """v3 MXFP4 fields -> dense (n_out, n_in) fp32."""
    if scale_bytes.dtype != torch.uint8:
        scale_bytes = scale_bytes.view(torch.uint8)
    grid = torch.tensor(_GRID)
    lo = (codes & 0xF).long()
    hi = (codes >> 4).long()
    idx4 = torch.stack([lo, hi], dim=-1).reshape(n_out, n_in)
    s = (scale_bytes.long() - 127).exp2().repeat_interleave(
        TILE, dim=1
    )[:, :n_in]
    sign = torch.where((idx4 >> 3) == 1, -1.0, 1.0)
    return sign * grid[idx4 & 7] * s


def dequant_fp8_block128(w8, scale_e8m0):
    """F8_E4M3 x F8_E8M0 (128x128 blocks) -> fp32."""
    N, K = w8.shape
    sc = scale_e8m0.float()
    sc_full = (
        sc[:, None, :, None]
        .expand(N // 128, 128, K // 128, 128)
        .reshape(N, K)
    )
    return w8.float() * sc_full


class DeployDequant:
    """DEPLOY layer_NN.safetensors -> one layer's params (BF16 semantics).

    Keys align with the layer's named_parameters (attn.wq_a.weight /
    ffn.experts.0.w1.weight / ...). Generic rule (ckpt-key driven):
    *.weight with a sibling *.scale -> FP8 block128 dequant; *.scale
    skipped; everything else (norms/gate/hc/ape/indexer/tid2eid) as-is;
    routed-expert w13/w2 go through VQ2/MXFP4 decode.
    """

    def __init__(self, deploy_dir):
        from safetensors.torch import safe_open

        self.deploy = deploy_dir
        self._nr = safe_open(
            os.path.join(deploy_dir, "non_routed.safetensors"),
            framework="pt",
        )

    def global_tensor(self, name):
        return self._nr.get_tensor(name)

    def layer_tensors(self, li):
        from safetensors.torch import safe_open

        out = {}
        with safe_open(
            os.path.join(self.deploy, f"layer_{li:02d}.safetensors"),
            framework="pt",
        ) as f:
            keys = set(f.keys())

            def get(k):
                return f.get_tensor(k)

            def deq_expert(e):
                base = f"layers.{li}.ffn.experts.{e}"
                res = {}
                for proj in ("w13", "w2"):
                    if f"{base}.{proj}.codebooks" in keys:
                        W = decode_vq2_fast(
                            get(f"{base}.{proj}.codebooks"),
                            get(f"{base}.{proj}.packed_indices"),
                            get(f"{base}.{proj}.out_dim_scale"),
                            get(f"{base}.{proj}.out_dim_scale").shape[0],
                            get(f"{base}.{proj}.packed_indices").shape[1]
                            * 16,
                        )
                    elif f"{base}.{proj}.weight" in keys:  # MXFP4
                        codes = get(f"{base}.{proj}.weight")
                        W = decode_mxfp4(
                            codes,
                            get(f"{base}.{proj}.scale"),
                            codes.shape[0],
                            codes.shape[1] * 2,
                        )
                    else:
                        raise KeyError(f"{base}.{proj} 缺失")
                    if proj == "w13":
                        # natural_gate_then_up: first half gate(w1),
                        # second half up(w3)
                        half = W.shape[0] // 2
                        res[f"ffn.experts.{e}.w1.weight"] = W[:half]
                        res[f"ffn.experts.{e}.w3.weight"] = W[half:]
                    else:
                        res[f"ffn.experts.{e}.w2.weight"] = W
                return res

            with ThreadPoolExecutor(max_workers=16) as pool:
                for res in pool.map(deq_expert, range(256)):
                    out.update(res)

            for k in keys:
                if not k.startswith(f"layers.{li}."):
                    continue
                if ".ffn.experts." in k:
                    continue
                tail = k[len(f"layers.{li}."):]
                if tail.endswith(".scale"):
                    continue
                base, _, field = k.rpartition(".")
                if field == "weight" and f"{base}.scale" in keys:
                    out[tail] = dequant_fp8_block128(
                        get(k), get(f"{base}.scale")
                    )
                else:
                    out[tail] = get(k)
        return out


def build_empty_model(config_dir, max_seq_len, layer_limit=None):
    """Vendored Transformer on CPU, BF16 default dtype, mtp stripped."""
    from vptq.tools.deepseek_v4.loader import model_args_from_config
    from vptq.tools.deepseek_v4.model import Transformer

    args = model_args_from_config(
        os.path.join(config_dir, "inference", "config.json"),
        max_batch_size=1,
        max_seq_len=max_seq_len,
        n_layer_limit=layer_limit,
    )
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        model = Transformer(args)
    finally:
        torch.set_default_dtype(prev)
    if len(getattr(model, "mtp", [])) > 0:
        model.mtp = torch.nn.ModuleList()
    model.eval()
    return model


def fill_layer(model, li, tensors):
    params = dict(model.layers[li].named_parameters())
    for name, t in tensors.items():
        if name not in params:
            raise KeyError(f"层 {li} 参数不匹配: {name}")
        p = params[name]
        if p.numel() > 0 and tuple(t.shape) != tuple(p.shape):
            raise ValueError(
                f"shape mismatch {name}: "
                f"{tuple(t.shape)} vs {tuple(p.shape)}"
            )
        p.data = t.to(p.dtype)


def release_layer(model, li):
    for p in model.layers[li].parameters():
        p.data = torch.empty(0, dtype=p.dtype)
