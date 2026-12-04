# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Access layer for collected Hessian checkpoints (layer_XXXX.pt)."""

import logging
import os
from typing import Callable, Dict, Optional, Tuple

import torch

logger = logging.getLogger("vptq.quantize.hessian")

# Hessian group keys whose activations live in the (Hadamard-rotated)
# residual basis and therefore need H' = R^T H R when the checkpoint was
# Hadamard-absorbed (vptq/tools/deepseek_v4/rotate_ckpt.py). These are the
# groups feeding input-side-rotated weights: mlp_in (w1/w3/router) and the
# attention linears that read the normalized residual stream.
_ROTATED_ATTN_KEYS = frozenset(
    {
        "attn.wq_a",
        "attn.wkv",
        "attn.compressor.wkv",
        "attn.compressor.wgate",
        "attn.indexer.weights_proj",
    }
)


def is_rotated_group(group_key: str, wrap: bool = False) -> bool:
    """True if the group needs H' = R^T H R.

    Absorbed mode (rotate_ckpt): only input-side-rotated weights need it
    (w2 was rotated output-side, H unchanged). Wrap mode
    (W -> W @ R quantize -> Q(WR) @ R, all leaves input-side): every
    quantized expert leaf sees rotated inputs, so the per-expert w2
    groups rotate too.
    """
    if group_key.endswith("mlp_in"):
        return True
    if wrap and (
        (group_key.startswith("ffn.experts.") and group_key.endswith(".w2"))
        or (
            group_key.startswith("mlp.experts.")
            and group_key.endswith("down_proj")
        )
    ):
        # qwen3_5_moe packed 布局的 per-expert down_proj 同理（wrap 模式
        # 全部量化叶子都是输入侧）
        return True
    return group_key in _ROTATED_ATTN_KEYS


# DeepSeek-V4 weight name -> Hessian group key.
# Callable: ffn.experts.{i}.w1 -> ffn.experts.{i}.mlp_in etc.
def hessian_key_of(weight_name: str) -> Optional[str]:
    """Map a model weight name to its Hessian group key in the
    collected layer_XXXX.pt files. Returns None if the weight has no
    Hessian (not meant to be quantized)."""
    n = weight_name
    if n.startswith("mtp."):
        return None
    # strip the trailing ".weight" so rpartition sees the op name
    base = n[: -len(".weight")] if n.endswith(".weight") else n
    head, _, leaf = base.rpartition(".")
    nn = "." + n  # prefix-safe containment ("attn.x" matches ".attn.")
    if ".ffn.experts." in nn:
        # ffn.experts.7.w1/w3 -> ffn.experts.7.mlp_in ; .w2 -> .w2
        if leaf in ("w1", "w3"):
            return f"{head}.mlp_in"
        if leaf == "w2":
            return base
        return None
    if ".ffn.shared_experts." in nn:
        if leaf in ("w1", "w3"):
            return f"{head}.mlp_in"
        if leaf == "w2":
            return base
        return None
    if n.endswith("ffn.gate.weight"):
        # router input == shared expert input
        return n[: -len("ffn.gate.weight")] + "ffn.shared_experts.mlp_in"
    if ".attn." in nn:
        if leaf == "wo_a":
            # grouped: handled separately via attn.wo_a_input.g{g}
            return None
        if leaf in (
            "wq_a",
            "wq_b",
            "wkv",
            "wo_b",
            "wgate",
            "weights_proj",
        ):
            return base
    return None


class HessianStore:
    """Lazy loader for collected Hessian layer files.

    Caches one layer file at a time (files are ~21GB each).
    If `rotation_path` (a rotation.safetensors written by rotate_ckpt) is
    given, input-side groups are returned rotated (H' = R^T H R,
    inv' = R^T inv R) to match the Hadamard-absorbed checkpoint.
    `wrap=True` selects wrap-mode semantics (quantize W @ R from an
    UNROTATED checkpoint, wrap the result back with Q(WR) @ R): the
    per-expert w2 groups are rotated as well (w2 is input-side in this
    scheme, unlike the absorbed pipeline).
    """

    def __init__(
        self,
        hessian_dir: str,
        rotation_path: Optional[str] = None,
        wrap: bool = False,
        identity_dims: Optional[Callable[[str], int]] = None,
    ):
        self.dir = hessian_dir
        self.wrap = wrap
        # 缺组回退单位阵的维度（模型相关）：None = DSV4 语义（.w2→2048，
        # 其余→4096）；qwen3_5_moe 传 mlp_in→hidden / down_proj→inter
        self.identity_dims = identity_dims
        self._cache_idx: Optional[int] = None
        self._cache: Optional[Dict[str, dict]] = None
        self._cache_rot: Optional[str] = None
        # Cholesky 逆缓存:同一(层,组)的 H⁻¹ Cholesky 只算一次。
        # 此前 256 个专家共享一个 Hessian 组(mlp_in)却各自重算逆——
        # 4096² Cholesky × 256 专家 × 43 层 = 11008 次重复,是量化慢的主因。
        # 缓存 key 含 layer_idx(每层 H 不同);换层时清上一层缓存防内存累积。
        self._inv_cache: Dict[Tuple[int, str], torch.Tensor] = {}
        self.R: Optional[torch.Tensor] = None
        if rotation_path:
            if self.wrap:
                # 2026-10-12 起 wrap 模式 R 为分块随机 Hadamard（块 32，
                # hadamard.wrap_rotation 派生），与 W 侧 run.py maybe_wrap /
                # rebuild 折回共用同一派生源；rotation 文件仅作为启用旋转的
                # 开关（其 global_rotation 是旧全局版，不再断言一致）。
                from vptq.tools.quantize.hadamard import wrap_rotation

                self.R = wrap_rotation(4096)
                logger.info(
                    "wrap mode: derived block-Hadamard R (block=%d) for "
                    "4096-d groups; rotation file %s used as switch only",
                    32, rotation_path,
                )
            else:
                from safetensors.torch import load_file

                self.R = load_file(rotation_path)["global_rotation"].float()
                logger.info("Hadamard rotation loaded from %s", rotation_path)

    def _load(self, layer_idx: int) -> Dict[str, dict]:
        if self._cache_idx != layer_idx:
            path = os.path.join(self.dir, f"layer_{layer_idx:04d}.pt")
            logger.info("loading %s", path)
            self._cache = torch.load(path, weights_only=False)
            # 采集侧直接旋转的层文件带 __rotation__ 保留键:读入的 H
            # 已是 RᵀHR,本侧不再做变换(pop 掉避免被当成 group)
            self._cache_rot = self._cache.pop("__rotation__", None)
            if self._cache_rot:
                logger.info(
                    "layer %d: on-disk H already rotated (%s); "
                    "skipping RᵀHR at load", layer_idx, self._cache_rot,
                )
            self._cache_idx = layer_idx
        return self._cache

    def get(
        self, layer_idx: int, group_key: str
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Return (hessian, inv_hessian or None) for a group."""
        entry = self._load(layer_idx).get(group_key)
        if entry is None:
            # 小语料（如 calibR9 49 条）下 0 命中的冷门专家无 Hessian 组：
            # 回退单位阵——加权退化为均匀、误差传播退化为近恒等，
            # 该专家等价朴素 VQ（无校准信息下的最保守行为）
            if self.identity_dims is not None:
                n = self.identity_dims(group_key)
            else:
                n = 2048 if group_key.endswith(".w2") else 4096
            logger.warning(
                "group %s missing at layer %d (zero-hit expert); "
                "fall back to identity Hessian (%dx%d)",
                group_key,
                layer_idx,
                n,
                n,
            )
            return torch.eye(n), None
        H, inv = entry["hessian"], entry.get("inv_hessian")
        # 采集侧已直接旋转(层文件 __rotation__ 标记):H 落盘即 RᵀHR。
        # 此时量化必须同样开旋转(W 侧 W@R),否则坐标系错配,直接报错
        # 而不是静默给出错误的量化。
        if getattr(self, "_cache_rot", None) == "wrap-block32-seed0":
            if self.R is None:
                raise RuntimeError(
                    "layer file was collected WITH wrap rotation "
                    "(__rotation__=wrap-block32-seed0) but quantize "
                    "did not enable rotation; pass --wrap-rotation "
                    "(W side) — the H transform is skipped automatically"
                )
            return H, inv
        # wrap 模式可以不依赖 rotation 文件：R 一律按输入维派生
        # (wrap_rotation(dim, seed=0)，跨进程逐位一致)。DSV4 的 wrap 走
        # 文件 R 校验路径（self.R 非 None），行为不变。
        if self.R is not None and is_rotated_group(group_key, wrap=self.wrap):
            R = self.R
            if self.wrap:
                # wrap 模式：按输入维统一派生分块 R（4096 与 w2 的 2048），
                # 与 W 侧同一来源，杜绝两侧错配。
                from vptq.tools.quantize.hadamard import wrap_rotation
                R = wrap_rotation(H.shape[-1])
            else:
                R = self.R
            H = R.t() @ H.float() @ R
            if inv is not None:
                inv = R.t() @ inv.float() @ R
        return H, inv

    def cholesky_upper(
        self, layer_idx: int, group_key: str, damp: float = 0.01
    ) -> torch.Tensor:
        """Upper Cholesky factor of the damped inverse Hessian.

        Memoized per (layer, group): the 256 routed experts share one
        Hessian group (mlp_in), so without this cache each expert
        recomputed the same 4096² inverse — 11008 identical Choleskys
        per model. Cache is cleared on layer change (H differs per
        layer; keeping only the current layer bounds memory)."""
        key = (layer_idx, group_key)
        # 换层时清上一层缓存(H 每层不同,且 Cholesky 因子占内存大)
        stale = [k for k in self._inv_cache if k[0] != layer_idx]
        for k in stale:
            del self._inv_cache[k]
        if key not in self._inv_cache:
            hessian, inv = self.get(layer_idx, group_key)
            if inv is not None:
                L = torch.linalg.cholesky(inv.double())
                self._inv_cache[key] = L.t().float()
            else:
                from vptq.tools.quantize.vq import cholesky_upper_of_inv

                self._inv_cache[key] = cholesky_upper_of_inv(hessian, damp)
        return self._inv_cache[key]

    def group_keys(self, layer_idx: int):
        return sorted(self._load(layer_idx).keys())
