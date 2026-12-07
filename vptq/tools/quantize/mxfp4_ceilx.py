# -------------------------------------------------------------------------
# Standalone MXFP4 ceil_x (c7.25) quantize-dequantize, ported from
# msmodelslim's MXWeightPerBlockCeilX (msmodelslim/core/quantizer/impl/
# ceil_x.py + ir/api/impl/mx_quantization.py). Used by rebuild_bf16.py
# --fallback-mxfp4 to pre-quantize fallback experts in wrap domain:
#   V = W @ R (block-diag Hadamard, block=32, seed=0) ->
#   Vdq = mxfp4_ceilx_roundtrip(V, 7.25) -> part = Vdq @ R^T -> BF16 part.
# Final e4m3 cast stays in msmodelslim via yaml rule B scale_one.
# -------------------------------------------------------------------------

import torch
import torch.nn.functional as F

# MXFP4 finfo (ir/qal/qbase.py): ebits=2, mbits=3, emax=2, scale_bits=8.
_EMAX = 2
_SCALE_EMAX = 2 ** (8 - 1) - 1  # 127
_EPS = 9.6e-7


def mxfp4_ceilx_roundtrip(
    w: torch.Tensor,
    ceil_x_value: float = 7.25,
    block_size: int = 32,
) -> torch.Tensor:
    """Quantize-dequantize ``w`` (float, [out_f, in_f]) as MXFP4 with the
    ceil_x shared-exponent rule; returns a same-shape float tensor.

    shared_exp s = ceil(log2(amax / c + eps)), clipped to
    [-scale_emax - emax, scale_emax - emax] = [-129, 125].

    Grid per 32-block: sign * v * 2^s with v in {0, .5, 1, 1.5, 2, 3, 4, 6}
    (private exp clipped to [0, 2]; mantissa floor(x/2^s/2^pe*2+0.5)/2;
    flush-to-zero at s < -127). Input dim is zero-padded to a multiple of
    block_size and the padding is dropped on return.
    """
    x = w.detach().to(torch.float32)
    n, d = x.shape
    pad = (-d) % block_size
    if pad:
        x = F.pad(x, (0, pad))
    xb = x.view(n, -1, block_size)

    amax = xb.abs().amax(dim=-1, keepdim=True)
    shared_exp = torch.ceil(torch.log2((amax / ceil_x_value).clamp(min=0) + _EPS))
    shared_exp = shared_exp.clip(-_SCALE_EMAX - _EMAX, _SCALE_EMAX - _EMAX)

    x_biased = xb.abs() / torch.exp2(shared_exp)
    # min_exp = -(2**(ebits-1)) + 2 = 0 for MXFP4
    private_exp = torch.clip(
        torch.floor(torch.log2(x_biased + _EPS)), 0, _EMAX
    )
    man_shift = 3 - 2  # mbits - 2
    mant = torch.floor(x_biased / torch.exp2(private_exp) * 2 ** man_shift + 0.5)
    v = mant / 2 ** man_shift * torch.exp2(private_exp)
    v = v.clip(max=2 ** _EMAX * (2 ** (man_shift + 1) - 1) / 2 ** man_shift)
    # flush subnormal blocks
    v = torch.where(shared_exp < -127, torch.zeros_like(v), v)
    out = xb.sign() * v * torch.exp2(shared_exp)

    return out.view(n, -1)[:, :d].to(w.dtype)


# MXFP4 编码网格:code 低 3 位 = mantissa 下标,高位 = 符号
_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def mxfp4_ceilx_encode(
    w: torch.Tensor,
    ceil_x_value: float = 7.25,
    block_size: int = 32,
):
    """与 mxfp4_ceilx_roundtrip 同一套 ceil_x 规则的**编码**:
    返回 (codes, scale) 而非反量化浮点。

      codes: uint8 (n, d_packed//2),每字节两个 4bit 码,
             低 nibble = 偶数列(与 vq2a8 导出的 LSB-first 约定一致);
      scale: uint8 (n, d//32),字节值 = shared_exp + 127(E8M0 位型,
             与运行时 F8_E8M0 逐字节相同)。

    码值 = sign<<3 | grid_index;目标网格是**标准 MXFP4 部署网格**
    {0,.5,1,1.5,2,3,4,6}(运行时 mxfp4_weight/mxfp4_scale 的解码网格)。
    注意:mxfp4_ceilx_roundtrip 用的是半步长网格(mant 为 0.5 的整数倍,
    pe∈{0,1,2} 扩展值域),那是 rebuild_bf16 的 BF16 域近似,不是部署网格
    —— 两者同用 ceil_x 共享指数,但量化点集不同,输出不完全一致属预期。
    """
    x = w.detach().to(torch.float32)
    n, d = x.shape
    pad = (-d) % block_size
    if pad:
        x = F.pad(x, (0, pad))
    xb = x.view(n, -1, block_size)

    amax = xb.abs().amax(dim=-1, keepdim=True)
    shared_exp = torch.ceil(torch.log2((amax / ceil_x_value).clamp(min=0) + _EPS))
    shared_exp = shared_exp.clip(-_SCALE_EMAX - _EMAX, _SCALE_EMAX - _EMAX)

    x_biased = xb.abs() / torch.exp2(shared_exp)
    # 标准 E2M1 网格自带隐含指数(0.5~6 非均匀间隔),直接取最近网格点;
    # 不需要 roundtrip 的 private_exp 机制(那是 BF16 域近似的产物)
    grid = torch.tensor(_GRID, dtype=torch.float32)
    mid = (grid[1:] + grid[:-1]) / 2
    idx = torch.bucketize(x_biased, mid)          # 最近网格下标
    sign = (xb < 0)
    code = (sign.to(torch.uint8) << 3) | idx.to(torch.uint8)

    scale_byte = (shared_exp + _SCALE_EMAX).to(torch.uint8)  # E8M0: bias 127
    # flush subnormal 块:E8M0 全零刻度 → 0(与 roundtrip 一致)
    scale_byte = torch.where(
        shared_exp < -127, torch.zeros_like(scale_byte), scale_byte)
    code = torch.where(
        shared_exp < -127, torch.zeros_like(code), code)

    codes = code.view(n, -1)                      # (n, d_padded)
    lo = codes[:, 0::2]
    hi = codes[:, 1::2]
    packed = (lo | (hi << 4)).contiguous()        # (n, d_padded//2)
    # scale:E8M0 位型(b+127),dtype 标记 float8_e8m0fnu(repack 要求
    # F8_E8M0,1103 参考导出同款)
    scale_f8m0 = scale_byte.view(torch.float8_e8m0fnu)
    return (packed[:, :d // 2],
            scale_f8m0.view(n, -1)[:, : (d + 31) // 32])
