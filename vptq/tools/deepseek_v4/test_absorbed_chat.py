#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""快速验证吸收版(absorbed)权重是否能正常对话。

加载吸收版 ckpt(vendored 模型,map 驻留 8 卡),
跑一个简单 prompt 生成 ~50 token,检查输出是否连贯。
如果旋转折叠有 bug,输出会是乱码。

用法:
  python3 -m vptq.tools.deepseek_v4.test_absorbed_chat \
      --ckpt /mnt/share/w00608002/weights/DeepSeek-V4-Flash-0731-bf16-absorbed
"""

import argparse
import logging
import time

import torch

from vptq.tools.deepseek_v4.loader import build_model, prefetch_weights

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("vptq.test_absorbed")


@torch.inference_mode()
def generate(model, ids, device, n_tokens=50):
    """Greedy decode on the vendored model(简化版,不采 KV cache 复用)。"""
    generated = []
    cur = ids.clone()
    # head 参数所在设备(map 摆卡:embed/head/norm 都在最后一张卡)
    head_dev = model.hc_head_fn.device
    for step in range(n_tokens):
        # 全序列前向(慢但简单;只测 50 步)
        h = model.embed(cur.to(model.embed.weight.device))
        h = h.unsqueeze(2).repeat(1, 1, model.hc_mult, 1)
        for layer in model.layers:
            layer_dev = next(layer.parameters()).device
            h = layer(h.to(layer_dev), 0, cur.to(layer_dev))
        # vendored Transformer 无 forward_head;直接调 ParallelHead:
        # head(x, hc_fn, hc_scale, hc_base, norm) → logits
        # h 必须移到 head 参数所在设备(最后一层与 head 可能不同卡)
        logits = model.head(
            h.to(head_dev), model.hc_head_fn, model.hc_head_scale,
            model.hc_head_base, model.norm)
        # get_logits 内部已 x[:, -1] 取末位置,返回 (batch, vocab) 二维
        next_id = logits[0].argmax().item()
        # 无 EOS 检查(vendored Transformer 无 .args;生成到 n_tokens 上限)
        generated.append(next_id)
        cur = torch.cat([cur, torch.tensor([[next_id]], dtype=cur.dtype)], dim=1)
        if (step + 1) % 10 == 0:
            logger.info("generated %d tokens...", step + 1)
    return generated


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True,
                   help="吸收版 ckpt 目录")
    p.add_argument("--devices", default="npu:0,npu:1,npu:2,npu:3,npu:4,npu:5,npu:6,npu:7")
    p.add_argument("--n-tokens", type=int, default=50)
    p.add_argument("--prompt",
                   default="Explain the Pythagorean theorem in one sentence, then calculate the hypotenuse of a 3-4-5 triangle.")
    a = p.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.ckpt)

    logger.info("=== 吸收版权重对话验证 ===")
    logger.info("prompt: %s", a.prompt[:80])

    # prefetch + build
    t0 = time.time()
    prefetch_weights(a.ckpt)
    model = build_model(a.ckpt, max_batch_size=1, max_seq_len=2048,
                        device="cpu", skip_mtp=True)

    # map 驻留(layers 分摊;embed/head/norm 及独立 hc_head 参数全放末卡)
    devices = [torch.device(d.strip()) for d in a.devices.split(",")]
    n_layers = len(model.layers)
    base, rem = divmod(n_layers, len(devices))
    bounds, start = [], 0
    for di in range(len(devices)):
        cnt = base + (1 if di < rem else 0)
        bounds.append((start, start + cnt))
        start += cnt
    for di, (lo, hi) in enumerate(bounds):
        for i in range(lo, hi):
            model.layers[i].to(devices[di])
    last = devices[-1]
    model.embed.to(last)
    if hasattr(model, 'head') and model.head is not None:
        model.head.to(last)
    if hasattr(model, 'norm'):
        model.norm.to(last)
    # hc_head_fn/base/scale 是 Transformer 上的独立 Parameter(不属于 head),
    # 必须显式移动——否则 head(x, hc_fn, ...) 跨设备报 ERR01002
    model.hc_head_fn.data = model.hc_head_fn.data.to(last)
    model.hc_head_base.data = model.hc_head_base.data.to(last)
    model.hc_head_scale.data = model.hc_head_scale.data.to(last)
    logger.info("模型加载+摆放耗时 %.0fs", time.time() - t0)

    ids = tok(a.prompt, return_tensors="pt").input_ids
    logger.info("输入 %d tokens", ids.shape[1])

    # 生成
    t1 = time.time()
    gen_ids = generate(model, ids, devices[-1], n_tokens=a.n_tokens)
    gen_time = time.time() - t1
    text = tok.decode(gen_ids, skip_special_tokens=True)

    logger.info("=== 生成结果(%d tokens, %.1fs)===", len(gen_ids), gen_time)
    logger.info("OUTPUT: %s", text[:500])

    # 启发式检查
    if len(text) < 10:
        logger.error("❌ 输出过短,可能乱码")
        return 1
    printable = sum(c.isprintable() or c == '\n' for c in text) / len(text)
    if printable < 0.9:
        logger.error("❌ 不可打印字符过多(乱码)")
        return 1
    tail = text[-60:]
    if tail.count(tail[-10:]) >= 5:
        logger.error("❌ 尾部循环")
        return 1
    logger.info("✅ 对话验证通过(长度=%d,可打印率=%.3f)", len(text), printable)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
