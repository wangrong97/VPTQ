#!/bin/bash
# =============================================================================
# DeepSeek-V4-Flash VQ2A8(vllm-ascend)服务启动
#
# 适配自 eplb/vllm-ascend 的 run_w2a8_graph.sh(E1: W2A8 · DP8 · 图模式基线):
#   - 模型指向 quantize_dsv4_final.sh deploy 产物(vq2a8 mixed gs32)
#   - VQ2A8 硬约束:① 图模式 GS32 full_graph(mode=0+FULL_DECODE_ONLY
#     +capture_sizes=[1]+max_num_seqs=1)吞吐靠 DP8 并发 8×B1
#     ② 同步调度 ③ additional-config 带 vq2a8 块 ④ block-size 32
#     ⑤ DP8 需 gs32_graph_routed_rows=dp_size×topk=48
#   - 运行时库直接复用 eplb 仓库预编译产物(build/vq2a8-gs32-runtime/)
# =============================================================================
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HCCL_EXEC_TIMEOUT=3600
export ACL_DEVICE_SYNC_TIMEOUT=3600

REPO=/mnt/share/w00608002/work/eplb/vllm-ascend
MODEL=/mnt/share/w00608002/weights/DeepSeek-V4-Flash-vptq-final-vq2a8
PORT=${PORT:-9000}

vllm serve "$MODEL" \
--max-model-len 135000 \
--safetensors-load-strategy 'prefetch' \
--max-num-batched-tokens 4096 \
--served-model-name dsv \
--gpu-memory-utilization 0.9 \
--enable-expert-parallel \
--no-async-scheduling \
--max-num-seqs 1 \
--port "$PORT" \
--block-size 32 \
--no-enable-prefix-caching \
--tokenizer-mode deepseek_v4 \
--tool-call-parser deepseek_v4 \
--enable-auto-tool-choice \
--reasoning-parser deepseek_v4 \
--data-parallel-size 8 \
--api-server-count 1 \
--compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1], "max_cudagraph_capture_size": 1, "cudagraph_num_of_warmups": 1}' \
--additional-config '{"enable_cpu_binding": "True", "ascend_compilation_config": {"enable_npugraph_ex": false}, "multistream_dsv4_dsa_overlap": false, "vq2a8": {"gs32_library": "'$REPO'/build/vq2a8-gs32-runtime/libvq2a8_gs32_stage.so", "gs32_binary": "'$REPO'/build/vq2a8-gs32-runtime/mixed_w2w4_moe_ffn.o", "gs32_execution": "full_graph", "gs32_fusion": "none", "gs32_graph_routed_rows": 48, "eplb": "off", "eplb_options": {"K": 8, "R_vq2": 16, "R_mx4": 8, "n_stage": 2, "w_lo": 0.2, "w_hi": 5.0, "ewma_lambda": 0.05}}}'
