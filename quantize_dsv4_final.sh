#!/bin/bash
# =============================================================================
# DeepSeek-V4-Flash 专家量化 + vllm-ascend 直通 —— 一键整合版（2026-12-01）
#
# 量化产物不重建 BF16:export_vq2a8 直接消费 .parts 的 QuantizedWeight,
# 一步导出 vllm-ascend(work/eplb/vllm-ascend,vq2a8 分支)可服务格式。
#
#   bash quantize_dsv4_final.sh prepare    # S0 源 BF16 重生成（0731 FP4/FP8 → 稠密 BF16）
#   bash quantize_dsv4_final.sh collect    # S1 Hessian 采集（基线机制 + 直接旋转）
#   bash quantize_dsv4_final.sh quantize   # S2 8 卡分片量化（看门狗）
#   bash quantize_dsv4_final.sh deploy     # S3 量化产物 → vllm-ascend vq2a8 格式
#   bash quantize_dsv4_final.sh all        # S0→S3 一键全跑（幂等续跑）
#   bash quantize_dsv4_final.sh status|stop
#
# S0 说明:0731 原生发布是块量化格式（routed 专家 FP4-E2M1 打包 + 每行 32 列
#   E8M0 尺度；shared/attn FP8-E4M3 + 128×128 块尺度），vendored 模型只支持
#   BF16 推理 —— prepare 把尺度折回、重生成稠密 BF16（逐 shard 幂等;
#   该稠密源仅供 Hessian 采集/fallback 专家/rest 张量取材,不再生成部署 BF16）。
# S3 部署链:fallback 名单 → export_vq2a8(源 v3)→ repack(W8A8 非路由)
# → serve_dsv4_vq2a8.sh 启动(eplb/vllm-ascend,复用其预编译 gs32 运行时)
#
# ----------------------------- 最终配置(2026-12-03 用户修正) -------------------
# 统一"分块 32 Hadamard 可融合旋转"路线:
# 1) prepare:rotate_ckpt 用 block_hadamard_matrix(dim, block=32, seed 0)
#      (与 wrap_rotation 同一派生源)——attention/router/embed/head/hc 全折叠
#      到「分块 32 吸收版」ckpt;残差流整体换基,旋转融进权重。
# 2) collect:ckpt 用**分块 32 吸收版**(旋转后模型)——激活自然在旋转域,
#      落盘即 RᵀHR,无需量化时变换;原始域采集完全取消。
# 3) quantize:ckpt 用**同一份分块 32 吸收版**,**不加 --rotation/--wrap-rotation**
#      (权重已带旋转,Hessian 也在同一域)——量化不再做任何旋转。
# 其余四项不变:out-dim 归一化(--row-fp8)、32x32 tile(ct32)、基线采集机制
# (无 token-floor)、无 perm。
#
# 演化谱系：tile16 → t32x32 → rf32wfb → rf32wfbct32 → 本脚本（详见 SHELL_INDEX.md）
# =============================================================================
set -u
cd "$(dirname "$0")"

# ------------------------------ 路径配置(全部真实存在,2026-12-01 核实) -------
# 源:0731 原生发布(FP4/FP8 块量化格式)→ prepare 阶段重生成稠密 BF16
SRC=/mnt/share/w00608002/weight/DeepSeek-V4-Flash-0731
DATA_DIR=/mnt/share/w00608002/weight
DATA_FILE=/mnt/share/w00608002/weight/calib_corpus_R9tau.jsonl
# 输出根(36T 可用;旧 /mnt/share/w00608002/weights 挂载点已消失,在此重建)
OUT_ROOT=/mnt/share/w00608002/weights
CKPT=$OUT_ROOT/DeepSeek-V4-Flash-0731-bf16-dense
# 分块 32 吸收版 ckpt(block32 Hadamard,rotate_ckpt 产物;与 wrap_rotation 同源)
ABSORBED=$OUT_ROOT/DeepSeek-V4-Flash-0731-bf16-absorbed-block32
# Hessian:在分块 32 吸收版上采,落盘即 RᵀHR(新目录,不与原 calibR9-raw 混用)
HESSIAN_DIR=$OUT_ROOT/hessians/DeepSeek-V4-Flash-calibR9-block32-rot
# 旋转矩阵文件(仅供备查/对齐验证;量化不再用它变换)
ROTATION=$ABSORBED/rotation.safetensors
OUTPUT_DIR=$OUT_ROOT/quant/dsv4-final-ct32x32-rowfp8-block32-abs
ACT_CKPT=/root/act_ckpt_final.pt
STAGING=/root/final_staging
COLLECT_LOG=$HESSIAN_DIR/collect.log
STATE=/tmp/dsv4_final_state
mkdir -p "$STATE" 2>/dev/null || true

# ------------------------------ S0:预检 + 源 BF16 重生成 ----------------------
preflight() {
    local bad=0
    for p in "$SRC/model.safetensors.index.json" "$SRC/inference/config.json" \
             "$DATA_FILE"; do
        [ -e "$p" ] || { echo "缺失输入:$p"; bad=1; }
    done
    command -v npu-smi >/dev/null || echo "警告:本机无 npu-smi(collect/quantize 需要 NPU)"
    local free_tb
    free_tb=$(df -T /mnt/share 2>/dev/null | awk 'NR==2{printf "%.0f", $5/2^40}')
    echo "存储可用:约 ${free_tb}TiB(全流程约需 2.5TiB)"
    [ $bad -eq 0 ] || exit 1
}

do_prepare() {
    [ -f "$STATE/prepare.done" ] && { echo "prepare 已完成（skip）"; return 0; }
    preflight
    local attempt=0
    while true; do
        # regen_bf16 自带逐 shard .done 幂等;被 killer 杀后重跑即续
        python3 -m vptq.tools.deepseek_v4.regen_bf16 \
            --src "$SRC" --output "$CKPT" \
            >> $STATE/regen.log 2>&1 && break
        attempt=$((attempt+1)); [ $attempt -gt 30 ] && { echo "regen 重试耗尽"; return 1; }
        echo "regen attempt $attempt died, cooling 300s"; sleep 300
    done
    # 完成性:索引存在 + 48 个 shard 标记齐全
    local n
    n=$(ls "$CKPT"/.regen_done/*.done 2>/dev/null | wc -l)
    [ -f "$CKPT/model.safetensors.index.json" ] && [ "$n" -ge 48 ] \
        || { echo "regen 产物不完整($n/48)"; return 1; }

    # 第二步:rotate_ckpt 产吸收版(逐 shard 幂等;attention/router/embed/head/hc 折叠)
    if [ ! -f "$ABSORBED/rotation.safetensors" ]; then
        attempt=0
        while true; do
            python3 -m vptq.tools.deepseek_v4.rotate_ckpt \
                --ckpt "$CKPT" --output-dir "$ABSORBED" \
                --seed 0 --dim 4096 --hc-mult 4 --layers 0:43 \
                >> $STATE/rotate.log 2>&1 && break
            attempt=$((attempt+1)); [ $attempt -gt 30 ] && { echo "rotate 重试耗尽"; return 1; }
            echo "rotate attempt $attempt died, cooling 300s"; sleep 300
        done
    fi
    [ -f "$ABSORBED/rotation.safetensors" ] && [ -f "$ABSORBED/model.safetensors.index.json" ] \
        || { echo "rotate 产物不完整"; return 1; }
    touch "$STATE/prepare.done"
    echo "源 BF16 + 吸收版就绪:$CKPT / $ABSORBED"
}

# ------------------------------ 量化参数 -------------------------------------
V_LEN=2               # 主量化向量长
K=16                  # 主码本大小（4bit 索引）
KMEANS_ITERS=5
ROW_TILE=32           # ← 32×32 块（行）
COL_TILE=32           # ← 32×32 块（列）
# 以下固定：无残差 VQ、码本 fp8、out-dim 归一化、无旋转(权重已带)、无 perm
#   --num-res-centroids -1 --centroid-fp8 --row-fp8

# ------------------------------ 采集参数（基线机制） --------------------------
NSAMPLES=128
SEQLEN=4096
BATCH=4

N_LAYERS=43
N_EXPERTS=256
EXPERTS_PER_SHARD=32  # 256 / 8 卡
N_MATRICES=$((N_LAYERS * N_EXPERTS * 3))

log() { echo "[final $(date '+%m-%d %H:%M:%S')] $*" >> $STATE/main.log; }

npus_idle() {
    local out busy
    out=$(npu-smi info 2>/dev/null) || return 0
    if echo "$out" | grep -qE "python|vllm|torchrun"; then return 1; fi
    busy=$(echo "$out" | grep -oE "[0-9]+ */ *98304" | \
           awk '{gsub(/ /,"",$1); if ($1+0 > 10000) c++} END{print c+0}')
    [ "$busy" -eq 0 ]
}

# =============================================================================
# S1: Hessian 采集（基线机制：全组 hook、无 token-floor、无 topup；
#     抗 killer：attempt 循环 + act_ckpt + staging 上传 + NPU 空闲等待）
# =============================================================================
do_collect() {
    [ -f "$STATE/collect.done" ] && { echo "collect 已完成（skip）"; return 0; }
    if grep -aq "CALIB COLLECTION DONE" "$COLLECT_LOG" 2>/dev/null; then
        touch "$STATE/collect.done"; echo "Hessian 已存在（calibR9 DONE 标记），跳过"; return 0
    fi
    mkdir -p "$HESSIAN_DIR"
    for attempt in $(seq 1 30); do
        echo "=== final collect attempt $attempt $(date) ===" >> "$COLLECT_LOG"
        python3 -m vptq.tools.deepseek_v4.collect_hessian \
            --ckpt "$ABSORBED" \
            --data-dir "$DATA_DIR" \
            --data-file "$DATA_FILE" \
            --output-dir "$HESSIAN_DIR" \
            --nsamples $NSAMPLES --seqlen $SEQLEN --batch-size $BATCH \
            --act-ckpt "$ACT_CKPT" \
            --save-staging "$STAGING" --prefetch-next \
            --residency map --devices npu:0,npu:1,npu:2,npu:3,npu:4,npu:5,npu:6,npu:7 \
            >> "$COLLECT_LOG" 2>&1 && {
                echo "=== CALIB COLLECTION DONE $(date) ===" >> "$COLLECT_LOG"
                touch "$STATE/collect.done"; return 0; }
        echo "=== attempt $attempt died ($?), cooling 300s $(date) ===" >> "$COLLECT_LOG"
        sleep 300
        while ! npus_idle; do
            echo "=== NPU busy, deferring 60s $(date) ===" >> "$COLLECT_LOG"; sleep 60
        done
    done
    echo "collect: 重试耗尽"; return 1
}

# =============================================================================
# S2: 量化（8 卡分片，每卡 32 专家 × 43 层；逐矩阵 .parts 落盘，重启零损失）
# =============================================================================
quant_watchdog() {
    local dev=$1 qlog=$2; shift 2
    for attempt in $(seq 1 500); do
        if grep -aq "report written" "$qlog" 2>/dev/null; then
            echo "[watchdog] shard complete $(date)" >> "$qlog"; return 0
        fi
        echo "[watchdog] attempt $attempt $(date)" >> "$qlog"
        ASCEND_RT_VISIBLE_DEVICES=$dev python3 -m vptq.tools.quantize.run "$@" \
            >> "$qlog" 2>&1
        sleep 10
    done
    echo "[watchdog] ERROR: exhausted attempts" >> "$qlog"; return 1
}

do_quantize() {
    [ -f "$STATE/quantize.done" ] && { echo "quantize 已完成（skip）"; return 0; }
    local logdir=$OUTPUT_DIR/logs
    mkdir -p "$OUTPUT_DIR" "$logdir"
    for i in 0 1 2 3 4 5 6 7; do
        e0=$((i * EXPERTS_PER_SHARD)); e1=$((e0 + EXPERTS_PER_SHARD))
        setsid nohup bash -c "$(declare -f quant_watchdog); quant_watchdog $i $logdir/shard$i.log \
            --ckpt $ABSORBED \
            --hessian-dir $HESSIAN_DIR \
            --output-dir $OUTPUT_DIR \
            --vector-len $V_LEN --num-centroids $K \
            --num-res-centroids -1 \
            --row-tile $ROW_TILE --col-tile $COL_TILE \
            --centroid-fp8 --row-fp8 \
            --kmeans-iters $KMEANS_ITERS \
            --device npu --layer-range 0:$N_LAYERS \
            --expert-range $e0:$e1 --scope experts" \
            > /dev/null 2>&1 &
        echo "shard $i: npu:$i experts $e0:$e1 -> $logdir/shard$i.log (pid $!)"
    done
    echo "8 shards launched（$N_MATRICES matrices，ETA ~2h）。等待完成…"
    while true; do
        local done_shards=0
        for i in 0 1 2 3 4 5 6 7; do
            grep -aq "shard complete" "$logdir/shard$i.log" 2>/dev/null && done_shards=$((done_shards+1))
        done
        echo "shards done: $done_shards/8 $(date '+%H:%M')"
        [ $done_shards -eq 8 ] && { touch "$STATE/quantize.done"; return 0; }
        sleep 300
    done
}

# =============================================================================
# (rebuild/assemble 两阶段已移除:量化产物不重建 BF16,直接走下一节导出
#  vllm-ascend vq2a8 —— export_vq2a8 直接消费 .parts 的 QuantizedWeight,
#  fallback 专家与 rest 张量取自 prepare 的稠密 BF16 源)
# =============================================================================

# =============================================================================
# S3: 部署导出(VPTQ 产物 → vllm-ascend vq2a8 可服务格式)
#   gate_scores(若缺)→ fallback_list → export_vq2a8(源 v3)→
#   repack_vq2a8_non_routed --quantize-fp8(非路由 W8A8,最终交付格式)
# =============================================================================
VLLM_DIR=/mnt/share/w00608002/work/eplb/vllm-ascend
V3_DIR=$OUT_ROOT/quant/dsv4-final-ct32x32-vq2a8-block32-v3
DEPLOY_DIR=$OUT_ROOT/DeepSeek-V4-Flash-vptq-final-block32-vq2a8
GATE_SCORES=$HESSIAN_DIR/gate_scores.json

do_deploy() {
    [ -f "$STATE/deploy.done" ] && { echo "deploy 已完成(skip)"; return 0; }
    local attempt=0
    # 1) 路由分数(采集时若未产出)
    if [ ! -f "$GATE_SCORES" ]; then
        python3 -m vptq.tools.deepseek_v4.gate_scores \
            --ckpt "$ABSORBED" --data-dir "$DATA_DIR" --data-file "$DATA_FILE" \
            --output-dir "$HESSIAN_DIR" \
            >> $STATE/gate_scores.log 2>&1 \
            || { echo "gate_scores 失败(见 $STATE/gate_scores.log)"; return 1; }
    fi
    # 2) 回退名单(热点专家高 gate 分数优先回退 MXFP4,预算 12.5%)
    python3 -m vptq.tools.quantize.fallback_list \
        --gate-scores "$GATE_SCORES" \
        --output "$OUTPUT_DIR/fallback_list.json" || return 1
    # 3) 导出源 v3 —— ckpt 必须用吸收版(rest 含折叠后的 attention/router;
    #    fallback 专家的 W2 也取吸收域;专家 parts 本就是吸收基量化产物)
    [ -d "$V3_DIR" ] && { echo "$V3_DIR 已存在,跳过导出(删除可重导)"; } || {
        python3 -m vptq.tools.quantize.export_vq2a8 \
            --ckpt "$ABSORBED" --quant-dir "$OUTPUT_DIR" \
            --fallback-list "$OUTPUT_DIR/fallback_list.json" \
            --output "$V3_DIR" \
            >> $STATE/export_v3.log 2>&1 \
            || { echo "export v3 失败(见 $STATE/export_v3.log)"; return 1; }; }
    # 4) 非路由 W8A8 重排(dspark 最终格式)
    [ -d "$DEPLOY_DIR" ] && { echo "$DEPLOY_DIR 已存在,跳过 repack"; } || {
        python3 "$VLLM_DIR/tools/repack_vq2a8_non_routed.py" \
            --source "$V3_DIR" --output "$DEPLOY_DIR" --quantize-fp8 \
            >> $STATE/repack.log 2>&1 \
            || { echo "repack 失败(见 $STATE/repack.log)"; return 1; }; }
    touch "$STATE/deploy.done"
    echo "部署目录:$DEPLOY_DIR"
    echo "建议复核:python3 $VLLM_DIR/tools/inspect_vq2a8_checkpoint.py --help"
    echo "启动服务:bash serve_dsv4_vq2a8.sh"
}

# ------------------------------ status / stop --------------------------------
do_status() {
    echo "== 最终管线状态（$STATE）=="
    for s in prepare collect quantize deploy; do
        [ -f "$STATE/$s.done" ] && echo "  $s: DONE" || echo "  $s: pending"
    done
    [ -d "$CKPT/.regen_done" ] && \
        echo "  regen shards: $(ls "$CKPT"/.regen_done/*.done 2>/dev/null | wc -l)/48"
    local total=0
    for i in 0 1 2 3 4 5 6 7; do
        parts=$(ls $OUTPUT_DIR/quant_layer_*_e$((i*32))_$((i*32+32)).parts/*.pt 2>/dev/null | wc -l)
        echo "  shard $i: $parts matrices"
        total=$((total + parts))
    done
    echo "量化矩阵: $total / $N_MATRICES"
}

do_stop() {
    pkill -f "vptq.tools.quantize.ru[n]"
    pkill -f "rebuild_bf1[6]"
    pkill -f "collect_hessia[n]"
    echo "stopped（进度在 .parts / .done 落盘，'all' 或各子命令可直接续跑）"
}

# ------------------------------ 分发 ------------------------------------------
case "${1:-}" in
    prepare)  do_prepare ;;
    collect)  do_collect ;;
    quantize) do_quantize ;;
    deploy)   do_deploy ;;
    all)
        do_prepare  || exit 1
        do_collect  || exit 1
        do_quantize || exit 1
        do_deploy   || exit 1
        echo "一键完成：vllm-ascend 部署目录 $DEPLOY_DIR（serve_dsv4_vq2a8.sh 启动）" ;;
    status)   do_status ;;
    stop)     do_stop ;;
    *) echo "usage: $0 {prepare|collect|quantize|deploy|all|status|stop}"; exit 1 ;;
esac
