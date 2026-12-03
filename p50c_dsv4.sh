#!/bin/bash
# =============================================================================
# p50c OverThinking 抑制权重编辑 —— DeepSeek-V4-Flash 看门狗壳(2026-12-01)
#
# 包装 vptq/tools/deepseek_v4/p50c_edit.py 的三个阶段,抗 killer(约 20-25
# 分钟杀一次进程):attempt 循环 + 逐序列/逐层幂等落盘 + NPU 空闲等待。
#
#   bash p50c_dsv4.sh collect   # 8 条探针 teacher-forced 测量(重,走 NPU)
#   bash p50c_dsv4.sh score     # 打分选目标(纯 CPU,秒级)
#   bash p50c_dsv4.sh edit      # 写回编辑张量(纯 CPU;--patch 见下)
#   bash p50c_dsv4.sh all       # 顺序全跑(幂等续跑)
#   bash p50c_dsv4.sh status|stop
#
# 探针文件:4 对 {prefix, valid, repeat}(格式见仓库外
#   /mnt/share/w00608002/work/VPTQ/probes.example.json)。
# 编辑产物:$WORK/p50c_edits.safetensors + edit_meta.json;
#   要原地改 ckpt,在 edit 阶段加 PATCH=1(分片先备份 .p50c_bak)。
# =============================================================================
set -u
cd "$(dirname "$0")"

CKPT=/mnt/share/weight/DeepSeek-V4-Flash-BF16
PROBES=./probes.json
WORK=/mnt/share/w00608002/weights/p50c_work
STATE=/tmp/p50c_dsv4_state
PATCH=${PATCH:-0}
# 文档常数(Qwen3.5-0.8B 上的取值,换模型应重新核对)
TU=36; TS=24; TOP=2; COLS=64; ALPHA=6
# 运行方式:8 卡 map 驻留(与采集一致)
RESIDENCY=map
DEVICES=npu:0,npu:1,npu:2,npu:3,npu:4,npu:5,npu:6,npu:7

mkdir -p "$STATE" 2>/dev/null || true
log() { echo "[p50c $(date '+%m-%d %H:%M:%S')] $*" >> $STATE/main.log; }

npus_idle() {
    local out busy
    out=$(npu-smi info 2>/dev/null) || return 0
    if echo "$out" | grep -qE "python|vllm|torchrun"; then return 1; fi
    busy=$(echo "$out" | grep -oE "[0-9]+ */ *98304" | \
           awk '{gsub(/ /,"",$1); if ($1+0 > 10000) c++} END{print c+0}')
    [ "$busy" -eq 0 ]
}

wait_idle() {
    while ! npus_idle; do
        log "NPU busy, deferring 60s"; sleep 60
    done
}

# ---- collect:逐序列幂等(probe_XX.pt 已存在即跳过),attempt 循环 ----
do_collect() {
    [ -f "$STATE/collect.done" ] && { echo "collect 已完成(skip)"; return 0; }
    local n=$(ls "$WORK"/probe_*.pt 2>/dev/null | grep -v partial | wc -l)
    [ "$n" -ge 8 ] && { touch "$STATE/collect.done";
        echo "8 条探针均已落盘,标记完成"; return 0; }
    local attempt=0
    while true; do
        wait_idle
        attempt=$((attempt+1))
        [ $attempt -gt 60 ] && { log "collect: 重试耗尽"; return 1; }
        log "collect attempt $attempt(已完成 $(ls "$WORK"/probe_*.pt 2>/dev/null | grep -v partial | wc -l)/8)"
        python3 -m vptq.tools.deepseek_v4.p50c_edit collect \
            --ckpt "$CKPT" --probes "$PROBES" --work-dir "$WORK" \
            --tu $TU --ts $TS \
            --residency $RESIDENCY --devices $DEVICES \
            >> $STATE/collect.log 2>&1
        local n=$(ls "$WORK"/probe_*.pt 2>/dev/null | grep -v partial | wc -l)
        if [ "$n" -ge 8 ]; then
            touch "$STATE/collect.done"; log "collect 完成(8/8)"; return 0
        fi
        log "collect attempt $attempt died at $n/8, cooling 300s"
        sleep 300
    done
}

# ---- score / edit:纯 CPU,attempt 循环兜底 ----
do_score() {
    [ -f "$STATE/score.done" ] && { echo "score 已完成(skip)"; return 0; }
    local attempt=0
    while true; do
        attempt=$((attempt+1)); [ $attempt -gt 10 ] && return 1
        python3 -m vptq.tools.deepseek_v4.p50c_edit score \
            --ckpt "$CKPT" --probes "$PROBES" --work-dir "$WORK" \
            --tu $TU --ts $TS --top-targets $TOP \
            >> $STATE/score.log 2>&1 && { touch "$STATE/score.done";
                tail -15 $STATE/score.log; return 0; }
        log "score attempt $attempt failed"; sleep 60
    done
}

do_edit() {
    [ -f "$STATE/edit.done" ] && { echo "edit 已完成(skip)"; return 0; }
    local patch_flag=""
    [ "$PATCH" = "1" ] && patch_flag="--patch"
    local attempt=0
    while true; do
        attempt=$((attempt+1)); [ $attempt -gt 10 ] && return 1
        python3 -m vptq.tools.deepseek_v4.p50c_edit edit \
            --ckpt "$CKPT" --probes "$PROBES" --work-dir "$WORK" \
            --cols $COLS --alpha $ALPHA $patch_flag \
            >> $STATE/edit.log 2>&1 && { touch "$STATE/edit.done";
                tail -15 $STATE/edit.log; return 0; }
        log "edit attempt $attempt failed"; sleep 60
    done
}

do_status() {
    echo "== p50c 状态($STATE)=="
    for s in collect score edit; do
        [ -f "$STATE/$s.done" ] && echo "  $s: DONE" || echo "  $s: pending"
    done
    echo "  探针: $(ls "$WORK"/probe_*.pt 2>/dev/null | grep -v partial | wc -l)/8"
    [ -f "$WORK/score.json" ] && python3 -c "
import json; d=json.load(open('$WORK/score.json'))
print('  打分目标:', d['scored'], ' 选中:', d['selection'])" 2>/dev/null
}

do_stop() {
    pkill -f "p50c_edi[t]"
    echo "stopped(进度落盘,重跑即续)"
}

case "${1:-}" in
    collect)  do_collect ;;
    score)    do_score ;;
    edit)     do_edit ;;
    all)      do_collect && do_score && do_edit
              echo "完成。编辑张量:$WORK/p50c_edits.safetensors" ;;
    status)   do_status ;;
    stop)     do_stop ;;
    *) echo "usage: $0 {collect|score|edit|all|status|stop}  [PATCH=1 edit 时原地改 ckpt]"; exit 1 ;;
esac
