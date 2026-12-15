#!/usr/bin/env bash
# 이 묶음으로 띄운 vLLM 을 끄고 GPU 를 돌려준다.
set -uo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
[[ -f "$STATE" ]] || { info "이 노드·포트($PORT)에서 띄운 기록이 없음."; exit 0; }
source "$STATE"
if kill -0 "$PID" 2>/dev/null; then
  kill -TERM -- "-$PID" 2>/dev/null || kill -TERM "$PID"
  for _ in $(seq 1 30); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
  kill -0 "$PID" 2>/dev/null && { kill -KILL -- "-$PID" 2>/dev/null || kill -KILL "$PID"; }
fi
# --fg 로 띄웠거나 그룹 종료가 안 먹은 경우: 이 포트·이름으로 뜬 vllm 을 찾아 끈다
for p in $(pgrep -f -- "--served-model-name $SERVED --host 127.0.0.1 --port $PORT" 2>/dev/null); do
  kill -TERM "$p" 2>/dev/null
done
sleep 2
for p in $(pgrep -f -- "--served-model-name $SERVED --host 127.0.0.1 --port $PORT" 2>/dev/null); do kill -KILL "$p" 2>/dev/null; done
rm -f "$STATE"
green "꺼짐: $SERVED (GPU $GPUS)"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/  GPU /'
