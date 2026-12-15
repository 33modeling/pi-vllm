#!/usr/bin/env bash
# 지금 서빙 상태와 GPU 사용량
set -uo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
if [[ -f "$STATE" ]]; then
  source "$STATE"
  if server_up "$PORT"; then green "서빙 중: $SERVED  http://127.0.0.1:$PORT/v1  GPU $GPUS  글 길이 $CTX"
  elif kill -0 "$PID" 2>/dev/null; then info "띄우는 중: $SERVED (로그 $LOG)"
  else red "기록은 있는데 꺼져 있음: $SERVED → 로그 $LOG"; fi
else info "서빙 중인 것 없음 (포트 $PORT)"; fi
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv 2>/dev/null
