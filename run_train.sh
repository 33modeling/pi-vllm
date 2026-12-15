#!/usr/bin/env bash
# 실험: 데이터셋 하나(data/ 의 decision 세트)로 gemma-3-4b-it LoRA 학습이 되는가. vLLM 서빙과 따로 돈다.
#   ./run_train.sh                   백그라운드로 시작(빈 GPU 1장, 기본 20에포크)
#   ./run_train.sh --epochs 10       에포크 수
#   ./run_train.sh --gpu 3           GPU 번호 직접
#   ./run_train.sh --model <이름|경로>  다른 모델(기본 gemma-3-4b-it)
#   ./run_train.sh --lr 2e-4 --rank 32 --seed 1
#   ./run_train.sh --fg              이 화면에서 실행(로그 그대로)
#   ./run_train.sh --dry-run         모델 없이 데이터·규칙 점수만
#   ./run_train.sh --status          진행 상황(에포크별 val 정답률)
#   ./run_train.sh --stop            끄기
set -uo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
TSTATE="$STATE_DIR/$HOSTN-train.env"
MODEL_NAME="${TRAIN_MODEL:-gemma-3-4b-it}"; GPU=""; FG=0; DRY=0; PYARGS=()
while (( $# )); do
  case "$1" in
    --epochs|--lr|--rank|--seed|--accum|--max-len) PYARGS+=("$1" "$2"); shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --model) MODEL_NAME="$2"; shift 2 ;;
    --fg) FG=1; shift ;;
    --dry-run) DRY=1; shift ;;
    --status)
      [[ -f "$TSTATE" ]] || { info "돌고 있는 실험 없음"; exit 0; }
      source "$TSTATE"
      if kill -0 "$PID" 2>/dev/null; then green "진행 중 (GPU $GPU, 결과 $OUT)"; else info "끝났거나 꺼짐 (결과 $OUT)"; fi
      python3 "$BUNDLE/train.py" --show "$OUT/log.jsonl"
      exit 0 ;;
    --stop)
      [[ -f "$TSTATE" ]] || { info "돌고 있는 실험 없음"; exit 0; }
      source "$TSTATE"; kill -TERM -- "-$PID" 2>/dev/null || kill -TERM "$PID" 2>/dev/null
      rm -f "$TSTATE"; green "껐음 (결과는 남김: $OUT)"; exit 0 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) red "모르는 옵션: $1 (./run_train.sh --help)"; exit 1 ;;
  esac
done

if [[ -f "$TSTATE" ]] && ( source "$TSTATE"; kill -0 "$PID" 2>/dev/null ); then red "이미 실험이 돌고 있음. ./run_train.sh --status / --stop"; exit 1; fi

OUT="$STORE/train/$(date +%m%d-%H%M%S)"
if (( DRY )); then python3 "$BUNDLE/train.py" --data "$BUNDLE/data" --out "$OUT" --dry-run; exit $?; fi

# 모델 찾기 (run_vllm.sh 와 같은 방법: MODEL_DIRS → 없으면 DEEP_DIRS 깊게, HF 캐시 구조도 이름으로 찾음)
MODEL_PATH="$(resolve_model "$MODEL_NAME")"
[[ -n "$MODEL_PATH" ]] || { red "모델을 못 찾음: $MODEL_NAME (찾은 곳: $MODEL_DIRS, 깊게: $DEEP_DIRS). 경로로 주세요: ./run_train.sh --model /경로/gemma-3-4b-it"; exit 1; }

# torch·transformers 가 있는 python: TRAIN_PY → vllm venv → PATH
PY="${TRAIN_PY:-}"
if [[ -z "$PY" ]]; then
  for c in ${VLLM_BIN:+"$(vllm_py "$VLLM_BIN")"} $(command -v python3) $(find_env_bins python | sed 's#$#/python#'); do
    [[ -x "$c" ]] && "$c" -c 'import torch, transformers' 2>/dev/null && { PY="$c"; break; }
  done
  [[ -n "$PY" ]] || for c in $(DEEP_ENV=1 find_env_bins python | sed 's#$#/python#'); do
    [[ -x "$c" ]] && "$c" -c 'import torch, transformers' 2>/dev/null && { PY="$c"; break; }
  done
fi
[[ -n "$PY" ]] || { red "torch·transformers 가 든 python 을 못 찾음(group-volume·user-volume·HOME·/opt 전부 확인)"; exit 1; }

# GPU 1장: 빈 것(사용 2GB 미만) 중 첫째 — vLLM 이 쓰는 GPU 는 이미 차 있어서 안 겹침
if [[ -z "$GPU" ]]; then
  GPU="$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null | awk -F', *' '$2 < 2048 {print $1; exit}')"
  [[ -n "$GPU" ]] || { red "빈 GPU 가 없음"; nvidia-smi --query-gpu=index,memory.used --format=csv; exit 1; }
fi
export CUDA_VISIBLE_DEVICES="$GPU" PYTHONUNBUFFERED=1
mkdir -p "$OUT"
cat <<INFO
== 학습 실험 시작: 데이터셋 하나로 되는가
  모델    $MODEL_PATH
  데이터  $BUNDLE/data (decision D1·D2·D3, 시나리오 단위 train/val/test)
  GPU     $GPU   python $PY
  결과    $OUT  (log.jsonl, pred_*.jsonl, lora_best.pt, summary.json)
INFO
cmd=("$PY" "$BUNDLE/train.py" --model "$MODEL_PATH" --data "$BUNDLE/data" --out "$OUT" "${PYARGS[@]}")
if (( FG )); then
  { printf '%s=%q\n' PID $$ GPU "$GPU" OUT "$OUT"; } > "$TSTATE"
  "${cmd[@]}" 2>&1 | tee "$OUT/stdout.log"; rm -f "$TSTATE"; exit 0
fi
setsid nohup "${cmd[@]}" > "$OUT/stdout.log" 2>&1 < /dev/null &
{ printf '%s=%q\n' PID $! GPU "$GPU" OUT "$OUT"; } > "$TSTATE"
green "백그라운드 pid $! — 진행: ./run_train.sh --status   끄기: ./run_train.sh --stop"
