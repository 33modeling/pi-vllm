#!/usr/bin/env bash
# 실험: 데이터셋 하나(data/ 의 decision 세트)로 gemma-3-4b-it LoRA 학습이 되는가. vLLM 서빙과 따로 돈다.
#   ./run_train.sh                   백그라운드로 시작. settings.env 의 TRAIN_GPUS(기본 2,3 = 3·4번째 GPU)마다 하나씩,
#                                    seed 만 다르게(0, 1, …). 기본 1만 에포크 — 멈출 때까지 계속.
#                                    같은 설정으로 돌다 만 실험이 있으면(노드가 꺼진 경우 등) 그 에포크 다음부터 이어서 돈다
#   ./run_train.sh --new             이어 돌지 않고 처음부터 새로
#   ./run_train.sh --epochs 10       에포크 수(기본 10000)
#   ./run_train.sh --batch-tokens 8192   한 번에 GPU 에 올리는 토큰 수(기본 8192, 메모리 부족이면 알아서 줄임)
#   ./run_train.sh --gpu 3           GPU 번호 직접(nvidia-smi 번호, 0부터. 여러 장은 2,3)
#   ./run_train.sh --model <이름|경로>  다른 모델(기본 gemma-3-4b-it)
#   ./run_train.sh --lr 2e-4 --rank 32 --seed 1
#   ./run_train.sh --fg              이 화면에서 실행(로그 그대로, GPU 한 장만)
#   ./run_train.sh --dry-run         모델 없이 데이터·규칙 점수만
#   ./run_train.sh --status          진행 상황(GPU 별 에포크·val 정답률)
#   ./run_train.sh --stop            전부 끄기
set -uo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
tstates() { ls "$STATE_DIR"/"$HOSTN"-train*.env 2>/dev/null; }   # GPU 마다 하나(옛 판의 -train.env 도 읽음)
MODEL_NAME="${TRAIN_MODEL:-gemma-3-4b-it}"; GPU="${TRAIN_GPUS:-}"; FG=0; DRY=0; PYARGS=(); SEED=""; NEW=0
gpu_line() {  # 지금 GPU 사용률. 이 풀은 여러 장 노드의 3시간 평균이 10% 아래면 노드를 회수한다
  local u; u="$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null)" || return 0
  [[ -n "$u" ]] || return 0
  awk -F', *' '{printf "%sGPU%s %s%%(%dGB)", (NR>1?"  ":""), $1, $2, $3/1024; s+=$2; n++} END {printf "  → 지금 평균 %.0f%%\n", s/n}' <<< "$u" | sed 's/^/  /'
  awk -F', *' '{s+=$2; n++} END {exit !(n>1 && s/n<10)}' <<< "$u" && red "  지금 평균이 10% 아래 — 이대로 3시간이면 노드가 회수됨(학습이 돌고 있는지 확인)"
  return 0
}
resumable() {  # 돌다 만 실험(ckpt 있고 끝 표시 없음)
  local d; for d in "$STORE"/train/*/; do
    [[ -f "$d/ckpt_last.pt" ]] || continue
    grep -q '"running": false' "$d/summary.json" 2>/dev/null && continue
    echo "${d%/}"
  done
}
while (( $# )); do
  case "$1" in
    --seed) SEED="$2"; shift 2 ;;
    --epochs|--lr|--rank|--accum|--max-len|--batch-tokens|--eval-batch-tokens|--eval-every|--ckpt-min) PYARGS+=("$1" "$2"); shift 2 ;;
    --new) NEW=1; shift ;;
    --gpu) GPU="$2"; shift 2 ;;
    --model) MODEL_NAME="$2"; shift 2 ;;
    --fg) FG=1; shift ;;
    --dry-run) DRY=1; shift ;;
    --status)
      gpu_line
      if [[ -z "$(tstates)" ]]; then
        info "이 노드에서 돌고 있는 실험 없음"
        for d in $(resumable); do info "돌다 만 실험: $d"; python3 "$BUNDLE/train.py" --show "$d/log.jsonl" | head -3; done
        [[ -n "$(resumable)" ]] && green "./run_train.sh 하면 같은 설정인 것은 그 에포크 다음부터 이어서 돈다"
        exit 0
      fi
      for f in $(tstates); do
        ( source "$f"
          if kill -0 "$PID" 2>/dev/null; then green "진행 중 (GPU $GPU, 결과 $OUT)"; else red "꺼져 있음 (GPU $GPU, 결과 $OUT) — ./run_train.sh 하면 이어서 돈다"; tail -n 3 "$OUT/stdout.log" 2>/dev/null | cut -c1-300; fi
          python3 "$BUNDLE/train.py" --show "$OUT/log.jsonl" )
      done
      exit 0 ;;
    --stop)
      [[ -n "$(tstates)" ]] || { info "돌고 있는 실험 없음"; exit 0; }
      for f in $(tstates); do
        ( source "$f"; kill -TERM -- "-$PID" 2>/dev/null || kill -TERM "$PID" 2>/dev/null; green "껐음 GPU $GPU (결과는 남김: $OUT)" ); rm -f "$f"
      done
      exit 0 ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) red "모르는 옵션: $1 (./run_train.sh --help)"; exit 1 ;;
  esac
done

for f in $(tstates); do
  if ( source "$f"; kill -0 "$PID" 2>/dev/null ); then red "이미 실험이 돌고 있음. ./run_train.sh --status / --stop"; exit 1; fi
  rm -f "$f"   # 끝난 실험의 기록
done

OUT="$STORE/train/$(date +%m%d-%H%M%S)"
if (( DRY )); then python3 "$BUNDLE/train.py" --data "$BUNDLE/data" --out "$OUT" --dry-run; exit $?; fi

# 모델 찾기 (run_vllm.sh 와 같은 방법: MODEL_DIRS → 없으면 DEEP_DIRS 깊게, HF 캐시 구조도 이름으로 찾음)
MODEL_PATH="$(resolve_model "$MODEL_NAME")"
if [[ -z "$MODEL_PATH" ]]; then
  red "모델을 못 찾음: $MODEL_NAME"
  # 그 이름의 폴더가 있으면 왜 못 알아보는지 보여 준다
  if [[ "$MODEL_NAME" == /* ]]; then explain_model_dir "$MODEL_NAME"
  else
    w="${MODEL_NAME,,}"; hit=0
    for root in $MODEL_DIRS; do for d in "$root"/*; do n="${d##*/}"; [[ "${n,,}" == "$w" ]] && { explain_model_dir "$d"; hit=1; }; done; done
    (( hit )) || info "  그 이름의 폴더가 없음 (찾은 곳: $MODEL_DIRS, 깊게: $DEEP_DIRS)"
  fi
  key="${MODEL_NAME##*/}"; key="${key,,}"; key="${key%%-*}"
  info "지금 바로 쓸 수 있는 '$key' 계열 모델:"
  while IFS= read -r m; do n="$(disp_name "$m")"; [[ "${n,,}" == *"$key"* ]] && printf '  %-34s %6sGB  ./run_train.sh --model %s\n' "$n" "$(weights_gb "$m")" "$m"; done < <(find_models)
  exit 1
fi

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

# GPU: --gpu / TRAIN_GPUS 로 정한 것(쉼표로 여러 장 = 장마다 실험 하나). 안 정했으면 빈 것(사용 2GB 미만) 중 첫째.
# 정한 GPU 라도 이미 다른 작업(예: vLLM)이 쓰고 있으면 건너뛴다.
USED="$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null)"
if [[ -z "$GPU" ]]; then
  GPU="$(awk -F', *' '$2 < 2048 {print $1; exit}' <<< "$USED")"
  [[ -n "$GPU" ]] || { red "빈 GPU 가 없음"; nvidia-smi --query-gpu=index,memory.used --format=csv; exit 1; }
fi
IFS=', ' read -ra WANT <<< "$GPU"; GLIST=()
for g in "${WANT[@]}"; do
  [[ "$g" =~ ^[0-9]+$ ]] || { red "GPU 번호가 아님: $g"; exit 1; }
  m="$(awk -F', *' -v g="$g" '$1 == g {print $2}' <<< "$USED")"
  [[ -n "$m" ]] || { red "  GPU $g 는 이 노드에 없음 → 건너뜀"; continue; }
  (( m >= 2048 )) && { red "  GPU $g 는 이미 다른 작업이 쓰는 중(${m}MiB) → 건너뜀"; continue; }
  GLIST+=("$g")
done
(( ${#GLIST[@]} )) || { red "쓸 수 있는 GPU 가 없음 (정한 GPU: $GPU)"; nvidia-smi --query-gpu=index,memory.used --format=csv; exit 1; }
(( FG )) && GLIST=("${GLIST[0]}")
export PYTHONUNBUFFERED=1
STAMP="$(date +%m%d-%H%M%S)"
cat <<INFO
== 학습 실험 시작: 데이터셋 하나로 되는가
  모델    $MODEL_PATH
  데이터  $BUNDLE/data (decision D1·D2·D3, 시나리오 단위 train/val/test)
  GPU     ${GLIST[*]}  (장마다 실험 하나, seed 만 다름)   python $PY
INFO
i=0
for g in "${GLIST[@]}"; do
  seed=$(( ${SEED:-0} + i )); i=$((i+1))
  # 같은 설정(모델·seed·lr·rank·데이터)으로 돌다 만 실험이 있으면 그 폴더에서 이어서
  RES=""; (( NEW )) || RES="$("$PY" "$BUNDLE/train.py" --find-resume "$STORE/train" --model "$MODEL_PATH" --data "$BUNDLE/data" --seed "$seed" "${PYARGS[@]}" 2>/dev/null | tail -1)"
  if [[ -n "$RES" && -f "$RES/ckpt_last.pt" ]]; then OUT="$RES"; EXTRA=(--resume); green "  GPU $g seed $seed → 이어서: $OUT"
    # 공유 폴더라 다른 노드에서 아직 돌고 있을 수도 있다: 방금까지 기록이 쓰였으면 알린다
    [[ -n "$(find "$OUT/log.jsonl" -mmin -5 2>/dev/null)" ]] && red "    주의: 5분 안에 이 폴더에 기록이 쓰였음 — 다른 노드에서 같은 실험이 돌고 있으면 그쪽을 먼저 끌 것(./run_train.sh --new 는 새 폴더)"
  else OUT="$STORE/train/$STAMP-gpu$g-seed$seed"; EXTRA=(); info "  GPU $g seed $seed → 새로: $OUT"; fi
  mkdir -p "$OUT"
  TSTATE="$STATE_DIR/$HOSTN-train-gpu$g.env"
  cmd=("$PY" "$BUNDLE/train.py" --model "$MODEL_PATH" --data "$BUNDLE/data" --out "$OUT" --seed "$seed" "${PYARGS[@]}" "${EXTRA[@]}")
  if (( FG )); then
    { printf '%s=%q\n' PID $$ GPU "$g" OUT "$OUT"; } > "$TSTATE"
    CUDA_VISIBLE_DEVICES="$g" "${cmd[@]}" 2>&1 | tee -a "$OUT/stdout.log"; rm -f "$TSTATE"; exit 0
  fi
  CUDA_VISIBLE_DEVICES="$g" setsid nohup "${cmd[@]}" >> "$OUT/stdout.log" 2>&1 < /dev/null &
  { printf '%s=%q\n' PID $! GPU "$g" OUT "$OUT"; } > "$TSTATE"
done
green "백그라운드로 ${#GLIST[@]}개 시작 — 진행: ./run_train.sh --status   끄기: ./run_train.sh --stop"
