#!/usr/bin/env bash
# 모델을 GPU 에 올려 OpenAI 호환 API(http://127.0.0.1:PORT/v1)로 서빙한다.
#   ./run_vllm.sh                  모델 목록을 보여 주고 고르기 (settings.env 의 MODEL 이 있으면 그것)
#   ./run_vllm.sh <모델 이름|경로>  그 모델로 띄우기
#   ./run_vllm.sh --list           찾은 모델과 필요한 H100 수만 보기
#   ./run_vllm.sh <모델> --fg      백그라운드 대신 이 화면에서 실행(Ctrl-C 로 끔)
set -uo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

FG=0; LIST=0; ARG_MODEL=""
for a in "$@"; do
  case "$a" in
    --fg) FG=1 ;; --list) LIST=1 ;;
    -h|--help) sed -n '2,7p' "$0"; exit 0 ;;
    *) ARG_MODEL="$a" ;;
  esac
done
MODEL="${ARG_MODEL:-${MODEL:-}}"

need_tp() {  # H100 80GB 한 장에 가중치 약 60GB 까지(나머지는 KV 캐시), 1·2·4·8 중 가장 작은 수
  awk -v g="$1" 'BEGIN { for (n=1; n<=8; n*=2) if (g/n <= 60) { print n; exit } print 8 }'; }
print_list() {
  local i=0 m g
  info "찾은 모델 (찾은 곳: $MODEL_DIRS)"
  printf '  %-3s %-45s %9s %s\n' "#" "이름" "가중치" "H100"
  while IFS= read -r m; do
    i=$((i+1)); g="$(weights_gb "$m")"
    n="$(disp_name "$m")"
    printf '  %-3s %-45s %7sGB %s장\n' "$i" "$n" "$g" "$(need_tp "$g")"
  done < <(find_models)
  (( i == 0 )) && red "  모델이 없음. settings.env 의 MODEL_DIRS 를 모델이 있는 곳으로 고치세요(이름을 주면 $DEEP_DIRS 도 깊게 찾음)."
}

if (( LIST )); then print_list; exit 0; fi

if [[ -z "$MODEL" ]]; then
  print_list
  mapfile -t ALL < <(find_models)
  (( ${#ALL[@]} )) || exit 1
  if [[ -t 0 ]]; then
    read -rp "띄울 모델 번호: " n
    [[ "$n" =~ ^[0-9]+$ ]] && (( n >= 1 && n <= ${#ALL[@]} )) || { red "번호가 아님"; exit 1; }
    MODEL="${ALL[$((n-1))]}"
  else
    red "모델을 정하세요: ./run_vllm.sh <이름>  (또는 settings.env 의 MODEL=)"; exit 1
  fi
fi
MODEL_PATH="$(resolve_model "$MODEL")"
[[ -n "$MODEL_PATH" ]] || { red "모델을 못 찾음: $MODEL"; print_list; exit 1; }
NAME="$(disp_name "$MODEL_PATH")"
LNAME="${NAME,,}"
GB="$(weights_gb "$MODEL_PATH")"

# ---- 이미 떠 있으면 그대로 ----
if [[ -f "$STATE" ]] && server_up "$PORT"; then
  source "$STATE"
  green "이미 서빙 중: $SERVED (포트 $PORT). 바로 ./pi 로 쓰면 됩니다. 바꾸려면 ./stop_vllm.sh 먼저."
  exit 0
fi
if server_up "$PORT" || ss -tln 2>/dev/null | awk '{print $4}' | grep -q ":$PORT\$"; then
  red "포트 $PORT 를 다른 프로그램이 쓰는 중. settings.env 의 PORT 를 바꾸세요."; exit 1; fi

# ---- vllm 찾기 ----
# 후보: PATH · vllm-setting 엔진 환경(~/.local/share/llm-envs, envs/install-engine.sh) · group-volume 의 venv. 여럿이면 버전이 가장 높은 것
if [[ -n "${VLLM_BIN:-}" ]] && ! "$(vllm_py "$VLLM_BIN")" "$BUNDLE/model_ok.py" "$MODEL_PATH" >/dev/null 2>&1; then
  info "  (지정된 VLLM_BIN=$VLLM_BIN 은 이 모델을 모름 → 자동으로 고름)"; VLLM_BIN=""
fi
if [[ -z "${VLLM_BIN:-}" ]]; then
  cands=()
  while read -r b; do [[ -n "$b" ]] && cands+=("$b/vllm"); done < <(find_env_bins vllm)
  # 버전 높은 순으로, 이 모델 구조를 아는 첫 vllm 을 쓴다(가중치는 안 읽고 config 만 확인)
  vers=()
  for c in $(printf '%s\n' "${cands[@]}" | awk '!s[$0]++' | head -20); do
    v="$("$(vllm_py "$c")" -c 'import importlib.metadata as m; print(m.version("vllm"))' 2>/dev/null)"
    [[ -n "$v" ]] && { info "  vllm 후보: $c ($v)"; vers+=("$v $c"); }
  done
  MT="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]+"/config.json")).get("model_type","?"))' "$MODEL_PATH" 2>/dev/null)"
  best=""
  while read -r v c; do
    [[ -z "$c" ]] && continue
    if "$(vllm_py "$c")" "$BUNDLE/model_ok.py" "$MODEL_PATH" >/dev/null 2>&1; then best="$c"; break; fi
    info "  ✗ vllm $v 는 모델 구조 '$MT' 를 모름"
  done < <(printf '%s\n' "${vers[@]}" | sort -k1,1Vr)
  if [[ -z "$best" ]]; then
    # 이 모델을 아는 vllm 이 없음 → 새 vllm 을 따로 셋업(기존 vllm 은 그대로)하고 그걸로 다시 띄움
    if [[ "${AUTO_VLLM2:-1}" == 1 ]]; then
      info "== '$MT' 를 아는 vllm 이 아직 없음 (기존 vllm 은 그대로 둠)"
      if [[ -t 0 ]]; then
        read -rp "새 vllm 셋업(./setup_vllm2.sh) 을 먼저 했나요? 안 했으면 지금 셋업할까요? [Y/n] " yn
        [[ "${yn,,}" == n* ]] && { info "→ 셋업 후 다시: ./setup_vllm2.sh && ./run_vllm.sh $NAME"; exit 1; }
      fi
      info "→ 새 vllm 셋업 시작 (10~30분), 끝나면 그걸로 바로 띄움"
      bash "$BUNDLE/setup_vllm2.sh" && exec env -u VLLM_BIN AUTO_VLLM2=0 bash "$0" "$@"
      red "새 vllm 셋업 실패 (위 메시지)"; exit 1
    fi
    red "새 vllm 을 셋업했는데도 '$MT' 를 아는 vllm 이 없음 (설치된 것: $(printf '%s, ' "${vers[@]%% *}"))"; exit 1
  fi
  VLLM_BIN="${best:-${cands[0]:-}}"
fi
[[ -n "${VLLM_BIN:-}" && -x "$VLLM_BIN" ]] || { red "vllm 을 못 찾음: group-volume·user-volume·HOME·/opt 를 다 뒤졌는데 bin/vllm 이 없음. vllm 이 든 컨테이너/노드에서 실행하세요."; exit 1; }
PY="$(vllm_py "$VLLM_BIN")"

# ---- GPU 고르기 ----
command -v nvidia-smi >/dev/null || { red "nvidia-smi 가 없음: GPU 노드에서 실행하세요."; exit 1; }
TP="${TP:-$(need_tp "$GB")}"
GPUS_AUTO=0
if [[ -z "${GPUS:-}" ]]; then
  GPUS_AUTO=1
  mapfile -t FREE < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', *' '$2 < 2048 {print $1}')
  if (( ${#FREE[@]} < TP )); then
    red "비어 있는 GPU 가 모자람: 필요 $TP장, 비어 있음 ${#FREE[@]}장"
    nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
    exit 1
  fi
  GPUS="$(IFS=,; echo "${FREE[*]:0:$TP}")"
fi
IFS=',' read -ra _g <<< "$GPUS"; NGPU="$(nvidia-smi --list-gpus 2>/dev/null | wc -l)"
for i in "${_g[@]}"; do
  [[ "$i" =~ ^[0-9]+$ ]] && (( i < NGPU )) || { red "GPUS 에 없는 번호: $i (이 노드 GPU 0..$((NGPU-1)))"; exit 1; }
done
(( TP <= ${#_g[@]} )) || { red "TP=$TP 인데 GPUS 는 ${#_g[@]}장($GPUS)"; exit 1; }
if (( TP > 1 )); then
  shm="$(df -k /dev/shm 2>/dev/null | awk 'NR==2 {print $2}')"
  [[ "$shm" =~ ^[0-9]+$ ]] && (( shm < 1048576 )) && red "주의: /dev/shm 이 $((shm/1024))MiB 뿐 — 여러 장(TP=$TP)에서 NCCL 이 실패할 수 있음"
fi
export CUDA_VISIBLE_DEVICES="$GPUS"

# ---- 글 길이·파서 (모델 이름으로 자동, settings.env 로 덮어씀) ----
MODEL_MAX="$("$PY" - "$MODEL_PATH" <<'PY' 2>/dev/null
import json, sys
c = json.load(open(sys.argv[1] + "/config.json"))
for k in ("text_config", "llm_config", "language_config"):
    if isinstance(c.get(k), dict): c = {**c[k], **{x: y for x, y in c.items() if x == "max_position_embeddings"}}
print(c.get("max_position_embeddings") or "")
PY
)"
USER_LEN=1
if [[ -z "${MAX_MODEL_LEN:-}" ]]; then
  USER_LEN=0
  MAX_MODEL_LEN=65536
  [[ "$MODEL_MAX" =~ ^[0-9]+$ ]] && (( MODEL_MAX < MAX_MODEL_LEN )) && MAX_MODEL_LEN="$MODEL_MAX"
fi
# 후보를 앞에서부터: 이 vllm 이 아는 이름만 남기고, 띄운 뒤 실제 도구 호출이 되는지 확인해 안 되면 다음 후보로.
# Qwen4 는 vLLM 이 8월부터 지원하던 구조를 그대로 쓴다(vLLM Qwen4 블로그). 'qwen4' 파서는 Qwen4 전용 이미지에만 있고,
# 없으면 vllm-setting 레포의 Qwen3.8 설정(qwen3_coder / qwen3)으로 띄운다.
if [[ -n "${TOOL_CALL_PARSER:-}" ]]; then TOOLS_TRY=("$TOOL_CALL_PARSER")
else
  case "$LNAME" in
    *qwen4*)                     TOOLS_TRY=(qwen4 qwen3_coder hermes) ;;
    *qwen3*coder*|*qwen3.[5-9]*) TOOLS_TRY=(qwen3_coder hermes) ;;
    *qwen*|*hermes*)             TOOLS_TRY=(hermes) ;;
    *llama-3*|*llama3*)          TOOLS_TRY=(llama3_json hermes) ;;
    *llama-4*|*llama4*)          TOOLS_TRY=(llama4_pythonic hermes) ;;
    *mistral*|*devstral*)        TOOLS_TRY=(mistral hermes) ;;
    *gemma-4*|*gemma4*)          TOOLS_TRY=(gemma4 hermes) ;;
    *deepseek-v3*)               TOOLS_TRY=(deepseek_v3 hermes) ;;
    *glm-4*|*glm4*)              TOOLS_TRY=(glm45 hermes) ;;
    *gpt-oss*)                   TOOLS_TRY=(openai hermes) ;;
    *)                           TOOLS_TRY=(hermes) ;;
  esac
fi
if [[ -n "${REASONING_PARSER:-}" ]]; then REASON_TRY=("$REASONING_PARSER")
else
  case "$LNAME" in
    *qwen4*) REASON_TRY=(qwen4 qwen3) ;;
    *qwen3*instruct-2507*|*qwen3*coder*) REASON_TRY=() ;;
    *qwen3*|*qwq*) REASON_TRY=(qwen3) ;;
    *deepseek-r1*) REASON_TRY=(deepseek_r1) ;;
    *gpt-oss*) REASON_TRY=(openai_gptoss) ;;
    *) REASON_TRY=() ;;
  esac
fi
parser_names() {  # $1 = tool|reasoning → 이 vllm 이 아는 이름들(못 읽으면 빈 줄)
  "$PY" - "$1" <<'PY' 2>/dev/null
import sys
names = set()
mods = {"tool": [("vllm.tool_parsers", "ToolParserManager"), ("vllm.entrypoints.openai.tool_parsers", "ToolParserManager")],
        "reasoning": [("vllm.reasoning", "ReasoningParserManager")]}[sys.argv[1]]
for mod, cls in mods:
    try:
        m = getattr(__import__(mod, fromlist=[cls]), cls)
        for attr in ("tool_parsers", "reasoning_parsers", "lazy_parsers"): names |= set(getattr(m, attr, {}) or {})
    except Exception:
        pass
print(" ".join(sorted(names)))
PY
}
info "  vllm 이 아는 파서 확인 중…"
KNOWN_T="$(parser_names tool)"; KNOWN_R="$(parser_names reasoning)"
filter_known() { local known="$1" x; shift; for x in "$@"; do [[ -z "$known" || " $known " == *" $x "* ]] && echo "$x"; done; }
mapfile -t TOOLS_TRY < <(filter_known "$KNOWN_T" "${TOOLS_TRY[@]}")
(( ${#TOOLS_TRY[@]} )) || TOOLS_TRY=(hermes)
mapfile -t REASON_OK < <(filter_known "$KNOWN_R" "${REASON_TRY[@]}")
REASONING_PARSER="${REASON_OK[0]:-}"
VLLM_VER="$("$PY" -c 'import importlib.metadata as m; print(m.version("vllm"))' 2>/dev/null)"
# KV 캐시: 한 장에 올라가는 가중치가 45GB 를 넘으면 fp8 (vllm-setting H100 설정과 같은 이유 — 긴 글 길이를 담으려고)
USER_KV=1
if [[ -z "${KV_CACHE_DTYPE:-}" ]]; then
  USER_KV=0
  KV_CACHE_DTYPE=auto; awk -v g="$GB" -v t="$TP" 'BEGIN{exit !(g/t > 45)}' && KV_CACHE_DTYPE=fp8
fi
# Qwen4 + 새 vllm(0.36 이상): vLLM 공식 H100 레시피 설정을 그대로 쓴다(글 길이 auto = 메모리에 맞춰 자동으로 줄임)
Q4=0
if [[ "$LNAME" == *qwen4* && -n "$VLLM_VER" && "$(printf '%s\n0.36\n' "$VLLM_VER" | sort -V | head -1)" == "0.36" ]]; then Q4=1; fi
MEMSTEP=0      # 메모리 부족이 나면 1씩 올려 설정을 낮춰 다시 띄운다
RECIPE_EXTRAS=1
BASE_LEN="$MAX_MODEL_LEN"; BASE_KV="$KV_CACHE_DTYPE"
plan() {  # MEMSTEP 에 따라 이번 시도의 글 길이·KV·점유율을 정한다
  UTIL="${GPU_MEMORY_UTILIZATION:-0.90}"; SPEC=0
  if (( Q4 && RECIPE_EXTRAS )); then
    (( USER_LEN )) || MAX_MODEL_LEN=auto
    (( USER_KV )) || KV_CACHE_DTYPE=nvfp4
    SPEC=1
    case "$MEMSTEP" in
      1) SPEC=0; (( USER_KV )) || KV_CACHE_DTYPE=fp8 ;;
      2) SPEC=0; (( USER_KV )) || KV_CACHE_DTYPE=fp8; (( USER_LEN )) || MAX_MODEL_LEN=32768; UTIL=0.95 ;;
    esac
  else
    (( USER_KV )) || KV_CACHE_DTYPE="$BASE_KV"
    if (( ! USER_LEN )); then
      MAX_MODEL_LEN="$BASE_LEN"
      case "$MEMSTEP" in
        1) (( BASE_LEN > 32768 )) && MAX_MODEL_LEN=32768 ;;
        2) (( BASE_LEN > 16384 )) && MAX_MODEL_LEN=16384; UTIL=0.95 ;;
      esac
    fi
  fi
}
plan

SERVED="$NAME"
LOG="$LOGS/vllm-$HOSTN-$PORT-$(date +%m%d-%H%M).log"
make_args() {  # $1 = 도구 파서
  plan
  args=(serve "$MODEL_PATH" --served-model-name "$SERVED" --host 127.0.0.1 --port "$PORT"
        --tensor-parallel-size "$TP" --max-model-len "$MAX_MODEL_LEN"
        --gpu-memory-utilization "$UTIL" --kv-cache-dtype "$KV_CACHE_DTYPE"
        --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser "$1")
  [[ -n "${REASONING_PARSER:-}" ]] && args+=(--reasoning-parser "$REASONING_PARSER")
  [[ "$LNAME" == *qwen4* ]] && args+=(--trust-remote-code)  # vLLM Qwen4 레시피 그대로
  if (( Q4 && RECIPE_EXTRAS )); then   # vLLM Qwen4 레시피(H100)
    export VLLM_USE_RUST_FRONTEND=1
    args+=(--disable-flashinfer-autotune --attention-config.indexer_kv_dtype fp8)
    (( SPEC )) && args+=(--speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}')
  else
    unset VLLM_USE_RUST_FRONTEND
  fi
  if [[ -n "${EXTRA_ARGS:-}" ]]; then read -ra _x <<< "$EXTRA_ARGS"; args+=("${_x[@]}"); fi
}
TOOL_CALL_PARSER="${TOOLS_TRY[0]}"

cat <<INFO
== vLLM 시작
  모델      $MODEL_PATH (가중치 ${GB}GB)
  GPU       $GPUS  (TP $TP)
  글 길이   $MAX_MODEL_LEN$([[ "$MAX_MODEL_LEN" == auto ]] && echo " (메모리에 맞춰 자동)" || echo " 토큰") (모델 최대 ${MODEL_MAX:-?})
  vllm      $VLLM_BIN (${VLLM_VER:-버전 모름})
  파서      도구 ${TOOLS_TRY[*]} 순서로 시도, 생각 ${REASONING_PARSER:-없음}${REASON_TRY[0]:+ (원래 ${REASON_TRY[0]})}
  KV 캐시   $KV_CACHE_DTYPE
  주소      http://127.0.0.1:$PORT/v1   이름 $SERVED
  로그      $LOG
INFO

write_state() {
  { printf '%s=%q\n' SERVED "$SERVED" MODEL_PATH "$MODEL_PATH" PORT "$PORT" CTX "$MAX_MODEL_LEN" GPUS "$GPUS" PID "$1" LOG "$LOG" REASONING_PARSER "${REASONING_PARSER:-}"; } > "$STATE"
}

tool_probe() {  # 띄운 모델이 도구 호출을 실제로 하는지(pi 가 파일 편집·명령에 쓰는 기능)
  curl -s -m 180 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d "$(cat <<JSON
{"model": "$SERVED", "temperature": 0, "max_tokens": 1024,
 "messages": [{"role": "user", "content": "Use the get_weather tool to get the weather in Seoul. Do not answer in text."}],
 "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get weather for a city",
   "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
 "tool_choice": "auto", "chat_template_kwargs": {"enable_thinking": false}}
JSON
)" | python3 -c 'import sys,json
try: d=json.load(sys.stdin); m=d["choices"][0]["message"]; ok=bool(m.get("tool_calls")) and m["tool_calls"][0]["function"]["name"]=="get_weather"
except Exception: ok=False
sys.exit(0 if ok else 1)'
}
stop_pid() { kill -TERM -- "-$1" 2>/dev/null || kill -TERM "$1" 2>/dev/null; for _ in $(seq 1 30); do kill -0 "$1" 2>/dev/null || return 0; sleep 1; done; kill -KILL -- "-$1" 2>/dev/null || kill -KILL "$1" 2>/dev/null; }

if (( FG )); then
  make_args "$TOOL_CALL_PARSER"; write_state $$
  "$VLLM_BIN" "${args[@]}" 2>&1 | tee "$LOG"
  rm -f "$STATE"; exit 0
fi

OOM_RE='out of memory|OutOfMemory|CUDA out of|No available memory|larger than the maximum number of tokens|not enough (GPU )?memory|Cannot allocate memory|insufficient memory'
ARG_RE='unrecognized arguments|invalid choice|No such option|Extra inputs are not permitted|ambiguous option'
real_len() { curl -s -m 10 "http://127.0.0.1:$PORT/v1/models" | python3 -c 'import sys,json
try: print(json.load(sys.stdin)["data"][0].get("max_model_len") or "")
except Exception: print("")' 2>/dev/null; }
KSTEP=0; KERNELS_NEW=0
# 우리가 깐 새 vllm 이고 이 노드에 nvcc 가 없으면, 띄우기 전에 미리 빌드된 커널부터 준비
if [[ "$VLLM_BIN" == "$STORE"/envs/* ]] && ! command -v nvcc >/dev/null 2>&1 && [[ ! -x "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" ]]; then
  [[ -x "$(dirname "$VLLM_BIN")/../cuda-home/bin/nvcc" ]] && ensure_nvcc "$VLLM_BIN"
  ensure_kernels "$VLLM_BIN" || red "  (커널 없이 일단 띄워 봄)"
fi
ti=0; tries=0
while (( ti < ${#TOOLS_TRY[@]} )); do
  TOOL_CALL_PARSER="${TOOLS_TRY[$ti]}"; tries=$((tries+1))
  make_args "$TOOL_CALL_PARSER"
  setsid nohup "$VLLM_BIN" "${args[@]}" > "$LOG" 2>&1 < /dev/null &
  PID=$!
  write_state "$PID"
  info "  (시도 $tries: 도구 파서 $TOOL_CALL_PARSER, TP $TP, 글 길이 $MAX_MODEL_LEN, KV $KV_CACHE_DTYPE, pid $PID — 다 뜰 때까지 기다림. 큰 모델은 몇 분)"
  t0=$(date +%s); last=""; died=0
  while :; do
    server_up "$PORT" && break
    if ! kill -0 "$PID" 2>/dev/null; then died=1; break; fi
    line="$(grep -aE 'Loading|loaded|weights|KV cache|CUDA graph|Starting|ERROR|Error' "$LOG" 2>/dev/null | tail -n 1 | cut -c1-150)"
    [[ -n "$line" && "$line" != "$last" ]] && { info "  … $line"; last="$line"; }
    sleep 5
  done
  if (( died )); then
    rm -f "$STATE"
    why="$(grep -aiE "$OOM_RE|$ARG_RE|Error" "$LOG" | grep -av 'Traceback' | tail -n 3 | cut -c1-300)"
    if grep -qaE "Could not find nvcc|nvcc: (command )?not found|No such file or directory: .?nvcc" "$LOG" && (( KSTEP < 2 )); then
      red "  FlashInfer 가 커널을 컴파일하려는데 이 노드에 CUDA 컴파일러(nvcc)가 없어서 꺼짐 → 자동으로 준비하고 다시 띄움"
      mv -f "$LOG" "$LOG.fail$tries"
      if (( KSTEP == 0 && ! KERNELS_NEW )); then KSTEP=1; FORCE_KERNELS=1 ensure_kernels "$VLLM_BIN" && (( KERNELS_NEW )) && { sleep 3; continue; }; fi
      KSTEP=2; ensure_nvcc "$VLLM_BIN" && { sleep 3; continue; }
      red "== 커널도 못 받고 nvcc 도 준비 못 함. 위 오류를 보내 주세요."; exit 1
    fi
    if grep -qaiE "$ARG_RE" "$LOG" && (( Q4 && RECIPE_EXTRAS )); then
      red "  이 vllm 이 레시피 옵션 일부를 모름 → 그 옵션을 빼고 다시 띄움"; info "$why"
      RECIPE_EXTRAS=0; mv -f "$LOG" "$LOG.fail$tries"; sleep 3; continue
    fi
    if grep -qaiE "$OOM_RE" "$LOG"; then
      info "$why"
      # 1순위: 빈 GPU 가 있으면 GPU 를 두 배로 (H100 이 여러 장이면 이게 맞음)
      mapfile -t FREE < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', *' '$2 < 2048 {print $1}')
      if (( GPUS_AUTO && TP < 8 && ${#FREE[@]} >= TP*2 )); then
        TP=$((TP*2)); GPUS="$(IFS=,; echo "${FREE[*]:0:$TP}")"; export CUDA_VISIBLE_DEVICES="$GPUS"
        red "  메모리 부족으로 꺼짐 → GPU 를 $TP장($GPUS)으로 늘려 자동으로 다시 띄움"
        mv -f "$LOG" "$LOG.fail$tries"; sleep 5; continue
      fi
      # 2순위: 설정 낮추기 (추측 디코딩 끄기 → 글 길이 줄이기)
      if (( MEMSTEP < 2 )); then
        MEMSTEP=$((MEMSTEP+1))
        red "  메모리 부족으로 꺼짐 → 빈 GPU 가 더 없어서 설정을 낮춰 자동으로 다시 띄움 (단계 $MEMSTEP)"
        mv -f "$LOG" "$LOG.fail$tries"; sleep 5; continue
      fi
    fi
    red "== vLLM 이 꺼짐. 로그 끝부분 ($LOG):"; tail -n 40 "$LOG" >&2
    if grep -qaiE "$OOM_RE" "$LOG"; then red "→ 메모리 부족: GPU 를 늘리고 설정도 다 낮춰 봤지만 안 뜸(빈 GPU ${#FREE[@]}장, TP $TP)."
    elif grep -qiE "not supported|Unknown model|architectures.*not|does not recognize" "$LOG"; then
      red "→ 이 vllm(${VLLM_VER:-?})이 이 모델 구조를 모름. ./setup_vllm2.sh 로 새 vllm 을 셋업한 뒤 다시 실행."
    fi
    exit 1
  fi
  rl="$(real_len)"; [[ "$rl" =~ ^[0-9]+$ ]] && MAX_MODEL_LEN="$rl"
  [[ "$MAX_MODEL_LEN" =~ ^[0-9]+$ ]] || MAX_MODEL_LEN=32768
  write_state "$PID"
  info "  떴음($(( $(date +%s) - t0 ))초, 글 길이 $MAX_MODEL_LEN 토큰, GPU $GPUS). 도구 호출 확인 중…"
  if tool_probe; then
    { echo "TOOL_CALL_PARSER=$TOOL_CALL_PARSER"; } >> "$STATE"
    green "== 준비됨: $SERVED (도구 파서 $TOOL_CALL_PARSER, 도구 호출 확인됨). 이제 ./pi 로 쓰면 됩니다. 끄기: ./stop_vllm.sh"; exit 0
  fi
  if (( ti == ${#TOOLS_TRY[@]} - 1 )); then
    red "== 떠 있지만 도구 호출이 확인되지 않음(파서 ${TOOLS_TRY[*]} 모두). pi 는 대화는 되지만 파일 편집·명령 실행이 안 될 수 있음."
    exit 0
  fi
  red "  도구 파서 $TOOL_CALL_PARSER 로는 도구 호출이 안 됨 → 끄고 다음 파서로"
  stop_pid "$PID"; rm -f "$STATE"; sleep 3; ti=$((ti+1))
done
