#!/usr/bin/env bash
# 두 번째 vllm(새 버전)을 group-volume 에 따로 설치한다. 기존 vllm 은 건드리지 않는다.
#   ./setup_vllm2.sh          Qwen4 용 vLLM nightly 를 $STORE/envs/vllm-new 에 설치
# 설치 뒤 run_vllm.sh 가 모델마다 '그 모델을 아는 vllm' 중 버전 높은 것을 자동으로 고른다.
# 인트라넷 pip 미러가 있으면 settings.env 의 PIP_INDEX_URL 을 쓴다.
set -uo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
# 설치는 인터넷(또는 미러)이 필요하므로 오프라인 표시는 이 스크립트에서만 끈다
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE PIP_NO_INDEX

ENV="${VLLM2_ENV:-$STORE/envs/vllm-new}"
SPEC="${VLLM2_SPEC:-vllm}"
NIGHTLY="${VLLM2_INDEX:-https://wheels.vllm.ai/nightly}"
export UV_CACHE_DIR="$STORE/cache/uv" PIP_CACHE_DIR="$STORE/cache/pip" UV_LINK_MODE=copy
mkdir -p "$STORE/envs" "$UV_CACHE_DIR"

PYBASE="$(vllm_py "$(command -v vllm 2>/dev/null || echo /nonexistent)")"
[[ -x "$PYBASE" ]] || PYBASE="$(command -v python3)"
info "== 두 번째 vllm 설치"
info "  위치     $ENV"
info "  python   $PYBASE ($("$PYBASE" -V 2>&1))"
info "  받는 곳  ${PIP_INDEX_URL:-PyPI} + $NIGHTLY"
nvidia-smi 2>/dev/null | grep -o "CUDA Version: [0-9.]*" | head -1 | sed 's/^/  드라이버 /'

# uv: PATH → 이미 받은 것 → pip 으로 받기
UV="$(command -v uv 2>/dev/null)"
[[ -z "$UV" && -x "$STORE/envs/_uv/bin/uv" ]] && UV="$STORE/envs/_uv/bin/uv"
if [[ -z "$UV" ]]; then
  info "  uv 받는 중…"
  "$PYBASE" -m pip install -q --target "$STORE/envs/_uv" uv ${PIP_INDEX_URL:+-i "$PIP_INDEX_URL"} \
    && UV="$(ls "$STORE/envs/_uv/bin/uv" 2>/dev/null)"
fi
[[ -n "$UV" ]] || { red "uv 를 못 받음(pip 접속 실패). 이 노드에서 PyPI 나 미러에 닿는지 확인 필요."; exit 1; }

[[ -x "$ENV/bin/python" ]] || "$UV" venv -q --python "$PYBASE" "$ENV" || { red "venv 생성 실패"; exit 1; }
info "  vllm 설치 중… (torch 포함 수 GB, 10~30분)"
t0=$(date +%s)
"$UV" pip install --python "$ENV/bin/python" -U "$SPEC" tiktoken --torch-backend=auto --prerelease=allow \
   ${PIP_INDEX_URL:+--index-url "$PIP_INDEX_URL"} --extra-index-url "$NIGHTLY" --index-strategy unsafe-best-match \
  || { red "설치 실패(위 오류). 노드에서 $NIGHTLY 에 못 닿으면 미러 주소를 settings.env 의 VLLM2_INDEX 로."; exit 1; }
V="$("$ENV/bin/python" -c 'import importlib.metadata as m; print(m.version("vllm"))' 2>/dev/null)"
info "  설치 끝: vllm $V ($(( ($(date +%s)-t0)/60 ))분)"

# CUDA 툴킷(nvcc)이 없는 노드: FlashInfer 미리 빌드된 커널을 받아 둔다
command -v nvcc >/dev/null 2>&1 || [[ -x "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" ]] || ensure_kernels "$ENV/bin/vllm" || red "  (커널은 run_vllm.sh 가 띄울 때 다시 시도함)"

# 확인: Qwen4 를 이 vllm 이 아는지
Q="$(resolve_model Qwen4-35B-A3B 2>/dev/null)"
if [[ -n "$Q" ]]; then
  if mt="$("$ENV/bin/python" "$BUNDLE/model_ok.py" "$Q" 2>/dev/null)"; then info "  ✓ 새 vllm 이 $mt 를 앎 → ./run_vllm.sh Qwen4-35B-A3B"
  else red "  ✗ 새 vllm($V)도 '$mt' 를 모름. VLLM2_SPEC 로 버전을 지정해 다시 실행 필요."; exit 1; fi
fi
