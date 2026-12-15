#!/usr/bin/env bash
# 공통 설정. 다른 스크립트가 source 한다. 값은 settings.env → 셸 환경 순으로 덮어쓴다.
BUNDLE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$BUNDLE/settings.env" ]]; then
  mapfile -d '' -t _pre < <(env -0)
  set -a; source "$BUNDLE/settings.env"; set +a
  for _kv in "${_pre[@]}"; do [[ "$_kv" =~ ^[A-Za-z_][A-Za-z0-9_]*= ]] && export "$_kv"; done; unset _pre _kv
fi
red()   { printf '\033[31m%s\033[0m\n' "$*" >&2; }
green() { printf '\033[32m%s\033[0m\n' "$*"; }
info()  { printf '%s\n' "$*"; }

# 저장 위치: 코드(이 폴더)에는 아무것도 쓰지 않는다. 로그·캐시·상태는 group-volume.
STORE="${STORE:-/group-volume/$(id -un)/pi-vllm}"
if ! mkdir -p "$STORE" 2>/dev/null || [[ ! -w "$STORE" ]]; then
  red "저장 위치에 쓸 수 없음: $STORE → 이 폴더 아래 runtime/ 을 대신 씀 (settings.env 의 STORE 로 바꿀 수 있음)"
  STORE="$BUNDLE/runtime"; mkdir -p "$STORE"
fi
HOSTN="$(hostname -s 2>/dev/null || hostname)"
RUNTIME="$STORE/runtime/$(id -un)/$HOSTN"
LOGS="$STORE/logs"; STATE_DIR="$STORE/state"
mkdir -p "$RUNTIME"/{cache,tmp,hf,home} "$LOGS" "$STATE_DIR"
# 홈에 쓸 수 없는 노드(클러스터 규약)면 홈도 group-volume 쪽으로
[[ -w "${HOME:-/nonexistent}" ]] || export HOME="$RUNTIME/home"
PORT="${PORT:-8000}"
STATE="$STATE_DIR/$HOSTN-$PORT.env"

# 인터넷이 끊긴 곳: 어떤 라이브러리도 밖으로 나가지 않게
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 PI_OFFLINE=1
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"   # 새 vllm 첫 실행은 600초를 넘길 수 있음(Qwen4 레시피)
export HF_HOME="$RUNTIME/hf" XDG_CACHE_HOME="$RUNTIME/cache"
# FlashInfer 가 직접 컴파일한 커널·받은 cubin 도 group-volume 에 둔다 (기본은 홈 아래 ~/.cache/flashinfer — 노드가 바뀌면 지워짐)
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$STORE/flashinfer}"; mkdir -p "$FLASHINFER_WORKSPACE_BASE" 2>/dev/null
# TMPDIR 은 짧아야 한다: vllm 이 그 안에 유닉스 소켓을 만드는데 전체 경로가 107자를 넘으면 "AF_UNIX path too long" 으로 꺼진다
_t=""
for _c in "/tmp/pv-$(id -u)" "/dev/shm/pv-$(id -u)" "$STORE/t"; do
  if mkdir -p "$_c" 2>/dev/null && [[ -w "$_c" ]]; then _t="$_c"; break; fi
done
export TMPDIR="${_t:-$RUNTIME/tmp}"; unset _t _c
(( ${#TMPDIR} > 55 )) && echo "주의: 임시 폴더 경로가 김($TMPDIR, ${#TMPDIR}자) — vllm 소켓 경로 제한(107자)에 걸릴 수 있음" >&2
export TRITON_CACHE_DIR="$RUNTIME/cache/triton" TORCHINDUCTOR_CACHE_DIR="$RUNTIME/cache/inductor" VLLM_CACHE_ROOT="$RUNTIME/cache/vllm"

MODEL_DIRS="${MODEL_DIRS:-/rdata/models /group-volume/models /group-volume/$(id -un)/models /group-volume/data/hf_home/hub}"
DEEP_DIRS="${DEEP_DIRS:-/group-volume /rdata}"   # 위에서 못 찾으면 여기를 깊게(느림) 한 번 더

# ---- 모델 찾기 (run_vllm.sh·run_train.sh 공통) ----
disp_name() {  # 폴더 이름. HF 캐시 구조(models--Org--Name/snapshots/<해시>)면 Name
  local m="$1" n="${1##*/}"
  if [[ "$m" == */snapshots/* ]]; then n="${m%/snapshots/*}"; n="${n##*/models--}"; n="${n##*--}"; fi
  echo "$n"; }
is_llm_dir() {  # config.json + 가중치, 영상 모델(model_index.json) 아님
  [[ -f "$1/config.json" && ! -f "$1/model_index.json" ]] || return 1
  local g; for g in safetensors bin pt pth ckpt h5 msgpack; do compgen -G "$1/*.$g" >/dev/null && return 0; done; return 1; }
explain_model_dir() {  # 폴더가 있는데 모델로 못 알아볼 때: 안에 무엇이 있는지와 이유를 보여 준다
  local d="${1%/}" cfg w part
  [[ -e "$d" ]] || { red "  $d : 없는 경로"; return; }
  [[ -d "$d" ]] || { red "  $d : 폴더가 아님"; return; }
  [[ -r "$d" && -x "$d" ]] || { red "  $d : 읽을 권한이 없음 — $(ls -ld "$d" 2>&1)"; return; }
  info "  $d 안에 있는 것(위 20개, 전체 크기 $(timeout 60 du -shL "$d" 2>/dev/null | cut -f1)):"
  ls -la "$d" 2>&1 | sed -n '2,21p' | sed 's/^/    /'
  cfg="$(timeout 30 find -L "$d" -maxdepth 6 -name config.json 2>/dev/null | head -3)"
  w="$(timeout 30 find -L "$d" -maxdepth 6 \( -name '*.safetensors' -o -name '*.bin' -o -name '*.pt' -o -name '*.pth' -o -name '*.gguf' \) 2>/dev/null | head -3)"
  part="$(timeout 30 find -L "$d" -maxdepth 6 \( -name '*.incomplete' -o -name '*.part' -o -name '*.lock' -o -name '*.aria2' \) 2>/dev/null | head -3)"
  info "  config.json : ${cfg:-없음}"
  info "  가중치 파일 : ${w:-없음}"
  [[ -n "$part" ]] && info "  받다 만 파일 : $part"
  if [[ -z "$cfg" && -z "$w" ]]; then red "  → 모델 파일이 하나도 없음(빈 폴더이거나 다운로드가 안 됨)"
  elif [[ -z "$w" ]]; then red "  → config.json 은 있는데 가중치 파일이 없음(다운로드가 덜 됨)"
  elif [[ -z "$cfg" ]]; then red "  → 가중치는 있는데 config.json 이 없음(HF 형식이 아님)"
  elif [[ "$w" == *.gguf && "$w" != *safetensors* ]]; then red "  → GGUF 파일만 있음: 이 스크립트(transformers·vllm)로는 못 씀"
  else red "  → config.json 과 가중치가 서로 다른 폴더에 있음: 둘이 같이 있는 폴더를 --model 로 주세요"; fi
}
_scan() {  # <깊이> <뿌리들...>
  local depth="$1" root f d; shift
  for root in "$@"; do
    [[ -d "$root" ]] || continue
    while IFS= read -r f; do d="$(dirname "$f")"; is_llm_dir "$d" && echo "$d"; done \
      < <(timeout 60 find -L "$root" -maxdepth "$depth" -name config.json 2>/dev/null | sort)
  done | awk '!seen[$0]++'; }
find_models() { _scan 6 $MODEL_DIRS; }
resolve_model() {  # 이름(대소문자 무시) 또는 경로 → 모델 폴더. 못 찾으면 DEEP_DIRS 를 깊게 검색
  local want="${1%/}" m w
  if [[ "$want" == /* ]]; then
    is_llm_dir "$want" && { echo "$want"; return; }
    m="$(_scan 4 "$want" | head -1)"; [[ -n "$m" ]] && { echo "$m"; return; }   # 안쪽(HF 캐시 등)
    return
  fi
  w="${want##*/}"; w="${w,,}"
  while IFS= read -r m; do n="$(disp_name "$m")"; [[ "${n,,}" == "$w" ]] && { echo "$m"; return; }; done < <(find_models)
  # 줄인 이름(예: qwen4 → Qwen4-35B-A3B): 이름이 그 글자로 시작하거나 들어 있는 것 중 가장 짧은 이름
  m="$(while IFS= read -r m; do n="$(disp_name "$m")"; [[ "${n,,}" == "$w"* ]] && printf '%s\t%s\n' "${#n}" "$m"; done < <(find_models) | sort -n | head -1 | cut -f2)"
  [[ -z "$m" ]] && m="$(while IFS= read -r m; do n="$(disp_name "$m")"; [[ "${n,,}" == *"$w"* ]] && printf '%s\t%s\n' "${#n}" "$m"; done < <(find_models) | sort -n | head -1 | cut -f2)"
  [[ -n "$m" ]] && { echo "$m"; return; }
  echo "  (설정된 곳에 없어서 $DEEP_DIRS 를 깊게 찾는 중… 1~2분)" >&2
  while IFS= read -r f; do
    m="$(dirname "$f")"; n="$(disp_name "$m")"
    [[ "${n,,}" == "$w"* ]] && is_llm_dir "$m" && { echo "  찾음: $m  (settings.env 의 MODEL_DIRS 에 그 위 폴더를 넣으면 다음부터 빠름)" >&2; echo "$m"; return; }
  done < <(timeout 150 find -L $DEEP_DIRS -maxdepth 8 -ipath "*${w}*" -name config.json 2>/dev/null)
}
weights_gb() { du -sbL "$1"/*.safetensors "$1"/*.bin 2>/dev/null | awk '{s+=$1} END {printf "%.1f", s/1e9}'; }

server_up() { curl -sf -m 3 "http://127.0.0.1:$1/v1/models" >/dev/null 2>&1; }

# ---- 이미 깔린 python 환경 찾기 (vllm·학습 공용) ----
# 얕은 후보: PATH · llm-envs · group-volume/user-volume/HOME/opt 의 .venv* · conda. 없으면 DEEP_DIRS·HOME 를 깊게 find
_env_globs() {
  local b
  for b in "$STORE"/envs/*/bin "${LLM_ENVS:-$HOME/.local/share/llm-envs}"/*/bin \
           /group-volume/$(id -un)/*/.venv*/bin /group-volume/$(id -un)/.venv*/bin /group-volume/$(id -un)/*/llm-envs/*/bin \
           /group-volume/*/.venv*/bin /group-volume/*/*/.venv*/bin /group-volume/*/llm-envs/*/bin \
           /user-volume/*/.venv*/bin /user-volume/*/*/.venv*/bin "$HOME"/.venv*/bin "$HOME"/*/.venv*/bin "$HOME"/.venvs/*/bin \
           /opt/venvs/*/bin /opt/conda/bin /opt/conda/envs/*/bin "$HOME"/miniconda3/envs/*/bin "$HOME"/anaconda3/envs/*/bin; do
    [[ -x "$b/python" ]] && echo "$b"
  done
}
# find_env_bins <파일명>: 그 파일(bin/vllm 또는 bin/python)이 있는 bin 폴더들
find_env_bins() {
  local f="$1" out
  out="$( { [[ "$f" == vllm ]] && { command -v vllm 2>/dev/null | xargs -r dirname; echo "$HOME/.local/bin"; }; command -v python3 2>/dev/null | xargs -r dirname; _env_globs; } | while read -r b; do [[ -x "$b/$f" ]] && echo "$b"; done | awk '!s[$0]++')"
  if [[ -z "$out" || "${DEEP_ENV:-0}" == 1 ]]; then
    echo "  (이미 깔린 $f 환경을 깊게 찾는 중… 1~2분)" >&2
    out="$( { echo "$out"; timeout 120 find -L $DEEP_DIRS "$HOME" /user-volume /opt -maxdepth 7 -path "*/bin/$f" \( -type f -o -type l \) 2>/dev/null | xargs -r -n1 dirname; } | awk 'NF && !s[$0]++')"
  fi
  echo "$out"
}

# vllm 실행 파일에 딸린 python: 같은 bin 의 python → 실행 파일 첫 줄(#!) → python3  (pip --user 설치는 ~/.local/bin 에 python 이 없음)
vllm_py() {
  local d; d="$(dirname "$1")"
  [[ -x "$d/python" ]] && { echo "$d/python"; return; }
  local sb; sb="$(head -c 200 "$1" 2>/dev/null | head -1)"
  if [[ "$sb" == '#!'* ]]; then sb="${sb#\#!}"; sb="${sb%% *}"; [[ -x "$sb" ]] && { echo "$sb"; return; }; fi
  command -v python3
}

# pi 실행 파일: zip 묶음에는 들어 있다. git 레포에는 없어서(118MB) 처음 쓸 때 pi 공식 배포처에서 받아 확인(sha256) 후 푼다
PI_VER=v1.10.0
PI_URL="${PI_URL:-https://github.com/earendil-works/pi/releases/download/$PI_VER/pi-linux-x64.tar.gz}"
PI_TGZ_SHA=9d3ab63c88f9974b74526b206592f50b2ef6e5858a5016d174a0234b28a6bd82
ensure_pi() {
  local b="$BUNDLE/bin/pi/pi" t
  if [[ ! -s "$b" ]]; then
    info "pi 실행 파일이 없어서 받는 중 ($PI_URL, 59MB)…"
    t="$(mktemp -d)" || return 1
    if command -v curl >/dev/null; then curl -fsSL -o "$t/pi.tgz" "$PI_URL"; else wget -q -O "$t/pi.tgz" "$PI_URL"; fi \
      || { red "pi 를 못 받음: 이 노드에서 GitHub 에 못 닿음. pi 가 들어 있는 zip 묶음(pi-vllm_vX.Y.Z.zip)을 쓰세요."; rm -rf "$t"; return 1; }
    if command -v sha256sum >/dev/null && [[ "$(sha256sum "$t/pi.tgz" | cut -c1-64)" != "$PI_TGZ_SHA" ]]; then red "받은 pi 파일이 원본과 다름(sha256 불일치) — 쓰지 않음"; rm -rf "$t"; return 1; fi
    mkdir -p "$BUNDLE/bin" && tar xzf "$t/pi.tgz" -C "$BUNDLE/bin" && rm -rf "$t" || { red "pi 압축 풀기 실패"; return 1; }
  fi
  [[ -x "$b" ]] || chmod +x "$b"
}

# ---- FlashInfer 커널 ----
# 새 vllm 은 FlashInfer 가 GPU 커널을 처음 쓸 때 그 자리에서 컴파일한다(nvcc 필요). CUDA 툴킷이 없는 노드에서는
# "Could not find nvcc and default cuda_home=..." 로 꺼진다 → 미리 빌드된 커널을 받아 둔다(FlashInfer 공식: flashinfer download-kernels)
_env_pip() {  # $1 = 그 환경의 python, 나머지 = 깔 것
  local py="$1" uv; shift
  uv="$(command -v uv 2>/dev/null)"; [[ -z "$uv" && -x "$STORE/envs/_uv/bin/uv" ]] && uv="$STORE/envs/_uv/bin/uv"
  ( unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE PIP_NO_INDEX
    export UV_CACHE_DIR="$STORE/cache/uv" PIP_CACHE_DIR="$STORE/cache/pip" UV_LINK_MODE=copy
    if [[ -n "$uv" ]]; then "$uv" pip install --python "$py" ${PIP_INDEX_URL:+--index-url "$PIP_INDEX_URL"} "$@"
    else "$py" -m pip install ${PIP_INDEX_URL:+-i "$PIP_INDEX_URL"} "$@"; fi )
}
# flashinfer.ai(휠 목록)이 막힌 노드용: 같은 파일이 GitHub(flashinfer-ai/flashinfer Releases)에 있으므로 거기서 직접 받는다.
# 받은 파일은 $STORE/wheels/flashinfer-<버전>/ 에 둔다 — 사람이 그 폴더에 파일을 올려 둬도 그대로 쓴다.
_FI_SHA="
flashinfer_cubin-0.7.6.post1-py3-none-any.whl 7ff64fe6c98280d915f84e2b25b5f9320d51e7b1eccb14002bd9a2173413e72d
flashinfer_jit_cache-0.7.6.post1+cu130-cp39-abi3-manylinux_2_28_x86_64.whl 85b8e689e0fb087bd36459b1ed293a7298b584b20620b01dac7b86188f7809fb
flashinfer_jit_cache_sm90a-0.7.6.post1+cu130-cp39-abi3-manylinux_2_28_x86_64.whl 37e1ab6b0db53e4863c40a8b06f13434aba3bbb645c2b02b93230fc80fe5b4c0
"
_fi_wheels() {  # $1 = python. 이 환경·이 GPU 에 필요한 휠 파일 이름 3개를 출력
  local py="$1" ver cv cu cap sm
  ver="$("$py" -c 'import importlib.metadata as m; print(m.version("flashinfer-python"))' 2>/dev/null)"
  cv="$("$py" -c 'import torch; print(torch.version.cuda or "")' 2>/dev/null)"
  [[ -n "$ver" && "$cv" =~ ^([0-9]+)\.([0-9]+) ]] || return 1
  cu=""; for c in 135 134 130 129; do (( BASH_REMATCH[1]*10 + BASH_REMATCH[2] >= c )) && { cu="cu$c"; break; }; done
  [[ -n "$cu" ]] || return 1
  cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')"
  case "$cap" in 8.0) sm=sm80 ;; 8.9) sm=sm89 ;; 9.0) sm=sm90a ;; 10.0) sm=sm100a ;; 10.3) sm=sm103a ;; 12.0) sm=sm120f ;; 12.1) sm=sm121a ;; *) sm=sm90a ;; esac
  echo "flashinfer_cubin-$ver-py3-none-any.whl"
  echo "flashinfer_jit_cache-$ver+$cu-cp39-abi3-manylinux_2_28_x86_64.whl"
  echo "flashinfer_jit_cache_$sm-$ver+$cu-cp39-abi3-manylinux_2_28_x86_64.whl"
}
_kernels_from_github() {  # $1 = vllm 실행 파일
  local py ver dir f want got ok=1 base
  py="$(vllm_py "$1")"
  ver="$("$py" -c 'import importlib.metadata as m; print(m.version("flashinfer-python"))' 2>/dev/null)"
  mapfile -t FI_FILES < <(_fi_wheels "$py"); (( ${#FI_FILES[@]} == 3 )) || { red "  flashinfer·torch 버전을 못 읽음"; return 1; }
  dir="${FI_WHEELS:-$STORE/wheels/flashinfer-$ver}"; mkdir -p "$dir"
  base="${FI_BASE:-https://github.com/flashinfer-ai/flashinfer/releases/download/v$ver}"
  info "  flashinfer.ai 가 막혀 있어 GitHub Releases 에서 직접 받음 → $dir"
  for f in "${FI_FILES[@]}"; do
    want="$(awk -v f="$f" '$1==f {print $2}' <<< "$_FI_SHA")"
    if [[ -s "$dir/$f" ]]; then
      got="$(sha256sum "$dir/$f" | cut -c1-64)"
      if [[ -z "$want" || "$got" == "$want" ]]; then info "    있음: $f"; continue; fi
      info "    덜 받아졌거나 다른 파일 → 이어서 받음: $f"
    fi
    info "    받는 중: $f"
    curl -fL --retry 3 --retry-delay 5 -C - --progress-bar -o "$dir/$f" "$base/${f//+/%2B}" || curl -fL --retry 2 -o "$dir/$f" "$base/$f" \
      || { red "    못 받음: $f"; ok=0; continue; }
    got="$(sha256sum "$dir/$f" | cut -c1-64)"
    [[ -z "$want" || "$got" == "$want" ]] || { red "    받은 파일이 원본과 다름(sha256): $f"; rm -f "$dir/$f"; ok=0; }
  done
  if (( ! ok )); then
    red "  이 노드에서 GitHub Releases 다운로드도 안 됨. 아래 3개 파일을 $dir/ 에 올려 두고 다시 실행하면 그대로 씀:"
    printf '    %s\n' "${FI_FILES[@]}" >&2
    return 1
  fi
  _env_pip "$py" --no-deps "${FI_FILES[@]/#/$dir/}"
}
ensure_kernels() {  # $1 = vllm 실행 파일. 0 = 준비됨(또는 해당 없음), 1 = 못 받음
  local bin fi ver mark
  bin="$(dirname "$1")"; fi="$bin/flashinfer"
  [[ -x "$fi" ]] || return 0
  "$fi" --help 2>/dev/null | grep -q "download-kernels" || return 0
  ver="$("$(vllm_py "$1")" -c 'import importlib.metadata as m; print(m.version("flashinfer-python"))' 2>/dev/null)"
  mark="$bin/.kernels-ok-${ver:-x}"
  [[ -f "$mark" && "${FORCE_KERNELS:-0}" != 1 ]] && return 0
  info "== FlashInfer 미리 빌드된 커널 받는 중 (처음 한 번, 약 2GB) — 이 노드에 CUDA 컴파일러(nvcc)가 없어서 필요"
  # 1) 사람이 올려 둔 파일이나 GitHub Releases (flashinfer.ai 가 막힌 노드에서도 됨)  2) FlashInfer 공식 명령
  if _kernels_from_github "$1" || ( unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE PIP_NO_INDEX
       export PATH="$bin:$STORE/envs/_uv/bin:$PATH" VIRTUAL_ENV="$(dirname "$bin")" UV_CACHE_DIR="$STORE/cache/uv" PIP_CACHE_DIR="$STORE/cache/pip" UV_LINK_MODE=copy
       "$fi" download-kernels --mode minimal >"$TMPDIR/fi-dl.log" 2>&1 || { tail -n 6 "$TMPDIR/fi-dl.log" >&2; false; } ); then
    : > "$mark"; KERNELS_NEW=1; info "  ✓ 커널 준비됨"; return 0
  fi
  red "  커널을 못 받음(위 오류)"; return 1
}
# 노드에 CUDA 툴킷이 없을 때: pip 의 nvcc 로 CUDA_HOME 을 만들어 FlashInfer 가 커널을 컴파일할 수 있게 한다.
# FlashInfer(jit/cpp_ext.py)가 찾는 것: $CUDA_HOME/bin/nvcc, $CUDA_HOME/include, -L$CUDA_HOME/lib64 -L$CUDA_HOME/lib64/stubs -lcudart -lcuda, PATH 의 c++·ninja
ensure_nvcc() {  # $1 = vllm 실행 파일
  local bin py site cv maj min home nv root d f so t
  bin="$(dirname "$1")"; py="$(vllm_py "$1")"; home="$(dirname "$bin")/cuda-home"
  if [[ ! -f "$home/.ok" ]]; then
    command -v c++ >/dev/null || command -v g++ >/dev/null || { red "  C++ 컴파일러(c++/g++)가 없어서 커널을 컴파일할 수 없음"; return 1; }
    cv="$("$py" -c 'import torch; print(torch.version.cuda or "")' 2>/dev/null)"
    [[ "$cv" =~ ^([0-9]+)\.([0-9]+) ]] || { red "  torch 의 CUDA 버전을 못 읽음"; return 1; }
    maj="${BASH_REMATCH[1]}"; min="${BASH_REMATCH[2]}"
    info "== nvcc(CUDA $maj.$min 컴파일러)를 pip 으로 받는 중 — 이 노드에 CUDA 툴킷이 없어서 필요"
    if ls "$STORE"/wheels/cuda-nvcc/*.whl >/dev/null 2>&1 && _env_pip "$py" --no-index --find-links "$STORE/wheels/cuda-nvcc" nvidia-cuda-nvcc ninja; then
      info "  (사람이 올려 둔 파일 $STORE/wheels/cuda-nvcc 로 설치)"
    elif (( maj >= 13 )); then   # CUDA 13 부터 패키지 이름에 -cu13 이 붙지 않는다
      _env_pip "$py" "nvidia-cuda-nvcc==$maj.$min.*" ninja || _env_pip "$py" "nvidia-cuda-nvcc>=$maj.0,<$((maj+1))" ninja || { red "  nvcc 를 못 받음"; return 1; }
    else
      _env_pip "$py" "nvidia-cuda-nvcc-cu$maj==$maj.$min.*" ninja || _env_pip "$py" "nvidia-cuda-nvcc-cu$maj" ninja || { red "  nvcc 를 못 받음"; return 1; }
    fi
    site="$("$py" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])' 2>/dev/null)"
    nv="$(find "$site/nvidia" -name nvcc -type f 2>/dev/null | head -1)"
    [[ -n "$nv" ]] || { red "  받은 패키지에 nvcc 가 없음 ($site/nvidia)"; return 1; }
    root="$(dirname "$(dirname "$nv")")"; chmod +x "$root"/bin/* 2>/dev/null
    rm -rf "$home"; mkdir -p "$home/include" "$home/lib64/stubs"
    ln -sfn "$root/bin" "$home/bin"; [[ -d "$root/nvvm" ]] && ln -sfn "$root/nvvm" "$home/nvvm"
    for d in "$site"/nvidia/*/include; do [[ -d "$d" ]] && cp -rsf "$d"/. "$home/include/" 2>/dev/null; done
    for d in "$site"/nvidia/*/lib "$site"/nvidia/*/lib64; do
      [[ -d "$d" ]] || continue
      for f in "$d"/*.so*; do [[ -e "$f" ]] && ln -sf "$f" "$home/lib64/"; done
    done
    # 링크용 이름: libcudart.so (pip 에는 libcudart.so.13 만 있음), libcuda.so (드라이버의 libcuda.so.1)
    if [[ ! -e "$home/lib64/libcudart.so" ]]; then
      so="$(ls "$home"/lib64/libcudart.so.* 2>/dev/null | head -1)"; [[ -n "$so" ]] && ln -sf "$so" "$home/lib64/libcudart.so"
    fi
    so="$(ldconfig -p 2>/dev/null | awk '/libcuda\.so\.1/ {print $NF; exit}')"
    [[ -z "$so" ]] && so="$(ls /usr/lib/x86_64-linux-gnu/libcuda.so.1 /usr/lib64/libcuda.so.1 /usr/local/nvidia/lib64/libcuda.so.1 /usr/lib/libcuda.so.1 2>/dev/null | head -1)"
    [[ -n "$so" ]] && ln -sf "$so" "$home/lib64/stubs/libcuda.so"
    # 실제로 컴파일·링크가 되는지 작은 파일로 확인 (FlashInfer 와 같은 방식)
    t="$(mktemp -d)"; printf '#include <cuda_runtime.h>\n__global__ void k(float* x){ x[0] = 1.f; }\nint f(){ return (int)cudaSuccess; }\n' > "$t/a.cu"
    if ! ( cd "$t" && "$home/bin/nvcc" --std=c++20 -c a.cu -o a.o -I"$home/include" >"$t/log" 2>&1 \
           && "${CXX:-c++}" a.o -shared -L"$home/lib64" -L"$home/lib64/stubs" -lcudart -lcuda -o a.so >>"$t/log" 2>&1 ); then
      red "  nvcc 는 받았지만 시험 컴파일이 실패함:"; tail -n 12 "$t/log" >&2; rm -rf "$t"; return 1
    fi
    rm -rf "$t"; : > "$home/.ok"
    info "  ✓ nvcc 준비됨: $("$home/bin/nvcc" --version 2>/dev/null | grep -o 'release [0-9.]*' | head -1), 시험 컴파일·링크 통과"
  fi
  export CUDA_HOME="$home" CUDA_PATH="$home" PATH="$home/bin:$bin:$PATH"
  export FLASHINFER_NVCC="$home/bin/nvcc"
}
