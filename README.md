# pi-vllm — 인터넷 끊긴 H100 노드에서 vLLM 서빙 + pi 에이전트

> **에이전트 작업 안내** · 수정 전 [AGENTS.md](./AGENTS.md)를 먼저 읽고 작업할 하위 폴더의 지침도 확인하세요. 자동으로 읽지 않는 도구에서는 첫 요청에 `저장소 루트의 AGENTS.md와 작업 경로의 하위 지침을 먼저 읽고 진행해.`를 덧붙이세요.

인터넷이 없는 GPU 노드에서 vLLM으로 모델을 올리고 pi 코딩 에이전트를 연결하는 스크립트 묶음입니다.

<!-- code-structure:begin -->
## 코드 구조

[**데이터 흐름 · 변경 영향 · 테스트 · 유지보수 보기 →**](./docs/code-atlas.md)

![pi-vllm · 코드 구조](./docs/code-structure.svg)

[원본 SVG](./docs/code-structure.svg) · [분석 기준 `e19f5cf31e`](https://github.com/33modeling/pi-vllm/tree/e19f5cf31e3cbd4febf5087afcf3098942621302)

<details>
<summary>그림에 표시한 경로와 근거</summary>

- [`train.py:159`](https://github.com/33modeling/pi-vllm/blob/e19f5cf31e3cbd4febf5087afcf3098942621302/train.py#L159) · [`main`](https://github.com/33modeling/pi-vllm/blob/e19f5cf31e3cbd4febf5087afcf3098942621302/train.py#L159)
  - [L174](https://github.com/33modeling/pi-vllm/blob/e19f5cf31e3cbd4febf5087afcf3098942621302/train.py#L174) 호출식 → [`load`](https://github.com/33modeling/pi-vllm/blob/e19f5cf31e3cbd4febf5087afcf3098942621302/train.py#L20)
  - [L175](https://github.com/33modeling/pi-vllm/blob/e19f5cf31e3cbd4febf5087afcf3098942621302/train.py#L175) 호출식 → [`run_key`](https://github.com/33modeling/pi-vllm/blob/e19f5cf31e3cbd4febf5087afcf3098942621302/train.py#L102)
  - [L175](https://github.com/33modeling/pi-vllm/blob/e19f5cf31e3cbd4febf5087afcf3098942621302/train.py#L175) 호출식 → [`data_sig`](https://github.com/33modeling/pi-vllm/blob/e19f5cf31e3cbd4febf5087afcf3098942621302/train.py#L108)
- [`monitor.py:568`](https://github.com/33modeling/pi-vllm/blob/e19f5cf31e3cbd4febf5087afcf3098942621302/monitor.py#L568) · [`render`](https://github.com/33modeling/pi-vllm/blob/e19f5cf31e3cbd4febf5087afcf3098942621302/monitor.py#L568)
  - [L569](https://github.com/33modeling/pi-vllm/blob/e19f5cf31e3cbd4febf5087afcf3098942621302/monitor.py#L569) 호출식 → [`kst`](https://github.com/33modeling/pi-vllm/blob/e19f5cf31e3cbd4febf5087afcf3098942621302/monitor.py#L63)
  - [L590](https://github.com/33modeling/pi-vllm/blob/e19f5cf31e3cbd4febf5087afcf3098942621302/monitor.py#L590) 호출식 → [`change`](https://github.com/33modeling/pi-vllm/blob/e19f5cf31e3cbd4febf5087afcf3098942621302/monitor.py#L549)
  - [L601](https://github.com/33modeling/pi-vllm/blob/e19f5cf31e3cbd4febf5087afcf3098942621302/monitor.py#L601) 호출식 → [`ago`](https://github.com/33modeling/pi-vllm/blob/e19f5cf31e3cbd4febf5087afcf3098942621302/monitor.py#L67)
- [`train.py:262`](https://github.com/33modeling/pi-vllm/blob/e19f5cf31e3cbd4febf5087afcf3098942621302/train.py#L262) · [`evaluate`](https://github.com/33modeling/pi-vllm/blob/e19f5cf31e3cbd4febf5087afcf3098942621302/train.py#L262)
  - [L268](https://github.com/33modeling/pi-vllm/blob/e19f5cf31e3cbd4febf5087afcf3098942621302/train.py#L268) 호출식 → [`micro`](https://github.com/33modeling/pi-vllm/blob/e19f5cf31e3cbd4febf5087afcf3098942621302/train.py#L82)
  - [L269](https://github.com/33modeling/pi-vllm/blob/e19f5cf31e3cbd4febf5087afcf3098942621302/train.py#L269) 호출식 → [`gen_batch`](https://github.com/33modeling/pi-vllm/blob/e19f5cf31e3cbd4febf5087afcf3098942621302/train.py#L254)
  - [L272](https://github.com/33modeling/pi-vllm/blob/e19f5cf31e3cbd4febf5087afcf3098942621302/train.py#L272) 호출식 → [`is_oom`](https://github.com/33modeling/pi-vllm/blob/e19f5cf31e3cbd4febf5087afcf3098942621302/train.py#L209)

[AGENTS.md](./AGENTS.md)

표시한 버전에서 확인한 경로만 발췌했습니다. 실행 순서와 조건별 분기는 해당 줄에서 확인하세요.

</details>
<!-- code-structure:end -->

## v1.4.9

group-volume 에 있는 모델을 vLLM 으로 GPU 에 올리고, pi 코딩 에이전트가 그 모델을 쓰게 하는 묶음.
인터넷이 없어도 된다(pi 는 Node 없이 도는 리눅스 실행 파일을 넣어 둠, 모든 프로그램은 오프라인 모드).

## 쓰는 법

```bash
git clone https://github.com/33modeling/pi-vllm && cd pi-vllm
# git 이 안 되면 zip: python3 -m zipfile -e pi-vllm_v1.4.0.zip . && cd pi-vllm && chmod +x *.sh pi   (unzip 이 없는 노드용)
./qwen4                          # Qwen4 바로 띄우기 (= ./run_vllm.sh qwen4, 이름은 앞 글자만 줘도 됨)
./run_vllm.sh --list              # 찾은 모델과 필요한 H100 수
./run_vllm.sh Qwen2.5-14B-Instruct  # 모델 이름(폴더 이름)으로 띄우기. 인자 없으면 목록에서 번호로 고름
./pi                              # 그 모델로 pi 열기 (한 번만 묻기: ./pi -p "질문" — 스크립트·파이프에서 부르면 입력을 기다리므로 끝에 < /dev/null)
./status.sh                       # 서빙 상태·GPU
./stop_vllm.sh                    # 끄고 GPU 돌려주기
```

`run_vllm.sh` 는 백그라운드로 띄우고 준비될 때까지 기다린 뒤 끝난다. 이 화면에서 로그를 보며 돌리려면 `--fg`.

## 실험 점검 (pi 에게 맡기기)

`python3 monitor.py` 한 번으로 switch V9, OPD, SFT-Diffusion 세 실험의 진행과 문제를 함께 본다. 에이전트는 [점검 지침](MONITOR.md#2-한-번-점검하는-순서)에 따라 코드 저장소를 갱신하고 신규 승인 노드가 사용한 커밋을 확인한다.
판정 규칙, 원인 찾는 순서, 보고 형식은 [MONITOR.md](MONITOR.md) 에 있다. pi 에게는 이렇게 시킨다: `MONITOR.md 읽고 그대로 30분마다 점검해`.
점검 기록은 `$STORE/monitor/` 에 쌓인다.

## GPU 나눠 쓰기 (settings.env)
- `GPUS=0,1`: 서빙(`run_vllm.sh`, `./qwen4`)은 1·2번째 GPU 에 나눠 올린다(TP 2).
- `TRAIN_GPUS=2,3`: 학습(`run_train.sh`)은 3·4번째 GPU 에서 장마다 하나씩 돈다(seed 만 다른 같은 실험).
- 번호는 nvidia-smi 번호라 0부터 센다. 정해 둔 GPU 를 이미 다른 작업이 쓰고 있으면 학습은 그 GPU 를 건너뛴다.
- 서빙 GPU 를 정해 두면 메모리 부족 때 GPU 를 자동으로 늘리지 않고 설정을 낮춰 다시 띄운다.

## 학습 실험 (서빙과 따로): 데이터셋 하나로 되는가

`data/` 의 decision 세트 하나(휴대폰 비서 에뮬레이터 실행 기록(가짜 샘플 데이터)에서 뽑은 D1 길 고르기·D2 단계 관문·D3 등록 판정, 약 1MB, 함께 들어 있음 — 받을 것 없음)로
`gemma-3-4b-it` 을 LoRA 학습한다. 에포크마다 val 정답률을 재고, 끝나면 val 최고 에포크로 test 를 한 번 잰다. 비교 대상은 지금 규칙(하한선)과 학습 전 모델(0에포크).
기본 1만 에포크라 사실상 `./run_train.sh --stop` 으로 멈출 때까지 계속 돈다(짧게 돌리려면 `--epochs 10`). val 최고 기록이 바뀔 때마다 그 에포크의 test 와 `summary.json`·`lora_best.pt` 를 써 두므로 언제 멈춰도 결과가 남는다. 학습 줄이 341개뿐이라 정답률은 보통 수십 에포크 안에 더 오르지 않는다 — 그 뒤는 같은 데이터를 반복할 뿐이다. 에포크 시간은 v1.4.9 에서 방식이 바뀌어 아직 안 쟀다(`--status` 에 에포크당 초·초당 줄 수가 나온다).

**GPU 를 놀리지 않게(v1.4.9)**: 여러 장 노드는 3시간 평균 GPU 사용률이 10% 아래면 회수된다. 전에는 한 번에 한 줄만 학습하고 평가도 한 문항씩 생성해서 GPU 가 거의 놀았다. 지금은 토큰화를 처음 한 번만 하고, 학습·평가 모두 여러 줄을 한 번에 GPU 에 올린다(`--batch-tokens`, 기본 8192 토큰. 메모리가 모자라면 스스로 반으로 줄이고, 묶음 처리가 안 되는 모델이면 한 줄씩으로 돌아간다). 옵티마이저 한 걸음은 전과 같이 8줄(`--accum`)이라 학습 설정은 그대로다. val 평가는 100 에포크까지 매번, 그 뒤는 5 에포크마다(`--eval-every`).

**노드가 꺼져도 이어서(v1.4.9)**: 10분마다, 그리고 val 최고 기록이 바뀔 때마다 `ckpt_last.pt` 를 쓴다. 새 노드에서 `./run_train.sh` 를 다시 치면 같은 설정(모델·seed·lr·rank·데이터)으로 돌다 만 실험을 찾아 그 에포크 다음부터 이어 돈다. 처음부터 새로 하려면 `--new`. v1.4.8 까지 돌린 실험은 이어 돌 수 없다(체크포인트가 없음).

```bash
./run_train.sh                 # GPU 3·4번(nvidia-smi 번호 2,3)에서 하나씩 백그라운드 시작 (seed 0, 1). Qwen 서빙은 1·2번(0,1)
./run_train.sh --status        # 지금 GPU 사용률(평균 10% 아래면 경고), 에포크별 loss·val 정답률, 돌다 만 실험
./run_train.sh --new           # 이어 돌지 않고 새로
./run_train.sh --stop          # 끄기 (결과는 남음)
./run_train.sh --epochs 10 --lr 2e-4 --rank 32 --seed 1 --gpu 3 --model <이름|경로> --fg
./run_train.sh --dry-run       # 모델 없이 데이터 수·규칙 점수만
```

- 분할은 시나리오 단위(train 12·val 6·test 4 시나리오, 341·279·115줄): test 시나리오는 학습에 안 나온다.
- 규칙 점수: val 41.9%, test 47.8%. 학습 모델이 이걸 넘는지, D2 에서 위험 단계를 `go` 로 놓치지 않는지(`D2_missedRisky`)를 본다.
- 결과: `/group-volume/<사용자>/pi-vllm/train/<시각>/` 의 `summary.json`(결론), `log.jsonl`(에포크별), `pred_val_last.jsonl`·`pred_val_best.jsonl`·`pred_test_best.jsonl`(문항별 답 — 에포크마다 새 파일을 만들지 않음), `lora_best.pt`, `ckpt_last.pt`(이어 돌기용)·`run.json`(설정).
- torch·transformers 만 쓴다(peft 불필요). python 은 이미 깔린 환경(vllm venv, group-volume·user-volume·HOME·/opt 의 `.venv*`, conda)에서 torch·transformers 가 든 것을 자동으로 찾는다. 따로 적을 것 없음.
- 한계: 세트가 작고(D1 학습 28줄) 시나리오가 22개뿐이라 결과는 "되는지 안 되는지" 가늠용이다.

## H100 몇 장에 올리나 (자동)

가중치 크기로 정한다. H100 80GB 한 장에 가중치 약 60GB 까지 올리고 나머지(약 12GB)는 KV 캐시로 남긴다. 1·2·4·8 중 가장 작은 수.

| 가중치 | H100 | 예 |
|---|---|---|
| ~60GB | 1장 | 7B·8B·14B BF16, 27B FP8, Qwen4-35B-A3B FP8(약 55GB, KV 캐시 fp8) |
| ~120GB | 2장 | 27B·32B BF16, Qwen4-35B-A3B BF16(약 114GB: 본체 35B + n-gram 임베딩 + 다중 토큰 예측 모듈) |
| ~240GB | 4장 | 70B BF16 |
| ~480GB | 8장 | 120B 급 BF16, 235B MoE FP8 |

- 비어 있는 GPU(사용 메모리 2GB 미만)만 고른다. 다른 작업이 쓰는 GPU 는 건드리지 않는다.
- 장 수·번호를 직접 정하려면 `settings.env` 의 `TP=`, `GPUS=`.
- 글 길이는 모델 최대와 65536 중 작은 것. Qwen4 + 새 vllm 은 vLLM 공식 H100 레시피대로 `auto`(메모리에 맞춰 자동).
- **메모리 부족으로 꺼지면 스스로 다시 띄운다**: 빈 GPU 가 있으면 GPU 를 두 배로(2→4→8장), 없으면 설정을 낮춘다(추측 디코딩 끄기·KV fp8 → 글 길이 32768). 손으로 고칠 것 없음.

## 자동으로 정하는 것

- **모델 찾는 곳**: `/rdata/models`, `/group-volume/models`, `/group-volume/<사용자>/models`, `/group-volume/data/hf_home/hub`(HF 캐시 `models--Org--Name/snapshots/…` 도 `Name` 으로 찾음). 이름으로 줬는데 거기 없으면 `/group-volume`·`/rdata` 를 깊게 한 번 더 찾는다(1~2분, 찾은 경로를 알려 줌). 경로를 직접 줘도 된다. 영상 모델(`model_index.json`)은 뺀다.
- **vllm**: PATH, `~/.local/share/llm-envs/vllm-*`(vllm-setting 레포 `envs/install-engine.sh` 방식), group-volume·user-volume·HOME·/opt 의 `.venv*`(`.venv-vllm`, `.venv-cu126` 등)·conda 를 찾고, 없으면 깊게 한 번 더 찾아서 **버전이 가장 높은 것**. 따로 적을 것 없음. 이 묶음에는 vllm 이 없다(크기·CUDA 버전 때문). `settings.env` 의 `VLLM_BIN` 으로 고정 가능.
- **도구 호출 파서**(pi 가 파일 편집·명령 실행에 씀): 모델 이름으로 후보를 정하고, 그 vllm 이 아는 이름만 남겨 앞에서부터 띄운다. 뜨면 실제 도구 호출 요청을 한 번 보내 확인하고, 안 되면 끄고 다음 후보로 다시 띄운다.
  - Qwen4: `qwen4` → `qwen3_coder` → `hermes`. Qwen4 는 vLLM 이 8월부터 지원하던 구조를 그대로 쓰고(vLLM Qwen4 블로그), `qwen4` 파서는 Qwen4 전용 이미지에만 있다. 없으면 vllm-setting 레포의 Qwen3.8 설정(`qwen3_coder`)으로 띄운다. `--trust-remote-code` 를 붙인다.
  - Qwen3-Coder·Qwen3.5 이상: `qwen3_coder` → `hermes` / Qwen2.5·Qwen3: `hermes` / Llama 3: `llama3_json` / Mistral: `mistral` / Gemma 4: `gemma4` / 그 밖: `hermes`.
- **생각 파서**: Qwen4 → `qwen4`, 없으면 `qwen3`. Qwen3(-2507 Instruct·Coder 제외)·QwQ → `qwen3`, DeepSeek-R1 → `deepseek_r1`.
- **KV 캐시**: 한 장에 올라가는 가중치가 45GB 를 넘으면 `fp8`(vllm-setting 레포 H100 설정과 같은 이유). `KV_CACHE_DTYPE=` 로 고정 가능.
- **group-volume 밖에는 지워져도 되는 것만 쓴다**: 새 vllm 환경(`envs/`), 받은 커널 파일(`wheels/`), FlashInfer 컴파일 캐시(`flashinfer/`), 로그, pi 대화 기록, 학습 결과는 모두 `$STORE`(group-volume) 아래. 밖에 쓰는 것은 임시 소켓 폴더 `/tmp/pv-<사용자번호>` 뿐.
- **저장 위치**: 로그·캐시·pi 대화 기록은 `/group-volume/<사용자>/pi-vllm/` 아래(`logs/`, `runtime/<사용자>/<노드>/`, `pi-agent/`). 이 폴더(코드)에는 쓰지 않는다. 쓸 수 없으면 이 폴더의 `runtime/` 을 쓴다.
- **오프라인**: `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `VLLM_NO_USAGE_STATS=1`, `PI_OFFLINE=1`. 모델을 받으러 나가지 않는다.
- 서버는 `127.0.0.1` 에만 연다(같은 노드에서만 접속).

## 안 될 때

| 증상 | 할 일 |
|---|---|
| `이 노드의 vllm(…) 으로는 … 못 띄움` | 띄우기 전에 config 로 미리 확인한 결과. Qwen4(`qwen4_moe`)는 vLLM 0.36 이상(nightly)에만 있음 → 자동으로 `setup_vllm2.sh` 를 돌려 두 번째 vllm 을 설치하고 다시 띄움 |
| `Could not find nvcc and default cuda_home=…` | 새 vllm 의 FlashInfer 가 커널을 컴파일하려는데 노드에 CUDA 툴킷이 없음 → 미리 빌드된 커널 휠 3개(약 2GB)를 GitHub(flashinfer Releases)에서 직접 받아 설치하고 띄움(`flashinfer.ai` 가 403 으로 막힌 노드에서도 됨). GitHub 다운로드도 안 되면 화면에 나오는 3개 파일을 `$STORE/wheels/flashinfer-<버전>/` 에 올려 두고 다시 실행. 그래도 안 되면 pip 의 nvcc 로 `CUDA_HOME` 을 만들어 다시 띄움 |
| `vllm 을 못 찾음` | 노드 전체를 뒤져도 vllm 이 없다는 뜻. vllm 이 든 컨테이너/노드에서 실행 |
| `모델을 못 찾음` | 깊은 검색으로도 없음 → 경로로 직접: `./run_vllm.sh /경로/모델`, `./run_train.sh --model /경로/gemma-3-4b-it` |
| `비어 있는 GPU 가 모자람` | 다른 작업이 끝나길 기다리거나 `GPUS=` 로 직접 지정 |
| `vLLM 이 꺼짐` + 로그 | 원인을 함께 알려 줌: 모델 구조를 모르면 더 새 vllm(`VLLM_BIN`), 메모리 부족이면 자동으로 GPU 를 늘리거나 설정을 낮춰 다시 띄움 |
| `도구 호출이 확인되지 않음` | 후보 파서가 모두 실패. 대화는 되지만 pi 의 파일 편집·명령이 안 될 수 있음 → `TOOL_CALL_PARSER=` 로 다른 이름 지정 |
| pi 가 도구를 안 씀 | 그 모델이 도구 호출을 못 하거나 파서가 안 맞음 → `TOOL_CALL_PARSER` 바꿔 다시 띄우기 |

## 들어 있는 것

| 파일 | 하는 일 |
|---|---|
| `run_vllm.sh` | 모델 찾기·GPU 고르기·vLLM 띄우기·준비될 때까지 기다리기 |
| `pi` | 떠 있는 모델로 pi 실행(설정 `models.json` 을 자동으로 씀) |
| `status.sh` / `stop_vllm.sh` | 상태 보기 / 끄기 |
| `run_train.sh` / `train.py` | 학습 실험 시작·상태·끄기 / 학습·평가 코드 |
| `data/` | decision 세트(d1·d2·d3.jsonl)와 규칙 점수 |
| `settings.env` | 바꿀 값(비우면 자동) |
| `common.sh` | 위 스크립트가 같이 쓰는 경로·오프라인 설정 |
| `bin/pi/` | pi v1.10.0 linux-x64 단일 실행 파일(공식 릴리스, SHA256 확인함) |

설정 방식은 `vllm-setting` 레포(`targets/vllm-serve.sh`, `lib/preflight.sh`)와 클러스터 규약(fdmu `cluster_env.sh`, minimax-h3-video `scripts/up.sh` 의 빈 GPU 고르기)을 따랐다.

## vllm 두 개 쓰기
- 기존 vllm(예: `~/.local/bin/vllm` 0.19.1)은 그대로 둔다.
- Qwen4 처럼 기존 vllm 이 모르는 모델을 띄우면 `setup_vllm2.sh` 가 자동으로 돌아 새 vLLM(nightly)을 `$STORE/envs/vllm-new` 에 따로 설치한다(처음 한 번, 10~30분). 직접 먼저 해 둘 수도 있다: `./setup_vllm2.sh`
- 그 뒤 `run_vllm.sh` 는 모델마다 그 모델을 아는 vllm 중 버전이 높은 것을 고른다.
- 설치에는 노드에서 PyPI 와 wheels.vllm.ai 에 닿아야 한다. 막혀 있으면 `settings.env` 에 미러 주소(`PIP_INDEX_URL`, `VLLM2_INDEX`).

## 들어 있는 것의 출처
- pi: [pi coding agent](https://github.com/earendil-works/pi) v1.10.0 리눅스 x64 실행 파일(MIT). git 레포에는 넣지 않았다(118MB). 처음 `./pi` 할 때 pi 공식 배포처에서 받아 sha256 을 확인하고 `bin/pi/` 에 푼다. 노드에서 GitHub 에 못 닿으면 pi 가 들어 있는 zip 묶음을 쓴다.
- vLLM 은 들어 있지 않다. 노드에 있는 것을 쓰고, 필요하면 `setup_vllm2.sh` 가 새 버전을 따로 설치한다.
