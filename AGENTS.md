# 이 폴더에서 일하는 에이전트에게


- 실험 상태, 진행, 오류, 버그를 묻거나 지켜보라고 하면 먼저 `MONITOR.md` 를 끝까지 읽고 그대로 한다. 시작 명령은 `python3 monitor.py` 하나다.
- 답은 한국어로만 쓴다. 파일과 화면에서 읽은 숫자만 쓴다.
- 실험의 코드와 결과 폴더는 읽기만 한다. 시작, 다시 시작, 정지, 삭제, `git pull` 은 하지 않는다.

<!-- repo-navigation:begin -->
# pi-vllm 작업 지침

pi-vllm — 인터넷 끊긴 H100 노드에서 vLLM 서빙 + pi 에이전트 — group-volume 에 있는 모델을 vLLM 으로 GPU 에 올리고, pi 코딩 에이전트가 그 모델을 쓰게 하는 묶음.

먼저 `README.md`를 읽는다. 더 필요하면 `docs/code-atlas.md`(데이터 흐름과 바꿀 때 영향받는 곳)를 본다. 고칠 파일이 있는 폴더에 `AGENTS.md`가 따로 있으면 그 규칙을 먼저 따른다.

## 명령

저장소 맨 위 폴더에서 실행한다.

```bash
python3 -m py_compile train.py
python3 -m py_compile model_ok.py
```

## 고치는 곳

- `train.py`: 학습
- `run_train.sh`: 학습
- `model_ok.py`
- `common.sh`
- `status.sh`
- `monitor.py`: 주요 함수 `run`, `running_tasks`, `parse_status`
- `run_vllm.sh`
- `stop_vllm.sh`

## 일하는 규칙

이 문서의 다른 절이나 하위 폴더의 규칙이 아래와 다르면 그 규칙을 따른다.

- 질문에는 답만 한다. 고치라는 말이 있을 때 고치고, 시킨 범위만 바꾼다.
- 시작할 때 `git status --short`를 본다. 내가 바꾸지 않은 변경은 그대로 두고, 내 파일만 골라 커밋한다.
- 파일 이름, 명령, 숫자는 기억이 아니라 파일을 열어 확인하고 쓴다. 확인하지 못한 것은 확인하지 못했다고 적는다.
- 비밀번호, 토큰, 개인 자료는 커밋과 출력에 넣지 않는다. 커밋 문구와 파일에 AI 도구 이름이나 서명을 넣지 않는다.

## 끝내는 기준

1. 바꾼 뒤 `python3 -m py_compile train.py`, `python3 -m py_compile model_ok.py` 중 바꾼 부분에 해당하는 것을 실행했고 모두 통과했다. 실패하면 출력 그대로 보고하고 원인을 고친다.
2. 커밋하고 push한 뒤 `git ls-remote origin HEAD`가 내 커밋과 같은지 확인했다.
3. 보고에 바뀐 점, 실행한 명령과 결과, 하지 못한 확인을 적었다.
<!-- repo-navigation:end -->

<!-- guide-maintenance:begin -->
## 작업 지침을 갱신할 때

- 입력 하나를 읽는 지점부터 결과가 만들어지는 곳까지 추적한다. 정상 입력과 빈 입력에서 출력 형식과 실패 처리가 바뀌지 않았는지 확인한다. (`train.py`, `README.md`)
- 원본이나 생성 경로가 바뀌면 이 문서의 해당 경로와 검증 방법을 갱신한다. 실행 명령은 작업 위치와 통과 기준을 함께 적고 배포 단계가 있으면 반영 대상까지 확인한다.
- 새 저장소를 만들면 그 코드와 설정을 조사해 첫 커밋에 루트 `AGENTS.md`를 포함한다. 목적, 편집 원본과 생성물, 검증한 명령과 통과 기준, 해당하는 배포 절차를 적고 첫 푸시 후 원격 파일을 확인한다.
<!-- guide-maintenance:end -->

<!-- local-model:begin -->
## 로컬 모델에 맡겨 볼 일

새 PC에서 Muse Glimmer 30B나 Qwen4-35B-A3B 같은 로컬 모델로 작업할 때 이 목록에서 고른다. 두 모델은 글과 이미지를 읽고 글만 쓴다. 이 저장소에서 돌려 본 기록은 아직 없으니(2026-12-29) 한 번에 한 가지만 맡기고, 위 규칙과 검사로 결과를 확인한다.

- `monitor.py`의 `parse_status`에 잘린 화면과 빈 출력을 넣는 시험 작성
- `run_vllm.sh`의 `need_tp`가 가중치 크기별로 고르는 GPU 수 점검
- `model_ok.py`에서 모델 설정 파일이 없거나 깨졌을 때의 종료 값과 안내문 보완
- `common.sh`의 모델 이름 찾기에서 이름이 겹칠 때의 처리 점검
- `README.md`의 GPU 나눠 쓰기 설명과 `settings.env`의 항목 대조
- `pi`를 로컬 모델 주소에 연결해 저장소 파일 읽기와 한 줄 수정 시험

로컬 모델만으로 안 되는 일:

- H100 노드에서 모델 실행과 메모리 확인
- GPU 학습과 결과 해석
- 진행 중인 작업의 시작·정지 판단
<!-- local-model:end -->
