# 이 폴더에서 일하는 에이전트에게

> **작업 순서** · 이 문서와 [프로젝트 안내](./README.md)를 먼저 읽는다. 수정할 파일까지 경로를 따라 하위 지침을 확인하고, 기존 변경 사항과 이번 작업의 검증 범위를 구분한다.

- 실험 상태, 진행, 오류, 버그를 묻거나 지켜보라고 하면 먼저 `MONITOR.md` 를 끝까지 읽고 그대로 한다. 시작 명령은 `python3 monitor.py` 하나다.
- 답은 한국어로만 쓴다. 파일과 화면에서 읽은 숫자만 쓴다.
- 실험의 코드와 결과 폴더는 읽기만 한다. 시작, 다시 시작, 정지, 삭제, `git pull` 은 하지 않는다.

<!-- repo-navigation:begin -->
## 에이전트 작업 가이드 · pi-vllm

pi-vllm — 인터넷 끊긴 H100 노드에서 vLLM 서빙 + pi 에이전트 — group-volume 에 있는 모델을 vLLM 으로 GPU 에 올리고, pi 코딩 에이전트가 그 모델을 쓰게 하는 묶음.

- 위의 프로젝트별 규칙을 먼저 따른다. 아래 내용은 코드 탐색과 변경 검증을 위한 보충 지침이다.
- 작업 전 읽을 문서 · `README.md`.

### 변경 지점 찾기

- 학습 — `train.py` · `evaluate`, `load`, `score`, `save_ckpt` · `argparse`, `torch`, `json.dump`
- `model_ok.py`
- 학습 — `run_train.sh` · `tstates`, `gpu_line`, `resumable`
- `common.sh` · `red`, `green`, `info`, `disp_name` · `torch`
- `status.sh`
- `monitor.py` · `run`, `running_tasks`, `parse_status`, `saved_questions` · `subprocess`, `argparse`, `json.dump`
- `run_vllm.sh` · `parser_names`, `need_tp`, `print_list`, `filter_known`
- `stop_vllm.sh`
- 작성 당시 변경 이력에서 함께 살펴볼 파일 · `MONITOR.md`, `monitor.py`. 작업 시점에는 `git log -5 --oneline -- .`에서 범위를 다시 확인한다.

### 작업 순서와 회귀 기준

- `train.py`의 `main` 본문에서 `load`, `run_key`, `show`, `data_sig` 호출을 확인한다. 반환 형식이나 예외 처리를 바꾸면 이 호출부의 분기도 검토한다.
- `monitor.py`의 `judge` 본문에서 `run`, `parse_status`, `finished_tasks`, `running_tasks` 호출을 확인한다. 반환 형식이나 예외 처리를 바꾸면 이 호출부의 분기도 검토한다.
- 작은 고정 입력으로 전처리 전후 표본 수, 분할 키, 텐서 모양과 누락 처리부터 확인한다. 지표 변경은 수작업으로 계산 가능한 예에서 분모와 집계 순서를 대조한다.
- 기준군과 변경군의 시드·설정·데이터 버전·평가 예산을 맞춘다. 기존 산출물을 덮지 않는다. 짧은 로컬 검증으로 전체 실험 결과를 추론하지 않고 유료 자원이나 장시간 학습을 시작하지 않는다.
- `train.py` · 저장 직전 실패를 가정해 원본 보존 여부를 확인한다. 새 결과를 다시 읽어 키와 항목 수를 대조한다.
- `train.py` · 장치와 자료형, 배치 축을 명시하고 작은 고정 예제에서 수치 허용 오차를 정한다.

### 검증과 인계

- 빠른 구문 검사 · `python3 -m py_compile train.py`, `python3 -m py_compile model_ok.py`. 파싱 성공만으로 동작을 판정하지 않는다.
- 변경 전후의 같은 입력으로 결과를 비교한다. 자동 검사가 확인되지 않은 동작은 재현 순서·기대값·실제값을 기록한다.
- 작업 전후 `git status --short`로 기존 변경을 구분한다. `git diff --cached --check`와 `git diff --cached --stat`으로 커밋 범위를 확인한다. 실행한 검사와 미실행 사유를 구분하고 인증값과 개인 자료는 제외한다.
<!-- repo-navigation:end -->
