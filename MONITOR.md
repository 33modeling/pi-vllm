# 실험 세 개 점검 안내 (pi 에이전트용)

이 문서는 H100 노드에서 실험을 지켜보는 pi(Qwen4)가 읽는다. 이 문서와 아래 명령 하나로 상태와 문제를 함께 파악한다.

```bash
python3 monitor.py        # 이 폴더(pi-vllm)에서. 1~5분 걸릴 수 있다
```

점검 명령을 실행하고, 판정과 로그를 확인하고, 실험 코드 저장소를 갱신한 뒤 한국어로 보고한다.

운영자가 실행 중인 노드를 강제로 종료한다. 이후 새로 승인을 받은 별도 노드에서 작업을 시작한다. 저장 지점과 이어받기 기능이 있으면 신규 노드에서 진행을 이어간다. 기존 노드가 같은 이름으로 자동 재시작한다고 가정하지 않는다. 승인 대기나 노드 회수는 작업 코드 오류와 구분한다.

## 1. 지켜보는 실험

| 이름 | 코드 저장소 | 결과 폴더(`/group-volume/<계정>/` 아래) | 자세한 화면 |
|---|---|---|---|
| switch V9 | offpolicy-misranking | `offpolicy-misranking/v9` | `sh v9/run.sh status --full` |
| OPD | opd-multilingual | `opd-grid/runs-grid` | `bash scripts/grid/run.sh status --full` |
| SFT-Diffusion | sft-diffusion-rl | `sft-diffusion-rl/runs` | `bash scripts/run.sh status --full` |

자세한 화면은 그 저장소의 코드 폴더에서 실행한다. 코드 폴더는 점검 화면의 `코드 폴더:` 줄에 있다.
폴더를 못 찾으면(U1) 경로를 직접 준다: `OFFPOLICY_REPO=... OPD_REPO=... SDRL_REPO=... python3 monitor.py`

`--watch` 는 끝나지 않는 명령이므로 쓰지 않는다.

## 2. 한 번 점검하는 순서

1. `python3 monitor.py` 를 실행한다.
2. `한눈에` 세 줄에서 등급을 본다: `정상`, `주의`, `문제`, `확인 못 함`.
3. 아래 절차대로 실험 코드 저장소를 갱신한다.
4. `문제`, `확인 못 함`은 3절에서 판정 번호를 찾고 4절과 5절대로 근거를 모은다. `주의`는 해당 판정의 할 일을 처리한다.
5. 6절의 형식으로 보고한다. 모니터링을 계속하는 동안 다음 점검은 30분 뒤에 한다.

### 코드 갱신과 신규 노드 확인

1. 점검 화면의 `코드 폴더:`에서 실험별 저장소를 찾는다. 신규 노드가 별도 체크아웃을 사용하면 그 노드의 작업 시작 절차에서도 해당 체크아웃을 갱신한다.
2. 코드 저장소에서 `git status --short`와 `git rev-parse HEAD`를 확인한다. 로컬 변경이 있으면 보존하고 갱신을 건너뛴 이유를 보고한다. 갱신 가능한 체크아웃에서는 다음 명령을 실행한다.

   ```bash
   git -C "<코드 폴더>" pull --ff-only
   git -C "<코드 폴더>" rev-parse HEAD
   ```

3. 저장소별로 갱신 전후 커밋을 기록한다. 브랜치가 갈라졌거나 오프라인·인증·권한 오류가 나면 오류를 보고한다.
4. 신규 승인 노드가 작업을 시작하면 시작 로그의 노드 이름과 커밋을 갱신된 `HEAD`와 대조하고, 이어받은 체크포인트나 문항 수를 확인한다. 아직 승인 대기 중이면 승인 상태를, 노드가 시작했으나 커밋이 로그에 없으면 적용 여부 미확인을 보고한다.

숫자 읽는 법:

- `실험 A/B` 는 끝난 실험 수와 전체 수다. 실험 하나는 여러 작업으로 되어 있다.
- `준비 작업 A/B` 는 여러 실험이 함께 쓰는 작업이다(SFT-Diffusion 의 데이터 생성 등). 실험 수에는 들어가지 않는다.
- `끝난 작업` 은 준비 작업까지 센 실제 완료 기록이다. **진행 여부는 이 줄로 판단한다.**
- `실행`, `노드` 는 지금 잡혀 있다는 뜻이다. 이 숫자가 있어도 진행이 없을 수 있다. "노드가 살아 있으니 정상"이라고 쓰지 않는다.
- `finish` 는 예상 시각이다. 노드 수가 바뀌면 달라진다.

## 3. 판정 규칙

| 번호 | 등급 | 조건 | 뜻 |
|---|---|---|---|
| P1 | 문제 | 남은 실험이 있는데 일하는 노드가 0 | 신규 노드 승인 대기인지, 승인된 노드가 작업을 시작하지 못했는지 확인한다 |
| P2 | 문제 | 작업이 도는데 끝난 작업이 오래 없음(6시간과 최근 최장 작업의 2배 중 긴 쪽) | 헛돌고 있을 수 있다 |
| P3 | 문제 | 멈춘 작업(STOPPED)이 있음 | 사람이 원인을 고쳐야 다시 돈다 |
| P4 | 문제 | 같은 오류로 실패한 작업이 3개 이상 | 원인이 하나일 가능성이 크다 |
| P5 | 문제 | status 화면에 `✗` 줄 | 화면 숫자가 서로 안 맞는다 |
| P6 | 문제 | status 가 작업 목록을 못 읽음 | 설정이나 코드 문제 |
| P7 | 문제 | 디스크 여유 30 GB 미만 | 새 작업이 시작되지 않는다 |
| W1 | 주의 | 최근 6시간 완료 수가 그 전 평균의 1/4 미만 | 노드가 줄었거나 긴 작업만 남았다 |
| W2 | 주의 | 끝나지 않은 작업을 3번 이상 다시 시작 | 노드 회수·작업 오류를 구분하고 저장 진척을 확인한다 |
| W3 | 주의 | 실패했지만 스스로 다시 도는 작업 | 다음 점검에서 줄었는지 본다 |
| W4 | 주의 | 30분 넘게 진행 기록이 없는 작업(hung) | 긴 평가일 수도, 멈춘 것일 수도 있다 |
| W5 | 주의 | 노드마다 코드 버전이 다름 | 시작 시각과 커밋을 비교해 신규 노드에 갱신된 코드가 적용됐는지 확인한다 |
| W6 | 주의 | 정지 요청이 걸림 | 사람이 멈춘 것인지 확인한다 |
| W7 | 주의 | 디스크 여유 200 GB 미만 | 미리 알린다 |
| W8 | 주의 | GitHub 코드와 이 폴더의 코드가 다름 | 2절에 따라 코드 저장소를 갱신한다 |
| W9 | 주의 | P2 와 같지만 switch V9 평가의 저장 문항이 최근 1시간 안에 늘었음 | 노드가 자주 꺼져도 앞으로 나아간다 |
| U1~U4 | 확인 못 함 | 코드 폴더, status, 결과 폴더 중 하나를 못 읽음 | 실험이 정상인지 모른다. 정상이라고 쓰지 않는다 |

문제로 보지 않는 것:

- SFT-Diffusion 의 실험 수가 그대로인데 준비 작업이 늘고 있다. 실험은 준비가 끝난 뒤에 시작한다.
- `WAITING` 이 많다. 앞 작업이 끝나기를 기다린다.
- 운영자 회수 뒤 신규 승인 노드가 배정된다. 작업이 저장 지점부터 이어지는지는 별도로 확인한다.
- 실패한 작업이 스스로 다시 돌아 끝났다.

## 4. 원인 찾기

근거는 파일에서 읽은 것만 쓴다. 로그는 크므로 `tail -n 80` 이나 `grep -n` 으로 필요한 곳만 읽는다.

### 4절 1번. 실패한 작업 (P3, P4)

1. 점검 화면의 `기록` 파일을 연다: `python3 -m json.tool <파일> | tail -n 60`. 오류 문구와 위치(파일:줄)가 있다.
2. 오류가 `exit code 1` 뿐이면 그 노드의 작업 로그에서 첫 오류를 찾는다(아래 '어떤 로그를 보나').
   `grep -n "Traceback\|Error\|FAILED" <로그> | tail -n 20`
   여러 GPU 로 도는 작업은 먼저 죽은 쪽의 오류가 원인이고, 뒤따르는 SIGTERM 은 결과다.
3. 코드 폴더에서 그 줄을 읽는다(읽기만): `sed -n '80,100p' <코드 폴더>/<파일>`.
4. 아래에 맞춰 분류한다.

| 나타난 모습 | 분류 |
|---|---|
| 여러 노드에서 같은 파일, 같은 줄의 오류 | 코드 버그 의심 |
| 한 노드에서만 나고 다른 노드에서는 같은 작업이 끝남 | 그 노드의 GPU, 디스크 문제 |
| 모델 받기 실패, 연결 시간 초과 | 네트워크 |
| `No space left`, 할당량 초과 | 디스크 |
| `out of memory` | GPU 메모리. 같은 GPU 를 쓰는 다른 작업이 있는지 먼저 본다(`nvidia-smi`) |
| 위에 맞지 않음 | "원인 모름" |

코드 버그라고 쓰려면 세 가지가 모두 있어야 한다: 오류 문구 원문, 파일과 줄, 다른 노드나 다른 작업에서도 같다는 확인. 하나라도 없으면 "버그 의심, 확인 안 됨"이라고 쓴다.

### 4절 2번. 도는데 끝나지 않음 (P2, W2)

1. 도는 작업이 언제 시작했는지, 같은 작업을 몇 번 시작했는지 본다.
   - switch V9: `/group-volume/<계정>/offpolicy-misranking/v9/.state/starts/<작업>.jsonl` 의 줄 수와 노드 이름
   - OPD, SFT-Diffusion: `grep -h "start <작업> " <로그 폴더>/queue-*.log`
2. 운영자가 노드를 강제 종료한 시각과 신규 노드의 승인·작업 시작 시각을 확인한다. 회수 간격은 노드마다 다르다. 저장 주기와 이어받기 방식은 5절의 실험별 설명을 확인한다. 작업이 저장 주기보다 짧게 돌았는지, 저장 지점이 있는데도 처음부터 시작했는지 구분한다.
3. 로그 끝의 진행 숫자를 30분 간격으로 두 번 읽는다. 늘면 느린 것이고, 그대로면 멈춘 것이다.
4. switch V9 평가는 점검 화면의 `평가가 저장한 문항` 을 본다. 이 수가 늘면 다시 시작이 반복돼도 진행 중이다(W9). `저장한 문항 없음`이면 시작 로그의 커밋과 각 시도의 실행 시간을 확인한다. 코드가 오래됐으면 2절에 따라 갱신한다. 저장은 약 1시간마다 하므로 1시간 반 이상 간격으로 비교한다.
5. 다시 시작했을 때 앞의 진행에서 이어지는지(`resume`, 저장된 update, 저장된 문항 수) 로그에서 확인한다.

### 4절 3번. 일하는 노드가 없음 (P1)

마지막 완료 시각, 마지막으로 일한 노드, 그 노드 로그의 마지막 10줄을 읽는다. 운영자 회수 기록이나 승인 이력이 있으면 그 상태를 보고한다. 로그만 끊겼으면 원인은 미확인으로 적고, 오류가 있으면 4절 1번을 따른다.

### 4절 4번. 점검이 안 됨 (U1~U4, P5, P6)

점검 화면의 `할 일`에서 상태 확인 명령을 한 번 실행하고 결과를 보고한다. 코드 갱신은 2절 절차를 따른다.

### 어떤 로그를 보나

점검 화면의 `볼 로그` 에 지금 도는 작업의 로그 전체 경로와 `tail` 명령이 나온다. 그 줄을 그대로 실행한다.
`볼 로그` 가 없으면(도는 작업이 없거나 노드가 꺼짐) 아래 명령으로 가장 최근 로그를 연다. `<계정>` 은 점검 화면의 `기록:` 경로에 있는 이름이다.

| 실험 | 가장 최근 작업 로그 | 실패 기록 폴더 |
|---|---|---|
| switch V9 | `ls -t /group-volume/<계정>/offpolicy-misranking/v9/logs/worker-*.log \| head -3` | `/group-volume/<계정>/offpolicy-misranking/v9/.state/failures/` |
| OPD | `ls -t /group-volume/<계정>/opd-grid/logs/queue-*.log \| head -3` | `/group-volume/<계정>/opd-grid/runs-grid/.failures/` |
| SFT-Diffusion | `ls -t /group-volume/<계정>/sft-diffusion-rl/logs/queue-*.log \| head -3` | `/group-volume/<계정>/sft-diffusion-rl/runs/.failures/` |

로그의 각 줄이 무슨 뜻이고 어떤 오류가 어떤 원인인지는 5절에 코드별로 적혀 있다.

## 5. 코드별 분석 절차

공통 준비. `<계정>` 은 점검 화면의 `기록:` 경로에 있는 이름이다. 새 셸마다 다시 친다.

```bash
G=/group-volume/<계정>
```

분석은 항상 이 순서로 한다: **① 어떤 작업인가 → ② 몇 번 시작했나 → ③ 마지막 시도는 어떻게 끝났나 → ④ 진행이 쌓이나 → ⑤ 오류의 첫 원인은 어디인가 → ⑥ 다른 노드에서도 같은가**. 여섯 개의 답을 보고에 적는다. 못 한 것은 "확인 안 됨"이라고 적는다.

명령이 `그런 파일이 없음` 을 내도 고장은 아니다. 작업 종류마다 남기는 파일이 다르고(`latest.json` 은 학습, `partial.jsonl` 은 생성), 끝난 생성 작업은 `partial.jsonl` 을 지운다.

### 5-1. switch V9 (offpolicy-misranking)

**구조.** 노드 하나가 GPU 4장으로 작업 하나를 한다. 작업은 세 종류다: 학습(update 275 까지), 평가(문항마다 응답 생성 후 채점), 측정. 앞 단계부터 순서대로 잡는다. X20 은 다른 할 일이 없을 때 도는 뒤쪽 단계다.

```bash
V=$G/offpolicy-misranking/v9
# ① 지금 도는 작업, 노드, 로그 경로
tail -n +1 $V/.state/running/*.json
# ② 작업 하나를 시작한 기록 (시각, 노드). T 에 작업 이름을 넣는다
T=x20eval.56ae96a58c75
grep -h "task=$T" $V/logs/worker-*.log | sort
# ③ 마지막 시도의 로그와 그 로그가 멈춘 시각
L=$(ls -t $(grep -l "task=$T" $V/logs/worker-*.log) | head -1); echo $L; stat -c %y $L
grep -n "stage=\|FAILED\|INTERRUPTED\|busy on\|stopped by" $L | tail -n 15
# ④ 진행
grep -n "PROGRESS\|question .* of\|evaluation resumes\|resumes from saved update" $L | tail -n 10
wc -l $V/*/evaluations/partial/*/rank*.jsonl | tail -n 1
# ⑤ 실패 기록의 마지막 오류와 로그의 첫 오류
python3 -m json.tool $V/.state/failures/$T.json | tail -n 30
grep -n "Traceback\|Error" $L | head -n 10
# 단계 전체의 오류(작업을 만들지도 못한 경우)
tail -n 5 $V/.state/stage-failures.jsonl
```

로그 읽는 법:

| 로그 줄 | 뜻 | 다음에 볼 것 |
|---|---|---|
| `[v9] <시각> <노드> stage=x20 cohort=qwen_mbpp task=...` | 작업 시작 | 이 줄과 로그가 멈춘 시각의 차이가 그 시도의 길이다 |
| `model+LoRA ready; starting evaluate run` | 모델을 다 올림 | 이 줄이 없으면 올리는 중이거나 거기서 막힘 |
| `V9 child: evaluation saves its finished questions about once an hour` | 이어 하는 새 코드(`e717cb9` 이후) | `saves every finished question` 은 그 전 코드(`06c3e2d`)로, 이것도 이어 한다. 둘 다 없으면 옛 코드다 |
| `V9 child: long scoring and cache blocks save about once an hour` | 학습 안의 긴 구간도 이어 함(`e717cb9` 이후) | `V9 update resumes: rank 0 reuses N of M` 이 이어받은 양이다 |
| `V9 evaluation resumes: rank 0 reuses N of M` | 앞 시도의 N 문항을 이어받음 | N 이 시도마다 커지는지 |
| `PROGRESS ... records=N`, `question N of M` | 진행 숫자. 1분마다, 5문항마다 | 30분 간격으로 두 번 읽어 비교 |
| `resumes from saved update N` | 학습이 N 부터 이어짐 | N 이 시도마다 커지는지. 같으면 저장 전에 계속 죽는 것 |
| `INTERRUPTED`, `stopped by signal`, 종료 코드 75 | 밖에서 멈춤(노드 회수). **실패로 세지 않는다** | 실패 수가 0이어도 되풀이할 수 있다. ②의 줄 수를 본다 |
| `busy on another node or interrupted (resumable)` | 다른 노드가 하고 있거나 방금 중단됨 | 오류가 아니다 |
| `V8 CUDA out of memory on <문항>; freed cache, retrying once` | 메모리 부족을 한 번 스스로 넘김 | 뒤에 `FAILED` 가 없으면 정상 |
| `FAILED rc=<n>` | 진짜 실패 | 이 줄 **위쪽**의 첫 `Traceback` |
| 로그가 오류 없이 끊김 | 종료 원인 미확인 | 노드 회수 기록과 같은 작업의 다음 시작 줄 |

오류에서 원인으로:

| 오류 | 원인 | 판단과 보고 |
|---|---|---|
| `ZeroDivisionError` (X12, MATH) | 문항이 없는 평가 | 이미 고친 버그(`67d9ede`). 그 코드가 적용됐는지만 확인 |
| `measurement rows do not cover the candidate pool` | 측정 중간에 죽어 일부만 저장된 묶음을 끝난 것으로 봄 | 이미 고친 버그(`67d9ede`). 적용 뒤에도 나면 새 버그 |
| `config hash changed` | 도는 도중 설정이나 코드가 바뀜 | 사람 확인. 파일을 고치지 않는다 |
| `was evaluated with verifier ... refusing to reuse` | 노드의 채점 패키지 버전이 다름 | 노드 이름과 두 버전을 보고 |
| `snapshot holds update A, task expects B` | 저장된 모델과 작업이 안 맞음 | 작업 이름, 두 숫자를 보고 |
| `<이름> failed on rank(s) [..]` | 여러 GPU 중 그 번호에서 먼저 실패 | 그 rank 의 오류를 찾는다 |
| `exit code 139`, `SIGSEGV`, `SIGABRT` | 네이티브 오류로 프로세스가 죽음 | `.state/progress/<작업>/native-fault-rank-*.log` 를 읽고 첫 줄을 보고 |
| `SIGKILL` | 노드의 메모리 부족이나 강제 종료 | 같은 노드의 다른 작업도 죽었는지 |
| `SIGTERM` 만 있음 | 다른 rank 가 먼저 죽은 결과이거나 노드 회수 | 이것을 원인으로 적지 않는다 |

**X20 판단.** 응답 8개 평가의 측정값(15.5 GPU시간)으로 계산하면 Qwen MBPP X20(응답 32개)은 노드 하나에서 약 15시간이다. 8~10시간마다 꺼지면 평가 하나에 노드가 2~3번 필요하므로, 시작 횟수가 늘어나는 것만으로는 문제가 아니다. status 의 `continues` 줄에 저장된 문항 수가 나온다. 이렇게 가른다.

| `partial` 줄 수 | 시작 횟수 | 결론 |
|---|---|---|
| 늘어남 | 늘어남 | 노드는 자주 꺼지지만 진행 중 |
| 늘어남 | 그대로 | 정상, 오래 걸릴 뿐 |
| 파일 없음 | 늘어남 | 작업 시작 커밋과 저장 전 종료 여부를 확인. 옛 코드면 2절에 따라 갱신 |
| 파일은 있는데 2시간 넘게 그대로 | 늘어남 | 저장하기 전에 꺼짐(시도가 1시간보다 짧음). 시도의 길이와 모델 올리는 시간을 보고 |
| 파일은 있는데 2시간 넘게 그대로 | 그대로 | 멈춤 의심. `PROGRESS` 줄과 GPU 사용률(`nvidia-smi`, 그 노드에서만)을 보고 |

평가 하나의 남은 양은 `partial` 폴더 하나의 줄 수를 전체 문항 수(로그의 `of M` 을 rank 수만큼 곱한 값)와 비교한다.

### 5-2. OPD (opd-multilingual)

**구조.** GPU 하나나 둘이 작업 하나를 한다. 실험 하나 = 학습 + 평가 여러 개. 공용 준비 작업(`targets`, `handoff`, `start`, `select`)이 먼저 끝나야 실험이 시작한다. 작업 이름은 `방법/학생/교사/조건/언어나 과목/s시드` 이고 끝에 붙은 `/eval`, `/passk`, `/curve` 는 그 학습의 평가다.

```bash
O=$G/opd-grid; R=$O/runs-grid
# ① 지금 도는 작업과 노드
tail -n +1 $R/.leases/*/owner.json | grep '"task"\|"worker"\|"started"\|"beat"\|==>'
# ② 같은 작업을 시작한 횟수가 많은 순서
grep -h " start " $O/logs/queue-*.log | sed 's/.* start \([^ ]*\) .*/\1/' | sort | uniq -c | sort -rn | head
# ③ 작업 하나의 기록. T 에 작업 이름을 넣는다
T=opd/4b/14b/T-def/mgsm-ja/s97
grep -F "$T " $O/logs/queue-*.log | tail -n 20
# ④ 진행: 끝났으면 COMPLETE.json, 도는 중이면 progress.json, 학습의 저장 지점은 latest.json
ls -lt $R/grid/$T/ | head; cat $R/grid/$T/progress.json; cat $R/grid/$T/latest.json
# ⑤ 실패 기록 전체
ls $R/.failures/; python3 -c "import json,glob;[print(d['count'],d['task'],'|',d['worker'],'|',d['error'].strip().splitlines()[-1][:200]) for d in map(lambda f:json.load(open(f)),glob.glob('$R/.failures/*.json'))]"
# 최근 끝난 작업의 종류와 걸린 시간
cat $R/queue-logs/*.jsonl | python3 -c "import sys,json;r=sorted((json.loads(l) for l in sys.stdin if l.strip()),key=lambda d:d['finished'])[-20:];[print(d['finished'],round(d['hours'],2),d['block'],d['task']) for d in r]"
```

| 로그 줄 | 뜻 | 다음에 볼 것 |
|---|---|---|
| `start <작업> (train, 1 GPU, est 0.67h)` | 시작과 예상 시간 | 예상의 2배를 넘었는지 |
| `done  <작업> in 0.350h` | 끝남 | 없음 |
| `FAIL  <작업> (1/2): <오류>` | 1번째 실패. 다른 일을 먼저 하고 다시 한다 | 2/2 가 되면 멈춘다 |
| `WAIT  only N GB free` | 디스크 30 GB 미만이라 기다림. 실패 아님 | 바로 보고 |
| `WAIT  <작업>: ... is being downloaded` | 모델을 받는 중 | 2시간 넘으면 `logs/prefetch-<노드>.log` |
| `waiting: N task(s) running elsewhere` | 앞 작업을 기다림 | 정상 |
| `queue idle: N unfinished task(s); M STOPPED` | 멈춘 작업 때문에 더 할 일이 없음 | 멈춘 작업의 실패 기록 |
| `stopping this worker: N failures in a row` | 서로 다른 작업이 연달아 실패해 이 GPU 를 쉼 | 그 노드의 GPU 문제인지, 다른 노드도 같은지 |

| 오류 | 원인 | 판단과 보고 |
|---|---|---|
| `CPU tests failed`, `recording check failed twice` | 시작 전 점검에서 막힘. 그 노드는 작업을 하나도 안 한다 | `logs/cpu-tests-<노드>.log`, `logs/v6-ready-<노드>.log` 의 `FAILED` 줄 |
| `a model could not be fetched`, `download tries failed` | 모델 받기 실패 | 모델 이름, 노드 |
| `downloaded revision A differs from the pinned B` | 정해 둔 모델 버전과 다름 | 사람 확인 |
| `plan hash differs; refusing to resume` | 학습 도중 설정이나 코드가 바뀜 | 작업 이름과 코드 버전. 저장 파일을 지우지 않는다 |
| `sha256 differs from the recorded value` | 저장된 파일이 기록과 다름 | 사람 확인 |
| `lease taken over by another worker` | 노드가 15분 넘게 응답이 없어 다른 노드가 가져감 | 되풀이되면 노드나 파일 시스템 문제 |
| `is not complete` | 앞 작업의 결과가 없음 | 앞 작업의 상태 |
| `nonfinite gradient` | 학습 값 이상 | 시드와 조건을 보고. 원인을 단정하지 않는다 |

**느려졌을 때(W1)** 순서대로 가른다: 일하는 노드 수가 줄었나 → 남은 작업이 긴 종류인가(`최근 끝난 작업` 의 시간과 종류를 하루 전과 비교) → GPU 2장이 필요한 작업만 남았는데 그런 워커가 없나(status 에 `need 2 GPUs`) → 앞 작업을 기다리나(`--full` 의 `waiting for an earlier step`).

**중간 저장.** 학습은 16 step 마다, 평가와 교사 표본 생성은 약 1시간마다 `<이름>.partial.jsonl` 에 저장하고 이어 한다(`df79ca8` 이후). 이어받으면 로그에 `sampling continues: N of M responses were saved` 가 나온다. 생각 모드 평가(`+think`)는 예상이 최대 4.8시간이다. 시작이 3번을 넘는데 이 줄이 없으면 코드 버전과 저장 파일을 확인하고, 각 시도가 첫 저장까지 도달했는지 보고한다.

### 5-3. SFT-Diffusion (sft-diffusion-rl)

**구조.** GPU 하나가 작업 하나를 한다. 순서는 대략 이렇다: 생성 모델 학습(`gen-sft`) → 시험 생성과 판정(`pilot`) → 풀이 대량 생성(`gen/ar`, `gen/diffusion`, 1,990개) → 선택(`select`) → 학생 모델 SFT(`sft`) → RL(`grpo`) → 평가와 판정(`judge`, `track`). `select` 까지가 준비 작업이고, 실험 수는 RL 과 평가까지 끝나야 는다. 이름의 `v03/` ~ `v06/` 는 나중에 더한 실험이다.

```bash
S=$G/sft-diffusion-rl; R=$S/runs
# ① 지금 도는 작업과 노드
tail -n +1 $R/.leases/*/owner.json | grep '"task"\|"worker"\|"started"\|"beat"\|==>'
# ② 같은 작업을 시작한 횟수가 많은 순서
grep -h " start " $S/logs/queue-*.log | sed 's/.* start \([^ ]*\) .*/\1/' | sort | uniq -c | sort -rn | head
# ③ 작업 하나의 기록. T 에 작업 이름을 넣는다
T=gen/diffusion/math/g1/shard466
grep -F "$T " $S/logs/queue-*.log | tail -n 20
# ④ 진행. 생성 작업은 partial.jsonl 의 줄 수가 만든 풀이 수다
cat $R/sdrl/$T/progress.json; wc -l $R/sdrl/$T/partial.jsonl; cat $R/sdrl/$T/latest.json
# ⑤ 실패 기록 전체
python3 -c "import json,glob;[print(d['count'],d['task'],'|',d['worker'],'|',d['error'].strip().splitlines()[-1][:200]) for d in map(lambda f:json.load(open(f)),glob.glob('$R/.failures/*.json'))]"
# 종류별로 끝난 작업 수
cat $R/queue-logs/*.jsonl | python3 -c "import sys,json,collections;c=collections.Counter(json.loads(l)['block'] for l in sys.stdin if l.strip());[print(n,k) for k,n in c.most_common()]"
```

로그 줄은 OPD 와 같고 아래가 더 있다.

| 로그 줄 | 뜻 | 다음에 볼 것 |
|---|---|---|
| `LOST  <작업>: ...` | 다른 노드가 작업을 가져감. 실패 아님 | 되풀이되면 그 노드의 응답이 늦은 것 |
| `parked (no new tasks) until ...` | 이 워커에서 세 종류가 연달아 실패해 쉼 | 다른 워커도 같은 작업에서 실패했는지. 같으면 공통 원인(코드), 아니면 그 GPU |
| `a shared cause, not this GPU` | GPU 검사는 통과. 코드나 공용 파일 문제 | 실패 기록의 공통 오류 |
| `queue idle: ... STOPPED after repeated failures (N wait on them)` | 멈춘 작업 뒤에 N 개가 막힘 | 멈춘 작업 하나가 전체를 막는지 |

| 오류 | 원인 | 판단과 보고 |
|---|---|---|
| `sequence item N: expected str instance, NoneType found` | Dream 이 낸 토큰을 글자로 못 바꿈 | 이미 고친 버그(`7f82ee5`). 적용됐는지 확인 |
| `CUDA out of memory` (생성) | 묶음이 큼. 코드가 절반으로 줄여 다시 한다 | `7f82ee5` 이후에도 실패로 남으면 같은 GPU 를 쓰는 다른 프로세스가 있는지 |
| `<파일>: plan hash differs; refusing to resume` | 학습 도중 설정이 바뀜 | 사람 확인 |
| `policy hash mismatch` | 저장된 모델과 기록이 다름 | 사람 확인 |
| `processed.json sha256 ... differs`, `near_duplicates.json is missing` | 데이터 파일이 등록한 것과 다름 | 사람 확인. 다시 만들지 않는다 |
| `N selected ... solutions, expected K` | 고른 풀이 수가 모자람 | 문제 번호와 두 숫자 |

**"실험 수가 그대로"일 때.** 준비 작업 수를 하루 전과 비교한다. 늘면 정상이다. 준비가 멈췄으면 준비 단계 줄(`generation`, `selection`, `pilot`)에서 `STOPPED` 나 `error:` 가 있는 단계를 찾는다. `waits for <단계>` 는 기다리는 쪽이므로 그 앞 단계가 원인이다.
준비가 다 끝났는데 실험이 안 늘면 `pilot/decide` 와 `select` 의 `COMPLETE.json` 이 있는지, `sft` 와 `grpo` 작업이 시작됐는지 본다.

**중간 저장.** 생성은 약 1시간마다 `chunks.jsonl`, 블록이 끝나면 `partial.jsonl` 에, 평가는 약 1시간마다 `<이름>.partial.jsonl` 에, 학습은 25 step 마다 `latest.pt` 에, 판정은 `judgments.jsonl` 에 저장하고 이어 한다(생성과 평가는 `6c2c0ed` 이후). 이어받으면 로그에 `sampling continues: N ...` 이 나온다.

**되풀이한 실패의 전례(12-09~12-15).** 두 버그로 작업이 멈췄는데 노드가 시작할 때마다 실패 기록이 지워져 엿새 동안 같은 작업을 다시 했다. `a9ce5db` 에서 고쳤다. 같은 오류가 날짜를 바꿔 계속 나오면 횟수가 작아도 되풀이로 보고한다.

### 5-4. 분석 결과를 적는 예 (숫자와 이름은 지어낸 것)

```
분석 (switch V9, x20eval.56ae96a58c75)
① 작업: X20 qwen_mbpp 평가
② 시작: 31번, 노드 14곳 (worker 로그에서 셈)
③ 마지막 시도: n07, 20:47 시작, 로그는 22:10 에 오류 없이 끊김
④ 진행: partial 파일 없음. 새 코드의 줄(evaluation saves ...)도 없음
⑤ 첫 오류: 없음. 실패 기록도 없음
⑥ 다른 노드: 최근 시도 5번 모두 오류 없이 끊김
결론: 코드 오류가 아니라 노드가 먼저 꺼져 되풀이됨(확인됨). 옛 코드로 돌고 있음(확인됨).
조치: offpolicy-misranking에서 git pull --ff-only 실행. 다음 승인 노드의 시작 커밋 확인 필요.
```

## 6. 보고

바로 보고한다: 새로 생긴 `문제` 나 `확인 못 함`, `문제` 가 풀렸을 때, 실험이 모두 끝났을 때.
그 밖에는 30분마다 한 줄씩만 남긴다. 이미 보고한 문제는 다시 길게 쓰지 않고 `계속됨(첫 보고 시각)` 이라고 쓴다.

형식:

```
[점검 12-16 21:00 KST]
switch V9: 문제 | 실험 2,184/2,511 (87.0%) | 최근 6시간 완료 0 | 노드 7
OPD: 주의 | 실험 4,053/4,532 (89.4%) | 최근 6시간 완료 18 | 노드 16
SFT-Diffusion: 정상 | 실험 31/170, 준비 1,468/2,423 (60.6%) | 최근 6시간 완료 58 | 노드 4

문제 1 (switch V9, P2)
- 무엇: 작업 7개가 도는데 21시간째 끝난 작업이 없음
- 근거: x20eval.56ae96a58c75 를 여러 노드가 30번 시작. 끝난 OLMo 평가는 4.2시간, Qwen 평가 시간은 확인 안 됨. 파일: ...
- 분류: 노드가 먼저 꺼져 되풀이(확인됨)
- 코드 갱신 및 노드 상태: fast-forward 완료. 신규 승인 노드가 시작하면 커밋과 재개 지점 확인.
```

쓰는 규칙:

- 한국어로만 쓴다. 작업 이름, 오류 문구, 명령은 원문 그대로 둔다.
- 화면과 파일에서 읽은 숫자만 쓴다. 모르면 "확인 안 됨"이라고 쓴다.
- 확인한 사실과 추정을 나눠 쓴다. 추정에는 "추정"을 붙인다.
- 실험 결과의 좋고 나쁨은 판단하지 않는다. status 화면은 결과가 아니다.

## 7. 하지 않는 일

- 실험 시작, 다시 시작, 정지, 프로세스 종료(`kill`)
- `retry-failed`, `stop`, 인자 없는 `run.sh` 실행
- 2절의 코드 갱신 외에 코드·설정·결과 파일을 수정하거나 삭제하는 일. 잠금, 실패 기록, `STOP` 파일도 포함한다.
- 점검만 요청받은 상태에서 `git commit`, `git push`, `git checkout`
- 클러스터 밖으로 파일이나 내용 보내기

필요하다고 판단하면 보고의 `사람이 할 일` 에 적는다. 사람이 이 대화에서 직접 시킨 일은 그 저장소의 `AGENTS.md` 를 읽고 그 범위 안에서 한다.

## 8. 이미 아는 문제

| 모습 | 원인 | 상태 |
|---|---|---|
| switch V9 X20 qwen_mbpp 평가가 계속 돌기만 하고 끝나지 않음 (12-16) | 한 번에 약 15시간 걸리는데(측정 비용으로 계산) 노드는 8~10시간마다 꺼지고, 다시 시작하면 처음 문항부터 했다 | 코드 `e717cb9` 부터 약 1시간마다 저장하고 이어 한다. 코드 폴더에 `git pull` 을 받으면 그 뒤에 시작하는 평가부터 적용된다 |
| switch V9 X12 MATH 65개가 `ZeroDivisionError` 로 실패 | 해당 문항이 없는 평가를 0 으로 나눴다 | 코드 `67d9ede`, `c679f89` 에서 고침. 적용된 뒤에도 같은 오류가 나면 새 문제로 보고 |
| switch V9 X15 1개 멈춤 | 확인 안 됨 | 실패 기록의 오류 문구를 찾아 보고 |
| SFT-Diffusion 실험 수가 하루 가까이 그대로 | 준비 작업(데이터 생성)이 먼저 돈다 | 정상. 준비 작업 수로 판단 |
| OPD, SFT-Diffusion 평가와 Dream 생성이 노드가 꺼지면 처음부터 다시 함 (12-17) | 끝에서만 저장했다 | OPD `df79ca8`, SFT-Diffusion `6c2c0ed` 부터 약 1시간마다 저장하고 이어 한다 |
| OPD 완료 속도가 크게 떨어짐 (12-16) | 같은 시간에 노드가 24~36개에서 15~18개로 줄었다. 긴 작업만 남았는지는 확인 안 됨 | 완료가 이어지면 주의로만 둔다 |

코드가 적용됐는지는 각 코드 폴더에서 확인한다: switch V9 `git merge-base --is-ancestor e717cb9 HEAD && echo 적용됨`, OPD 는 `df79ca8`, SFT-Diffusion 은 `6c2c0ed` 로 바꿔 쓴다.
코드를 갱신해도 실행 중인 프로세스가 새 커밋으로 전환됐다고 판단하지 않는다. 새로 승인받은 노드가 실제로 읽는 코드와 시작 로그를 2절에 따라 확인한다.
