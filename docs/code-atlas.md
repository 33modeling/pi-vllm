# pi-vllm · 코드와 운영 흐름

[README](../README.md) · [SVG](./code-atlas.svg) · [Git `33d07ca3d0`](https://github.com/33modeling/pi-vllm/tree/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8)

대상 파일 9개 중 9개를 선택했습니다. 실행 기록은 수집하지 않습니다. 경로와 줄 번호를 누르면 분석한 버전으로 이동합니다.

![pi-vllm · 소스에서 확인한 구조](./code-atlas.svg)

## 01 · 데이터가 드나드는 지점

각 단계에서 찾은 독립적인 코드 위치입니다. 같은 데이터가 모든 지점을 통과하는지는 호출부에서 확인하세요.

- **입력** · `read_text` [`train.py:121`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/train.py#L121) · `read_json` [`monitor.py:72`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/monitor.py#L72)
- **처리** · `json.loads` [`train.py:24`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/train.py#L24) · `json.loads` [`monitor.py:74`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/monitor.py#L74)
- **저장** · `write_text` [`train.py:187`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/train.py#L187) · `write_text` [`monitor.py:644`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/monitor.py#L644)
- **출력** · `print` [`train.py:131`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/train.py#L131) · `stdout` [`monitor.py:82`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/monitor.py#L82)

## 02 · 주요 호출 순서

[`train.py:159`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/train.py#L159) · `main` · 함수 호출식

1. [`ArgumentParser:160`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/train.py#L160)
2. [`add_argument:161`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/train.py#L161)
3. [`parse_args:172`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/train.py#L172)
4. [`show:173`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/train.py#L173)
5. [`load:174`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/train.py#L174)
6. [`run_key:175`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/train.py#L175)

소스에 나타난 순서입니다. 분기, 중첩 호출, 비동기 처리에 따라 실행 순서는 달라집니다.

## 03 · 변경 영향

파일 사이의 역참조를 찾지 못했습니다. 문자열로 조합하는 경로와 외부 소비자는 별도로 확인해야 합니다.

## 04 · 구성 요소와 경계

[구조도](./code-structure.svg)에서 모듈과 선언 위치를 확인할 수 있습니다.

- [`main:159`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/train.py#L159) → 호출식 [`load:20`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/train.py#L20) · 호출식 [`run_key:102`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/train.py#L102) · 호출식 [`data_sig:108`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/train.py#L108)
- [`render:568`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/monitor.py#L568) → 호출식 [`kst:63`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/monitor.py#L63) · 호출식 [`change:549`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/monitor.py#L549) · 호출식 [`ago:67`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/monitor.py#L67)
- [`evaluate:262`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/train.py#L262) → 호출식 [`micro:82`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/train.py#L82) · 호출식 [`gen_batch:254`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/train.py#L254) · 호출식 [`is_oom:209`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/train.py#L209)

## 05 · 다른 저장소와의 연결

검사한 코드·설정과 README에서 표시할 직접 참조를 찾지 못했습니다.

## 06 · 저장 구조와 관계

분석 범위에서 CREATE TABLE 선언을 찾지 못했습니다. 외부 DB나 ORM이 있을 수 있습니다.

- **저장** · `write_text` [`train.py:187`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/train.py#L187) · `write_text` [`monitor.py:644`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/monitor.py#L644)

## 07 · 빌드와 배포

인식한 빌드·배포 설정이 없습니다. [README](../README.md)에서 수동 절차를 확인하세요.

## 08 · 문서 갱신

소유자 PC의 갱신기가 기본 브랜치의 새 커밋을 확인하고 입력이 달라졌을 때 이 문서와 그림을 다시 만듭니다. 관리 영역을 직접 고치거나 브랜치가 바뀌면 자동 반영을 중단합니다.

## 09 · 테스트 근거

테스트 파일 후보 0개 · 테스트에서 직접 참조한 파일 0개. 이 수치는 실행 통과율이나 코드 커버리지를 나타내지 않습니다.

루트 또는 coverage 폴더에 사용할 수 있는 coverage-summary.json이 없어 줄 커버리지는 미확인입니다.

## 10 · 유지보수 점검

순환 참조 그룹 0개 · 1 KiB 이상 동일 파일 그룹 0개. 정적 참조와 Git 파일 내용을 기준으로 확인했습니다.

Python과 JS·TS의 이름 있는 함수 54개 중 80줄 초과 2개, 분기 지표 15 초과 7개입니다. 지표는 1에 조건식, 반복, 예외 분기와 논리식 등을 더한 검토용 수치입니다.

- 길이 · [`main:159`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/train.py#L159) (200) · [`judge:383`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/monitor.py#L383) (136) · [`render:568`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/monitor.py#L568) (41)
- 분기 지표 · [`judge:383`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/monitor.py#L383) (85) · [`main:159`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/train.py#L159) (50) · [`render:568`](https://github.com/33modeling/pi-vllm/blob/33d07ca3d0c8849049a5218fbb65fdc6c0d89fe8/monitor.py#L568) (20)
