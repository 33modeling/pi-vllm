#!/usr/bin/env python3
"""세 실험(switch V9 · OPD · SFT-Diffusion)의 상태와 문제를 한 번에 점검한다. 읽는 법과 규칙: MONITOR.md

  python3 monitor.py            점검 결과를 화면에 출력
  python3 monitor.py --raw      각 저장소의 status 화면 전체도 함께 출력

실험에는 아무것도 하지 않는다. 각 저장소의 status 명령과 기록 파일을 읽기만 하고,
쓰는 곳은 자기 기록 폴더($STORE/monitor) 하나다. 표준 라이브러리만 쓴다.
저장소를 못 찾으면 OFFPOLICY_REPO, OPD_REPO, SDRL_REPO 로 체크아웃 경로를 준다.
"""
import argparse
import json
import os
import pwd
import re
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
GV = Path(os.environ.get("GROUP_VOLUME", "/group-volume"))
KST = timezone(timedelta(hours=9))
NOW = time.time()
H = 3600.0
STATUS_TIMEOUT = int(os.environ.get("MONITOR_STATUS_TIMEOUT", "300"))

STALL_HOURS = 6         # 실행 중인데 이 시간(또는 최근 최장 작업의 2배) 동안 끝난 작업이 없으면 문제
RESTART_NOTICE = 3      # 끝나지 않은 작업을 이만큼 다시 시작했으면 주의
SAME_ERROR = 3          # 같은 오류가 이만큼 모이면 공통 원인
SLOW_RATIO = 0.25       # 최근 6시간 완료 수가 그 전 24시간 평균의 이 비율 아래면 주의
DISK_STOP, DISK_LOW = 30, 200   # GB
BAD, WARN, OK, UNKNOWN = "문제", "주의", "정상", "확인 못 함"

REPOS = [
    {"key": "switch", "name": "switch V9 (offpolicy-misranking)", "env": "OFFPOLICY_REPO", "marker": "v9/run.sh",
     "status": ["sh", "v9/run.sh", "status"], "kind": "v9"},
    {"key": "opd", "name": "OPD (opd-multilingual)", "env": "OPD_REPO", "marker": "scripts/grid/run.sh",
     "status": ["bash", "scripts/grid/run.sh", "status"], "kind": "queue"},
    {"key": "sft", "name": "SFT-Diffusion (sft-diffusion-rl)", "env": "SDRL_REPO", "marker": "src/sdrl/status.py",
     "status": ["bash", "scripts/run.sh", "status"], "kind": "queue"},
]

# 오류 문구 → 분류. 위에서부터 처음 맞는 것. 어디까지나 추정이며 원인 확정은 사람이 한다.
ERROR_KINDS = [
    (r"No space left|Disk quota|only .* GB free", "디스크 부족(환경)"),
    (r"out of memory|OutOfMemory", "GPU 메모리 부족(같은 GPU 를 쓰는 다른 작업이 있는지 먼저 확인)"),
    (r"SIGSEGV|SIGKILL|SIGBUS|exit code 13[0-9]|ECC|Xid|NCCL|CUDA error|device-side", "노드·GPU 쪽(다른 노드에서도 나면 코드)"),
    (r"ConnectionError|ReadTimeout|Max retries|Temporary failure|HTTPError|LocalEntryNotFound|could not be fetched",
     "모델·네트워크 받기 실패(환경)"),
    (r"Stale file handle|Input/output error|Permission denied", "파일 시스템(환경)"),
    (r"ModuleNotFoundError|ImportError|No module named", "파이썬 환경 또는 코드 버전 불일치"),
    (r"\bnan\b|\binf\b|non-finite|not finite", "학습 값 이상(사람 확인 필요)"),
    (r"(Type|Key|Index|Value|Attribute|ZeroDivision|Assertion|NotImplemented|Name|Unbound|FileNotFound|Runtime)\w*Error",
     "코드 버그 의심"),
]


def kst(t, fmt="%m-%d %H:%M"):
    return datetime.fromtimestamp(t, KST).strftime(fmt)


def ago(seconds):
    m = max(0, int(seconds // 60))
    return f"{m}분" if m < 60 else f"{m / 60:.1f}시간"


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def run(cmd, cwd=None, timeout=20, env=None):
    """(종료 코드, 출력). 시간이 넘으면 자식 프로세스까지 끝내고 124."""
    try:
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, start_new_session=True)
    except OSError as exc:
        return 127, str(exc)
    try:
        out, _ = p.communicate(timeout=timeout)
        return p.returncode, out.decode(errors="replace")
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass
        out, _ = p.communicate()
        return 124, out.decode(errors="replace") + f"\n{timeout}초 안에 끝나지 않음"


# ------------------------------------------------------------------ 경로
def user_dirs():
    """group-volume 의 사용자 폴더 후보."""
    out = []
    try:
        rel = HERE.relative_to(GV.resolve())
        out.append(GV / rel.parts[0])
    except (ValueError, IndexError):
        pass
    for name in (os.environ.get("OM_USER"), os.environ.get("OPD_USER"), pwd.getpwuid(os.getuid()).pw_name, "minsoo3.kim"):
        if name:
            out.append(GV / name)
    seen = []
    for d in out:
        if d.is_dir() and d not in seen:
            seen.append(d)
    return seen


def first_dir(env, name):
    if os.environ.get(env):
        return Path(os.environ[env])
    for d in user_dirs():
        if (d / name).is_dir():
            return d / name
    return None


def works():
    v9 = first_dir("OM_WORK", "offpolicy-misranking")
    opd = first_dir("OPD_WORK", "opd-grid")
    sft = first_dir("SDRL_WORK", "sft-diffusion-rl")
    return {"switch": (v9, v9 / "v9" if v9 else None), "opd": (opd, opd / "runs-grid" if opd else None),
            "sft": (sft, sft / "runs" if sft else None)}


SKIP_DIRS = {"runs", "runs-grid", "smoke-runs-grid", "hf", "hf_home", "logs", "node_modules", "v8", "pylib", "assets",
             "runtime", "envs", "models", "wheels", "cache", "__pycache__", "site-packages"}


def find_repos():
    """표시 파일로 체크아웃을 찾는다. 여러 개면 커밋이 가장 새로운 것을 쓰고 나머지도 알려 준다."""
    found = {r["key"]: [] for r in REPOS}
    for r in REPOS:
        p = os.environ.get(r["env"])
        if p:
            found[r["key"]] = [Path(p)]
    roots = [HERE.parent, Path.home(), Path("/user-volume")] + user_dirs()
    seen, stack = set(), [(d, 0) for d in roots if d.is_dir()]
    while stack:
        d, depth = stack.pop()
        try:
            real = d.resolve()
            if real in seen:
                continue
            seen.add(real)
            for r in REPOS:
                if (d / r["marker"]).is_file() and not os.environ.get(r["env"]):
                    found[r["key"]].append(real)
            if depth < 3:
                for c in os.scandir(d):
                    if c.is_dir() and c.name not in SKIP_DIRS and not c.name.startswith("."):
                        stack.append((Path(c.path), depth + 1))
        except OSError:
            continue

    def commit_time(p):
        rc, out = run(["git", "log", "-1", "--format=%ct"], cwd=p)
        return int(out.strip()) if rc == 0 and out.strip().isdigit() else 0
    return {k: sorted(v, key=commit_time, reverse=True) for k, v in found.items()}


# ------------------------------------------------------------------ status 화면
BOX = re.compile(r"LEFT ([\d,]+) of ([\d,]+)\s+RUNNING ([\d,]+)(?: \+ ([\d,]+) preparation tasks)?\s+DONE ([\d,]+)\s+"
                 r"FAILED ([\d,]+)\s+WAITING ([\d,]+)")
PREP = re.compile(r"^preparation .*?: ([\d,]+) of ([\d,]+) done")
NODES = re.compile(r"^\s*nodes (\d+) working")


def parse_status(text):
    """status 의 기본 화면에서 숫자와 눈여겨볼 줄을 뽑는다. 상자 줄이 없으면 box 는 None."""
    lines = [re.sub(r"\x1b\[[0-9;]*m", "", x).rstrip() for x in text.splitlines()]
    s = {"box": None, "prep": None, "nodes": None, "attention": [], "title": "", "lines": lines, "extra": [], "nodes_line": ""}
    num = lambda x: int(x.replace(",", "")) if x else 0   # noqa: E731
    inside = False
    for x in lines:
        if " status · code " in x and not s["title"]:
            s["title"] = x.strip()
        m = BOX.search(x)
        if m:
            s["box"] = dict(zip(("left", "total", "running", "prep_running", "done", "failed", "waiting"), map(num, m.groups())))
        m = PREP.match(x.strip())
        if m:
            s["prep"] = (num(m.group(1)), num(m.group(2)))
        m = NODES.match(x)
        if m:
            s["nodes"], s["nodes_line"] = int(m.group(1)), x.strip()
        if x.strip().startswith("needs attention"):
            inside = True
            continue
        if inside:
            if not x.strip():
                inside = False
            else:
                s["attention"].append(x.strip())
        elif re.match(r"^(✗|idle \(|STOP REQUESTED)", x.strip()):
            s["extra"].append(x.strip())
        if "no node is working" in x or "no task found" in x or "ALL DONE" in x or re.match(r"^┃ finish", x):
            s["extra"].append(x.strip("┃ ").strip())
    return s


# ------------------------------------------------------------------ 기록 파일
def finished_tasks(kind, root):
    """(끝난 시각, 걸린 시간 h, 작업) 목록, 오래된 것부터."""
    rows = []
    if kind == "v9":
        for f in (root / ".state" / "done-times").glob("*.json"):
            d = read_json(f)
            if d and isinstance(d.get("at"), (int, float)):
                rows.append((d["at"], (d.get("seconds") or 0) / H, f"{d.get('stage')} {d.get('cohort')} {d.get('key') or ''}".strip()))
    else:
        for f in (root / "queue-logs").glob("*.jsonl"):
            try:
                text = f.read_text(errors="replace")
            except OSError:
                continue
            for line in text.splitlines():
                try:
                    d = json.loads(line)
                    t = datetime.strptime(d["finished"], "%Y-%m-%dT%H:%M:%S%z").timestamp()
                except (ValueError, KeyError, TypeError):
                    continue
                rows.append((t, float(d.get("hours") or 0), d.get("task", "?")))
    return sorted(rows)


def running_tasks(kind, root):
    """지금 잡혀 있는 작업: 이름, 노드, 시작 시각."""
    out = []
    if kind == "v9":
        for f in (root / ".state" / "running").glob("*.json"):
            d = read_json(f)
            beat = read_json(root / ".state" / "workers" / f"{d.get('host')}-{d.get('pid')}.json") if d else None
            if beat and NOW - beat.get("at", 0) < 300:
                out.append((f"{d.get('stage')} {d.get('cohort')} {d.get('key') or d.get('task_id')}", d.get("host"), d.get("started_at")))
    else:
        for f in (root / ".leases").glob("*/owner.json"):
            d = read_json(f)
            try:
                fresh = NOW - f.stat().st_mtime < 900
            except OSError:
                continue
            if d and fresh:
                out.append((d.get("task") or f.parent.name.replace("~", "/"), str(d.get("worker", "?")).split(":")[0],
                            d.get("started_epoch")))
    return out


def logs_to_read(kind, root, work):
    """지금 작업이 도는 노드의 작업 로그: (작업, 노드, 로그 전체 경로, 마지막 기록 시각), 오래 조용한 것부터."""
    out = []
    if kind == "v9":
        for f in (root / ".state" / "running").glob("*.json"):
            d = read_json(f)
            beat = read_json(root / ".state" / "workers" / f"{d.get('host')}-{d.get('pid')}.json") if d else None
            if beat and NOW - beat.get("at", 0) < 300 and d.get("log"):
                out.append((d.get("task_id") or f.stem, d.get("host"), Path(d["log"])))
    else:
        for task, host, _ in running_tasks(kind, root):
            files = sorted((work / "logs").glob(f"queue-{host}-gpu*.log"), key=lambda p: p.stat().st_mtime)
            hit = [p for p in files if f"start {task} (" in tail_text(p)]
            if hit or files:
                out.append((task, host, (hit or files)[-1]))
    rows = []
    for task, host, path in out:
        try:
            rows.append((task, host, str(path), path.stat().st_mtime))
        except OSError:
            rows.append((task, host, str(path), None))
    return sorted(rows, key=lambda x: x[3] or 0)


def tail_text(path, limit=1 << 20):
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            fh.seek(max(0, fh.tell() - limit))
            return fh.read().decode(errors="replace")
    except OSError:
        return ""


def worker_codes(kind, root):
    codes = {}
    if kind == "queue":
        for f in (root / ".workers").glob("*.json"):
            d = read_json(f)
            if d and d.get("code") and NOW - d.get("time", 0) < 300:
                codes.setdefault(d["code"], set()).add(d.get("host"))
    return codes


def saved_questions(root):
    """switch V9 평가가 저장한 줄(약 1시간마다, 코드 e717cb9 부터): (전체, 최근 1시간에 늘어난 파일이 있는지, 마지막 저장 시각)."""
    n, last = 0, None
    for f in root.glob("*/evaluations/partial/*/rank*.jsonl"):
        try:
            n += f.read_bytes().count(b"\n")
            last = max(last or 0, f.stat().st_mtime)
        except OSError:
            continue
    return n, last


def last_error_line(text):
    rows = [x.strip() for x in str(text or "").splitlines() if x.strip()]
    hit = [x for x in rows if re.match(r"^[\w.]*(Error|Exception|Interrupt)\b", x)]
    return (hit or rows or ["(오류 문구 없음)"])[-1][:300]


def error_place(text):
    """트레이스백의 마지막 저장소 안 위치."""
    places = re.findall(r'File "([^"]+)", line (\d+), in (\S+)', str(text or ""))
    own = [p for p in places if "site-packages" not in p[0] and "/lib/python" not in p[0]]
    return f"{own[-1][0]}:{own[-1][1]} ({own[-1][2]})" if own else None


def failures(kind, root, finished):
    """아직 끝나지 않은 작업의 실패 기록: 작업, 횟수, 멈춤 여부, 마지막 오류, 위치, 파일."""
    out = []
    if kind == "v9":
        done = {f.stem for f in (root / ".state" / "done-times").glob("*.json")}
        for f in (root / ".state" / "failures").glob("*.json"):
            d = read_json(f)
            if not d or not d.get("count") or f.stem in done:
                continue
            err = (d.get("errors") or [{}])[-1].get("error", "")
            out.append({"task": f.stem, "count": d["count"], "stopped": d["count"] >= 2 and len(d.get("auto_retries", [])) >= 3,
                        "error": last_error_line(err), "place": error_place(err), "file": str(f)})
    else:
        for f in (root / ".failures").glob("*.json"):
            d = read_json(f)
            if d and d.get("count"):
                out.append({"task": d.get("task", f.stem), "count": d["count"], "stopped": d["count"] >= 2,
                            "error": last_error_line(d.get("error")), "place": error_place(d.get("error")), "file": str(f)})
    return out


def signature(error):
    return re.sub(r"0x[0-9a-f]+|\d+(\.\d+)?|'[^']*'|\"[^\"]*\"|/\S+", "#", error)[:160]


def restarted(kind, root, work):
    """끝나지 않은 채 여러 번 시작한 작업 {작업: 횟수} (최근 72시간)."""
    counts = {}
    if kind == "v9":
        done = {f.stem for f in (root / ".state" / "done-times").glob("*.json")}
        for f in (root / ".state" / "starts").glob("*.jsonl"):
            if f.stem in done:
                continue
            try:
                rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
            except (OSError, ValueError):
                continue
            n = sum(1 for r in rows if NOW - r.get("at", 0) < 72 * H)
            if n >= RESTART_NOTICE:
                counts[f.stem] = n
        return counts
    for f in (work / "logs").glob("queue-*.log"):
        try:
            if NOW - f.stat().st_mtime > 72 * H:
                continue
            with open(f, "rb") as fh:
                fh.seek(max(0, f.stat().st_size - (4 << 20)))
                text = fh.read().decode(errors="replace")
        except OSError:
            continue
        for t in re.findall(r"\] start (\S+) \(", text):
            counts[t] = counts.get(t, 0) + 1
    base = root / ("sdrl" if (root / "sdrl").is_dir() else "grid")
    return {t: n for t, n in counts.items() if n >= RESTART_NOTICE and not (base / t / "COMPLETE.json").exists()}


# ------------------------------------------------------------------ 판정
def judge(spec, repo, work, root, prev):
    """한 실험의 점검 결과. findings: (등급, 규칙 번호, 문장, 근거, 할 일)."""
    r = {"key": spec["key"], "name": spec["name"], "findings": [], "repo": str(repo) if repo else None, "raw": "", "facts": []}
    add = lambda *a: r["findings"].append(a)   # noqa: E731
    st = None
    if repo is None:
        add(UNKNOWN, "U1", "이 노드에서 코드 폴더를 찾지 못함", spec["marker"], f"{spec['env']}=<코드 폴더> 를 앞에 붙여 다시 실행")
    else:
        env = dict(os.environ, NO_COLOR="1", TERM="dumb", PYTHONDONTWRITEBYTECODE="1")
        rc, text = run(spec["status"], cwd=repo, timeout=STATUS_TIMEOUT, env=env)
        r["raw"] = text
        st = parse_status(text)
        if not st["box"]:
            tail = [x for x in st["lines"] if x.strip()][-3:]
            add(UNKNOWN, "U2", f"status 화면을 읽지 못함(종료 코드 {rc})", " / ".join(tail) or "출력 없음",
                f"cd {repo} && {' '.join(spec['status'])} 를 직접 실행해 나온 문구를 보고")
            st = None
    if root is None or not root.is_dir():
        add(UNKNOWN, "U3", "결과 폴더를 찾지 못함", str(root or work or "(없음)"), "group-volume 이 이 노드에 붙어 있는지 보고")
        root = None

    box = st["box"] if st else None
    r["box"], r["prep"], r["nodes"] = box, st["prep"] if st else None, st["nodes"] if st else None
    if st:
        r["title"] = st["title"]
        r["box_line"] = next((x for x in st["lines"] if BOX.search(x)), "").strip("┃ ").strip()
        r["nodes_line"] = st["nodes_line"]
        r["extra"] = st["extra"]
        for x in st["extra"] + st["attention"]:
            if x.startswith("✗"):
                add(BAD, "P5", "status 가 스스로 숫자가 안 맞는다고 표시함", x, "그 줄을 그대로 보고. 숫자는 믿지 말 것")
        if any("STOP REQUESTED" in x for x in st["extra"]):
            add(WARN, "W6", "정지 요청이 걸려 있음", "STOP REQUESTED", "사람이 건 것인지 확인 요청. 파일을 지우지 말 것")
        if any("no task found" in x for x in st["extra"]):
            add(BAD, "P6", "작업 목록을 읽지 못함", "no task found", "그대로 보고")
        if box["left"] and (st["nodes"] == 0 or any("no node is working" in x for x in st["extra"])):
            add(BAD, "P1", f"남은 실험 {box['left']:,}개인데 일하는 노드가 없음", "no node is working", "노드에서 실행이 필요하다고 보고")

    r["recent"] = None
    if root:
        done = finished_tasks(spec["kind"], root)
        live = running_tasks(spec["kind"], root)
        n6 = sum(1 for d in done if NOW - d[0] <= 6 * H)
        n24 = sum(1 for d in done if NOW - d[0] <= 24 * H)
        before = sum(1 for d in done if 6 * H < NOW - d[0] <= 30 * H)
        r["recent"] = {"n6": n6, "n24": n24, "last": done[-1][0] if done else None, "live": len(live)}
        if done:
            r["facts"].append(f"끝난 작업(준비 작업 포함): 최근 6시간 {n6}개, 최근 24시간 {n24}개, 마지막 완료 "
                              f"{kst(done[-1][0])} KST({ago(NOW - done[-1][0])} 전)")
        r["logs"] = logs_to_read(spec["kind"], root, work)
        left = box["left"] if box else 1
        saving = False
        if spec["kind"] == "v9":
            n, last = saved_questions(root)
            r["saved"] = n
            saving = bool(last and NOW - last < H)
            r["facts"].append(f"평가가 저장한 문항 {n:,}개, 마지막 저장 {kst(last)} KST({ago(NOW - last)} 전)" if last else
                              "평가가 저장한 문항 없음: 이어하기 코드(06c3e2d)로 돈 평가가 아직 없음")
        if left and done and live:
            longest = max(d[1] for d in done[-50:])
            limit = max(STALL_HOURS, 2 * longest)
            idle = (NOW - done[-1][0]) / H
            oldest = max(((NOW - t) / H for _, _, t in live if isinstance(t, (int, float))), default=0)
            if idle > limit:
                names = ", ".join(f"{a} @{b}" for a, b, _ in live[:3])
                add(WARN if saving else BAD, "W9" if saving else "P2",
                    f"작업 {len(live)}개가 도는데 {idle:.1f}시간째 끝난 작업이 없음(최근 작업 최장 {longest:.1f}시간)"
                    + ("; 평가 문항은 저장되고 있음" if saving else ""),
                    f"도는 작업: {names}; 가장 오래된 시작 {oldest:.1f}시간 전",
                    "저장한 문항 수가 다음 점검에서 늘었는지 비교" if saving else
                    "노드가 작업보다 먼저 꺼져 처음부터 되풀이하는지, 로그가 멈췄는지 확인(MONITOR.md 4절 2번)")
            elif before >= 8 and n6 < SLOW_RATIO * before / 4:
                old_nodes = prev.get("nodes") if prev else None
                add(WARN, "W1", f"느려짐: 최근 6시간 {n6}개, 그 전 24시간은 6시간당 평균 {before / 4:.0f}개",
                    f"일하는 노드 {r['nodes']}" + (f"(하루 전 {old_nodes})" if old_nodes is not None else ""),
                    "노드가 줄었거나 긴 작업만 남았는지 확인해 보고. 고장으로 단정하지 말 것")
        for t, n in sorted(restarted(spec["kind"], root, work).items(), key=lambda x: -x[1])[:5]:
            add(WARN, "W2", f"끝나지 않고 {n}번 다시 시작한 작업", t, "작업 이름, 횟수, 노드를 보고. 진행이 쌓이는지 다음 점검에서 비교")

        fails = failures(spec["kind"], root, done) if not box or box["failed"] or (st and st["attention"]) else []
        groups = {}
        for f in fails:
            groups.setdefault(signature(f["error"]), []).append(f)
        shown = 0
        for rows in sorted(groups.values(), key=lambda g: (-sum(x["stopped"] for x in g), -len(g))):
            stopped = sum(x["stopped"] for x in rows)
            f = rows[0]
            kind = next((k for p, k in ERROR_KINDS if re.search(p, f["error"], re.I)), "분류 안 됨")
            level = BAD if stopped or len(rows) >= SAME_ERROR else WARN
            rule = "P3" if stopped else "P4" if len(rows) >= SAME_ERROR else "W3"
            what = (f"멈춘 작업 {stopped}개(실패 기록 {len(rows)}개)" if stopped else
                    f"같은 오류로 실패한 작업 {len(rows)}개" if rule == "P4" else f"실패했지만 스스로 다시 도는 작업 {len(rows)}개")
            add(level, rule, f"{what}: {f['error']}", f"추정 {kind}; 예: {f['task']}; 기록 {f['file']}"
                + (f"; 위치 {f['place']}" if f["place"] else ""),
                "원인을 찾아 보고(MONITOR.md 4절 1번). 다시 시작시키지 말 것" if level == BAD else "적어 두고 다음 점검에서 다시 확인")
            shown += 1
            if shown >= 5:
                break
        if st:
            for x in st["attention"]:
                if re.search(r"hung", x):
                    add(WARN, "W4", "30분 넘게 진행 기록이 없는 작업", x, "그 노드의 작업 로그 끝부분을 읽고 보고")
                elif not shown and re.search(r"STOPPED", x):
                    add(BAD, "P3", "멈춘 작업", x, "원인을 찾아 보고(MONITOR.md 4절 1번)")
        m = re.search(r"code (\w+)", r.get("title", ""))
        here = m.group(1) if m else None
        other = {c: h for c, h in worker_codes(spec["kind"], root).items() if here and not (c.startswith(here) or here.startswith(c))}
        if other:
            add(WARN, "W5", "다른 버전의 코드로 도는 노드가 있음(이 폴더는 " + here + ")",
                "; ".join(f"{c}: {', '.join(sorted(map(str, h)))[:120]}" for c, h in other.items()),
                "노드별 시작 시각과 커밋을 보고. 신규 승인 노드에서 적용 확인(MONITOR.md 2절)")
        try:
            free = shutil.disk_usage(work).free / 1e9
            r["facts"].append(f"디스크 여유 {free:,.0f} GB")
            if free < DISK_STOP:
                add(BAD, "P7", f"디스크 여유 {free:.0f} GB: 새 작업이 시작되지 않음", str(work), "바로 보고. 아무것도 지우지 말 것")
            elif free < DISK_LOW:
                add(WARN, "W7", f"디스크 여유 {free:.0f} GB", str(work), "보고. 아무것도 지우지 말 것")
        except OSError:
            pass
    if repo:
        rc1, local = run(["git", "rev-parse", "HEAD"], cwd=repo)
        rc2, remote = run(["git", "ls-remote", "origin", "HEAD"], cwd=repo, timeout=20,
                          env=dict(os.environ, GIT_TERMINAL_PROMPT="0"))
        if rc1 == 0 and rc2 == 0 and remote.split():
            if remote.split()[0] != local.strip():
                add(WARN, "W8", f"GitHub 에 다른 코드가 있음(이 폴더 {local[:7]}, GitHub {remote[:7]})", str(repo),
                    "코드 저장소에서 git pull --ff-only 후 신규 승인 노드의 시작 커밋 확인(MONITOR.md 2절)")
            else:
                r["facts"].append(f"코드 {local[:7]} = GitHub 최신")
        else:
            r["facts"].append(f"코드 {local[:7] if rc1 == 0 else '?'}, GitHub 비교 못 함")
    order = [BAD, UNKNOWN, WARN]
    r["findings"].sort(key=lambda f: order.index(f[0]))
    r["level"] = r["findings"][0][0] if r["findings"] else OK
    return r


# ------------------------------------------------------------------ 지난 점검과 비교
def store_dir():
    base = os.environ.get("STORE")
    cands = [Path(base)] if base else [d / "pi-vllm" for d in user_dirs()]
    for c in cands + [HERE / "runtime"]:
        try:
            d = c / "monitor"
            d.mkdir(parents=True, exist_ok=True)
            if os.access(d, os.W_OK):
                return d
        except OSError:
            continue
    return None


def load_history(path):
    rows = []
    try:
        for line in path.read_text().splitlines()[-2000:]:
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    except OSError:
        pass
    return rows


def change(key, r, rows):
    """직전 점검과 하루 전 점검 대비 완료 수 변화."""
    if not r.get("box"):
        return None
    parts = []
    last = next((x for x in reversed(rows) if x.get(key, {}).get("done") is not None), None)
    day = next((x for x in reversed(rows) if NOW - x["at"] >= 20 * H and x.get(key, {}).get("done") is not None), None)
    for x, word in ((last, "직전 점검"), (day, "하루 전")):
        if x and not (x is last and word == "하루 전"):
            y = x[key]
            t = f"{word}({ago(NOW - x['at'])} 전) 대비 실험 {r['box']['done'] - y['done']:+,}"
            if r.get("prep") and y.get("prep") is not None:
                t += f", 준비 {r['prep'][0] - y['prep']:+,}"
            if r.get("saved") is not None and y.get("saved") is not None:
                t += f", 저장한 문항 {r['saved'] - y['saved']:+,}"
            parts.append(t)
    return "; ".join(parts) or "비교할 이전 점검 없음"


def render(results, rows, others, where):
    out = [f"실험 점검 {kst(NOW, '%Y-%m-%d %H:%M')} KST", ""]
    out.append("한눈에")
    for r in results:
        b, p = r.get("box"), r.get("prep")
        text = f"  [{r['level']}] {r['name']}: "
        if b:
            text += f"실험 {b['done']:,}/{b['total']:,} ({100 * b['done'] / max(1, b['total']):.1f}%)"
            if p:
                text += f", 준비 작업 {p[0]:,}/{p[1]:,} ({100 * p[0] / max(1, p[1]):.1f}%)"
            text += f", 실행 {b['running']}" + (f"+준비 {b['prep_running']}" if b["prep_running"] else "")
            text += f", 실패 {b['failed']}, 노드 {r['nodes'] if r['nodes'] is not None else '?'}"
        else:
            text += "숫자 없음"
        out.append(text)
    for r in results:
        out += ["", f"== {r['name']} — {r['level']}"]
        if r.get("title"):
            out += [f"  {r['title']}", f"  {r['box_line']}"]
            out += [f"  {x}" for x in r["extra"][:4]]
            if r["nodes_line"]:
                out.append(f"  {r['nodes_line'][:200]}")
        c = change(r["key"], r, rows)
        if c:
            out.append(f"  변화: {c}")
        out += [f"  {x}" for x in r["facts"]]
        if not r["findings"]:
            out.append("  발견한 문제 없음")
        for level, rule, what, proof, todo in r["findings"]:
            out += [f"  [{level} {rule}] {what}", f"      근거: {proof}", f"      할 일: {todo}"]
        if r.get("logs"):
            out.append("  볼 로그(도는 작업, 오래 조용한 것부터):")
            for task, host, path, at in r["logs"][:3]:
                out.append(f"      {task} @{host}, 마지막 기록 " + (f"{ago(NOW - at)} 전" if at else "파일 없음"))
                out.append(f"      tail -n 80 {path}")
        if len(others.get(r["key"], [])) > 1:
            out.append(f"  코드 폴더가 여러 개: {others[r['key']][0]} 사용, 나머지 {', '.join(map(str, others[r['key']][1:4]))}")
        elif r["repo"]:
            out.append(f"  코드 폴더: {r['repo']}")
    out += ["", f"기록: {where}/history.jsonl, 이 화면: {where}/latest.txt" if where else "기록: 쓸 곳이 없어 저장하지 않음"]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description="세 실험의 상태와 문제를 한 번에 점검 (MONITOR.md)")
    ap.add_argument("--raw", action="store_true", help="각 저장소의 status 화면 전체도 출력")
    a = ap.parse_args()
    where = store_dir()
    rows = load_history(where / "history.jsonl") if where else []
    repos, w = find_repos(), works()
    day = next((x for x in reversed(rows) if NOW - x["at"] >= 20 * H), {})

    def one(spec):
        repo = repos[spec["key"]][0] if repos[spec["key"]] else None
        try:
            return judge(spec, repo, *w[spec["key"]], day.get(spec["key"]))
        except Exception as exc:   # noqa: BLE001  한 실험의 점검이 깨져도 나머지는 보여 준다
            return {"key": spec["key"], "name": spec["name"], "level": UNKNOWN, "repo": str(repo), "facts": [], "raw": "",
                    "findings": [(UNKNOWN, "U4", f"점검 프로그램 오류: {type(exc).__name__}: {exc}", "monitor.py",
                                  "이 줄을 보고하고 그 저장소의 status 를 직접 실행")]}
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(one, REPOS))
    text = render(results, rows, repos, where)
    if a.raw:
        text += "".join(f"\n\n######## {r['name']} status\n{r['raw'].rstrip()}" for r in results)
    print(text)
    if where:
        rec = {"at": NOW}
        for r in results:
            b = r.get("box") or {}
            rec[r["key"]] = {"level": r["level"], "done": b.get("done"), "total": b.get("total"), "running": b.get("running"),
                             "failed": b.get("failed"), "prep": r["prep"][0] if r.get("prep") else None, "nodes": r.get("nodes"), "saved": r.get("saved"),
                             "rules": [f[1] for f in r["findings"]]}
        try:
            with open(where / "history.jsonl", "a") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            (where / "latest.txt").write_text(text + "\n")
        except OSError as exc:
            print(f"기록을 쓰지 못함: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
