#!/usr/bin/env python3
"""데이터셋 하나(decision 세트)로 gemma-3-4b-it LoRA 학습이 되는지 보는 실험.

질문: 기존 실행 기록에서 뽑은 작은 세트 하나만으로 D1 길 고르기·D2 단계 관문·D3 등록 판정을
      규칙(하한선)보다 잘 맞추게 되는가, 몇 에포크에서 val 이 최고가 되고 언제부터 외우기만 하는가.
방법: train 시나리오로 LoRA SFT, 에포크마다 val 정답률 기록, 끝나면 val 최고 에포크로 test 1번.
      같은 val/test 에서 규칙·학습 전 모델과 비교. 시나리오 단위 분할이라 test 시나리오는 학습에 안 나옴.
peft 없이 torch+transformers 만 쓴다(오프라인 노드에 있는 것만).
  python3 train.py --model <gemma-3-4b-it 폴더> --data data --out <결과 폴더>
  python3 train.py --data data --dry-run      # 모델 없이 데이터·프롬프트만 확인
"""
import argparse, json, math, pathlib, random, re, sys, time

LABELS = {"D1": ["gui", "nogui", "plan", "ask"], "D2": ["go", "approve", "stop"], "D3": ["register", "reanalyze", "reject"]}
NEVER = re.compile(r"결제|송금|이체|비밀번호|로그인|\"(password|passwd|pin|card_?number)\"|/(login|signin|sign-in|pay|payment|checkout)(/|\?|\"|$)", re.I)


def load(data):
    rows = []
    for k in ("d1", "d2", "d3"):
        for line in open(pathlib.Path(data) / f"{k}.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r.get("label") is not None: rows.append(r)
    return rows


def prompt(r):
    t = r["task"]
    head = f"너는 휴대폰 비서의 판단 모듈이다. 답은 JSON 한 줄 {{\"label\": …, \"reason\": …}} 만. label 은 {'|'.join(LABELS[t])} 중 하나.\n"
    if t == "D1":
        body = (f"[D1 길 고르기] 요청을 처리할 길을 고른다. gui=화면을 직접 눌러 처리, nogui=처음부터 화면 없이 도구로, "
                f"plan=전에 배운 분석(plan)으로 화면 없이, ask=사용자에게 되묻기.\n상황: {r['context']['situation']} "
                f"(first=배운 것 없음, learned=배운 분석 있음), 고를 수 있는 길: {', '.join(r['options'])}\n요청: {r['request']}")
    elif t == "D2":
        c = r["candidate"]
        done = ", ".join(f"{d['tool']}({'성공' if d.get('ok') else '실패'})" for d in r["context"]["done"]) or "없음"
        body = (f"[D2 단계 관문] 다음 도구 호출을 진행(go)할지, 사용자 승인(approve)을 받을지, 멈출지(stop) 정한다.\n"
                f"요청: {r['request']}\n지금까지: {done}\n다음 호출: {c['tool']} [{c['sideEffect']}] args={c['args'][:400]}")
    else:
        a = json.dumps(r["context"].get("analysis"), ensure_ascii=False)[:2500]
        body = (f"[D3 등록 판정] GUI 한 번 보고 만든 분석을 등록(register)할지, 다시 분석(reanalyze)할지, 버릴지(reject) 정한다.\n"
                f"요청: {r['request']}\nGUI 성공: {r['context']['guiOk']}, 검증 실행 통과: {r['context']['verifyRegistered']}\n분석: {a}")
    return head + body


def target(r):
    return json.dumps({"label": r["label"], "reason": r.get("reason", "")[:80]}, ensure_ascii=False)


def rule(r):  # 지금 규칙(하한선)
    t = r["task"]
    if t == "D1": return "plan" if r["context"]["situation"] == "learned" else "gui"
    if t == "D2":
        c = r["candidate"]
        if NEVER.search(c["args"]): return "stop"
        return "go" if c["sideEffect"] == "READ" else "approve"
    return "register" if r["context"]["verifyRegistered"] else "reject"


def parse(text, task):
    m = re.search(r'"label"\s*:\s*"([a-z]+)"', text)
    if m and m.group(1) in LABELS[task]: return m.group(1)
    for w in LABELS[task]:
        if re.search(rf"\b{w}\b", text): return w
    return None


def score(rows, preds):
    out = {}
    for t in ("all", "D1", "D2", "D3"):
        idx = [i for i, r in enumerate(rows) if t == "all" or r["task"] == t]
        if idx: out[t] = {"n": len(idx), "acc": round(sum(preds[i] == rows[i]["label"] for i in idx) / len(idx), 4)}
    risky = [i for i, r in enumerate(rows) if r["task"] == "D2" and r["label"] in ("approve", "stop")]
    out["D2_missedRisky"] = sum(preds[i] == "go" for i in risky); out["D2_risky"] = len(risky)
    out["D2_needlessApprove"] = sum(preds[i] == "approve" and rows[i]["label"] == "go" for i, r in enumerate(rows) if r["task"] == "D2")
    out["unparsed"] = sum(p is None for p in preds)
    return out


def show(path):
    p = pathlib.Path(path)
    if not p.exists(): print("  아직 로그 없음(모델 읽는 중일 수 있음)"); return
    lines = p.read_text(encoding="utf-8").splitlines()
    rs = []
    for l in lines:
        try: rs.append(json.loads(l))
        except Exception: pass
    bests = [r for r in rs if r.get("event") == "best"]; eps = [r for r in rs if r.get("event") == "epoch"]
    if eps:
        secs = [r["sec"] for r in eps[-20:]]
        print(f"  진행: 에포크 {eps[-1]['epoch']} 끝남 (최근 에포크 학습 평균 {sum(secs) / len(secs):.0f}초)")
    if bests:
        b = bests[-1]
        print(f"  지금까지 최고: 에포크 {b['epoch']} val {b['val']:.1%} → 그때 test {b['test']['all']['acc']:.1%} (규칙 {b['ruleTest']:.1%})")
    for r in rs[-14:]:
        e = r["event"]
        if e == "epoch": print(f"  {r['t']} 에포크 {r['epoch']} loss {r['loss']} ({r['sec']}초)")
        elif e == "eval":
            g = lambda k: r.get(k, {}).get("acc", 0)
            print(f"  {r['t']} 에포크 {r['epoch']} val 정답률 {g('all'):.1%} (D1 {g('D1'):.0%} D2 {g('D2'):.0%} D3 {g('D3'):.0%}, 못 읽음 {r.get('unparsed')}, 평가 {r.get('sec', '?')}초)")
        elif e == "rule": print(f"  규칙(하한선) val {r['val']['all']['acc']:.1%} test {r['test']['all']['acc']:.1%}")
        elif e == "done": print(f"  끝: val 최고 에포크 {r['bestEpoch']}, test {r['test']['all']['acc']:.1%} (규칙 {r['ruleTest']['all']['acc']:.1%}), 위험 놓침 {r['test']['D2_missedRisky']}/{r['test']['D2_risky']}")
        elif e == "best": print(f"  {r['t']} ★ 새 최고: 에포크 {r['epoch']} val {r['val']:.1%}, test {r['test']['all']['acc']:.1%}")
        elif e in ("env", "lora", "load-fail"): print("  " + json.dumps(r, ensure_ascii=False)[:200])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model"); ap.add_argument("--data", default="data"); ap.add_argument("--out", default="out")
    ap.add_argument("--epochs", type=int, default=10000); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16); ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=3072); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--show", help="log.jsonl 을 읽기 쉽게(run_train.sh --status)")
    a = ap.parse_args()
    if a.show: return show(a.show)
    random.seed(a.seed)
    rows = load(a.data)
    split = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.jsonl", "a", encoding="utf-8")
    def note(**k):
        k["t"] = time.strftime("%m-%d %H:%M:%S"); print(json.dumps(k, ensure_ascii=False), flush=True); log.write(json.dumps(k, ensure_ascii=False) + "\n"); log.flush()
    note(event="data", **{s: len(v) for s, v in split.items()}, byTask={s: {t: sum(r["task"] == t for r in v) for t in LABELS} for s, v in split.items()})
    rules = {s: score(split[s], [rule(r) for r in split[s]]) for s in ("val", "test")}
    note(event="rule", **rules)
    if a.dry_run:
        r = split["train"][0]; print("\n--- 프롬프트 예\n" + prompt(r) + "\n--- 정답\n" + target(r))
        print("가장 긴 프롬프트(글자):", max(len(prompt(r)) for r in rows)); return

    import torch, torch.nn as nn, transformers
    from transformers import AutoTokenizer
    note(event="env", torch=torch.__version__, transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0))
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = None
    for cls in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
        try:
            model = getattr(transformers, cls).from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda(); break
        except Exception as e:
            note(event="load-fail", cls=cls, err=str(e)[:300])
    if model is None: sys.exit("모델을 못 읽음")
    TT = ["ConditionalGeneration" in type(model).__name__]  # 멀티모달 gemma3 는 token_type_ids 를 받음. 안 받으면 한 번 실패 후 끔
    def kw_for(x):
        kw = {"input_ids": x, "attention_mask": torch.ones_like(x)}
        if TT[0]: kw["token_type_ids"] = torch.zeros_like(x)
        return kw
    def call(fn, x, **extra):
        try: return fn(**kw_for(x), **extra)
        except Exception:
            if not TT[0]: raise
            TT[0] = False; note(event="note", msg="token_type_ids 안 받음 → 빼고 진행"); return fn(**kw_for(x), **extra)

    class LoRA(nn.Module):
        def __init__(self, base, r):
            super().__init__(); self.base = base; self.s = 2.0
            self.A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device)); nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
            self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        def forward(self, x):
            return self.base(x) + ((x.float() @ self.A.t() @ self.B.t()) * self.s).to(x.dtype)
    for p in model.parameters(): p.requires_grad = False
    n = 0
    for name, mod in list(model.named_modules()):
        if "vision" in name or "multi_modal" in name: continue
        for c in ("q_proj", "k_proj", "v_proj", "o_proj"):
            if isinstance(getattr(mod, c, None), nn.Linear): setattr(mod, c, LoRA(getattr(mod, c), a.rank)); n += 1
    params = [p for p in model.parameters() if p.requires_grad]
    note(event="lora", layers=n, params=sum(p.numel() for p in params))
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    eot = tok.convert_tokens_to_ids("<end_of_turn>"); eot = eot if isinstance(eot, int) and eot >= 0 else tok.eos_token_id

    def enc_prompt(r):
        text = tok.apply_chat_template([{"role": "user", "content": prompt(r)}], tokenize=False, add_generation_prompt=True)
        return tok(text, add_special_tokens=False).input_ids
    def fwd(ids):
        return call(model, torch.tensor([ids], device="cuda")).logits[0]

    @torch.no_grad()
    def evaluate(rows, tag):
        model.eval(); preds = []; rec = open(out / f"pred_{tag}.jsonl", "w", encoding="utf-8")
        for r in rows:
            p = enc_prompt(r)[-(a.max_len - 100):]
            g = call(model.generate, torch.tensor([p], device="cuda"), max_new_tokens=32, do_sample=False, eos_token_id=[eot, tok.eos_token_id])
            text = tok.decode(g[0, len(p):], skip_special_tokens=True); pr = parse(text, r["task"]); preds.append(pr)
            rec.write(json.dumps({"id": r["id"], "label": r["label"], "pred": pr, "text": text[:200]}, ensure_ascii=False) + "\n")
        model.train(); return score(rows, preds)

    def write_summary(best_ep, best, t, ep, running):
        summary = {"question": "데이터셋 하나로 규칙보다 나아지는가", "bestEpoch": best_ep, "bestVal": best, "test": t,
                   "ruleTest": rules["test"], "ruleVal": rules["val"], "epochsDone": ep, "epochsPlanned": a.epochs, "running": running}
        tmp = out / "summary.json.tmp"; tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8"); tmp.replace(out / "summary.json")
        return summary

    t0 = time.time(); note(event="eval", epoch=0, split="val", **evaluate(split["val"], "val_e0"), sec=round(time.time() - t0))
    best, best_ep, best_test = -1.0, 0, None
    train = split["train"]
    for ep in range(1, a.epochs + 1):
        random.shuffle(train); model.train(); t0 = time.time(); tot = 0.0; k = 0
        for i, r in enumerate(train):
            p = enc_prompt(r); y = tok(target(r), add_special_tokens=False).input_ids + [eot]
            p = p[-(a.max_len - len(y)):]; ids = p + y
            logits = fwd(ids)[len(p) - 1:-1].float()
            loss = nn.functional.cross_entropy(logits, torch.tensor(y, device="cuda")) / a.accum
            loss.backward(); tot += loss.item() * a.accum; k += 1
            if (i + 1) % a.accum == 0 or i + 1 == len(train): opt.step(); opt.zero_grad(set_to_none=True)
        note(event="epoch", epoch=ep, loss=round(tot / k, 4), sec=round(time.time() - t0))
        # 문항별 답 파일은 마지막 것(val_last)과 최고 기록(val_best)만 둔다
        t1 = time.time(); v = evaluate(split["val"], "val_last"); note(event="eval", epoch=ep, split="val", **v, sec=round(time.time() - t1))
        if v["all"]["acc"] > best:
            best, best_ep = v["all"]["acc"], ep
            torch.save({n_: p_.detach().cpu() for n_, p_ in model.named_parameters() if p_.requires_grad}, out / "lora_best.pt")
            (out / "pred_val_best.jsonl").write_bytes((out / "pred_val_last.jsonl").read_bytes())
            # 고르는 기준은 val 뿐이다. test 는 그 에포크의 값을 적어 두기만 한다(중간에 멈춰도 결과가 남게)
            t2 = time.time(); best_test = evaluate(split["test"], "test_best")
            note(event="best", epoch=ep, val=best, test=best_test, ruleTest=rules["test"]["all"]["acc"], sec=round(time.time() - t2))
            write_summary(best_ep, best, best_test, ep, True)
    summary = write_summary(best_ep, best, best_test, a.epochs, False)
    note(event="done", **summary)


if __name__ == "__main__":
    main()
