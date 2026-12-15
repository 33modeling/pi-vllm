# 이 python(vllm 이 든 환경)이 모델 구조를 아는지: 가중치는 안 읽고 config 만 본다. 종료 0=앎, 3=모름
import sys, json, os
p = sys.argv[1]
mt = json.load(open(os.path.join(p, "config.json"))).get("model_type", "?")
ok = False
try:
    from transformers import AutoConfig
    AutoConfig.from_pretrained(p, trust_remote_code=False)
    ok = True
except Exception:
    try:
        from vllm.transformers_utils.config import _CONFIG_REGISTRY
        ok = mt in _CONFIG_REGISTRY
    except Exception:
        pass
print(mt)
sys.exit(0 if ok else 3)
