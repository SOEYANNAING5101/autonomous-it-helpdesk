import json
from datetime import datetime, timezone
from pathlib import Path
from config import CHAT_MODEL

LOG_PATH = Path("logs/turns.json")
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

PRICING = {
    "gpt-4o-mini":            {"in": 0.150, "out": 0.600},
    "gpt-6-luna":             {"in": 0.100, "out": 0.500},
    "text-embedding-3-small": {"in": 0.020, "out": 0.000},
}

_turn = {}
def reset_turn():
    _turn.clear()
    _turn.update(llm_calls=0, prompt_tokens=0, completion_tokens=0, cost_usd=0.0)
reset_turn()


def track(response, model=CHAT_MODEL):
    usage = getattr(response,"usage",None)
    if usage is not None:
        p = getattr(usage,'prompt_tokens',0) or 0
        c = getattr(usage,"completion_tokens",0) or 0
        rate = PRICING.get(model,PRICING["gpt-4o-mini"])
        _turn['prompt_tokens'] += p
        _turn['completion_tokens'] += c
        _turn['cost_usd'] += (p/1_000_000)*rate['in'] + (c/1_000_000)*rate['out']
        _turn["llm_calls"] += 1
    return response

def log_turn(**fields):
    record = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **fields,
        "llm_calls": _turn["llm_calls"],
        "prompt_tokens": _turn["prompt_tokens"],
        "completion_tokens": _turn["completion_tokens"],
        "cost_usd": round(_turn["cost_usd"], 6),
    }
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record