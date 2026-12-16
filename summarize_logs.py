import json
import statistics
from collections import Counter
from pathlib import Path

LOG = Path("logs/turns.jsonl")
rows = [json.loads(l) for l in LOG.read_text(encoding="utf-8").splitlines() if l.strip()]

if not rows:
    raise SystemExit("No turns logged yet — run app.py first.")

lat   = [r["latency_ms"] for r in rows]
cost  = [r["cost_usd"] for r in rows]
calls = [r["llm_calls"] for r in rows]
toks  = [r["prompt_tokens"] + r["completion_tokens"] for r in rows]

p95_idx = max(0, min(len(lat) - 1, round(0.95 * len(lat)) - 1))

print(f"Turns logged     : {len(rows)}")
print(f"Latency median   : {statistics.median(lat):,.0f} ms")
print(f"Latency p95      : {sorted(lat)[p95_idx]:,.0f} ms")
print(f"LLM calls / turn : {statistics.mean(calls):.1f}")
print(f"Tokens / turn    : {statistics.mean(toks):,.0f}")
print(f"Cost / turn      : ${statistics.mean(cost):.5f}")
print(f"Total cost       : ${sum(cost):.4f}")

print("\nBy route:")
for route, n in Counter(r.get("route") for r in rows).most_common():
    sub = [r for r in rows if r.get("route") == route]
    print(f"  {str(route):<14} {n:>3} turns | "
          f"{statistics.median(r['latency_ms'] for r in sub):>6,.0f} ms | "
          f"${statistics.mean(r['cost_usd'] for r in sub):.5f}/turn")

print("\nBy outcome:")
for outcome, n in Counter(r.get("outcome") for r in rows).most_common():
    print(f"  {str(outcome):<22} {n}")