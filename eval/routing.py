from graph import triage_node
from eval.cases import TEST_CASES

def score_routing():
    fails = []
    for case in TEST_CASES:
        print(f"Case: {case['q']}")
        route = triage_node({"standalone_query": case["q"]})["route"]
        if route != case["route"]:
            fails.append({"q": case["q"], "expected": case["route"], "got": route})

    total = len(TEST_CASES)
    return {"routing": (total - len(fails)) / total, "routing_fails": fails}

if __name__ == "__main__":
    result = score_routing()
    print(f"\nRouting: {result['routing']:.0%} of {len(TEST_CASES)}")
    for fail in result["routing_fails"]:
        print(f"  FAIL {fail['q']} | expected {fail['expected']}, got {fail['got']}")