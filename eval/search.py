import re

from eval.cases import TEST_CASES
from retrieval.hybrid_searcher import retrieve_documents

def score_search():
    cases = [c for c in TEST_CASES if c.get("relevant_ids")]
    recalls, precisions, fails = [],[],[]
    for case in cases:
        context = retrieve_documents(case['q']) or ""
        retrieved = {int(n) for n in re.findall(r"Document: (\d+)", context)}
        relevant = set(case['relevant_ids'])
        found = retrieved & relevant
        recalls.append(len(found)/len(relevant))
        precisions.append(len(found)/len(retrieved) if retrieved else 0)
        if found != relevant:
            fails.append({"q": case["q"], "missed": sorted(relevant - retrieved)})
    return{
        "recall": sum(recalls)/len(recalls),
        "precision": sum(precisions)/len(precisions),
        "search_fails":fails
    }

if __name__ == '__main__':
    result = score_search()
    print(f"\n Average recall: {result['recall']:.0%}")
    print(f"\n Average precision: {result['precision']:.0%}")
    for fail in result['search_fails']:
        print(f" Missed {fail['missed']} | {fail['q']}")