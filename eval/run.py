import json
from datetime import datetime

from config import CHAT_MODEL
from eval.cases import TEST_CASES
from eval.judge import judge_model
from eval.routing import score_routing
from eval.search import score_search
from eval.answers import score_answers

def run_scorecard(label):
    row = {
        "time":datetime.now().isoformat(timespec='minutes'),
        "label":label,
        "model":CHAT_MODEL,
        "judge":judge_model,
        "questions":len(TEST_CASES),
        **score_routing(),
        **score_search(),
        **score_answers()
    }
    with open ("eval/results.json",'a',encoding='utf-8')as f:
        f.write(json.dumps(row)+"\n")
    print("\nSCOREBOARD")
    for name, value in row.items():
        if isinstance(value,float):
            print(f"{name:19}: {value:.0%}")
        elif isinstance(value,list):
            print(f"{name:19}: {len(value)}")
        else:
            print(f"{name:19}: {value}")
    
if __name__ == '__main__':
    run_scorecard("no query expansion, top_k 8, router fix")