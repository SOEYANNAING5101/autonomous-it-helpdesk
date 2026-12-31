import re
import asyncio

from eval.cases import TEST_CASES
from eval.judge import grade_answer
from eval.ragas_score import score_ragas
from retrieval.hybrid_searcher import retrieve_documents
from agent.helpdesk_agent import generate_response

def score_answers():
    questions = [c for c in TEST_CASES if c['route']=='question']
    grounded = answered = answerable_ok = 0
    fails =[]
    rows =[]
    n=len(questions)
    for i,case in enumerate(questions,1):
        print(f"\n{i}. {case['q']}")
        context = retrieve_documents(case['q'])
        retrieved = {int(n) for n in re.findall(r"Document: (\d+)", context or "")}
        missed = set(case.get('relevant_ids',[])) - retrieved
        if missed:
            print(f" Search Missed: {sorted(missed)}")
        output = generate_response(case['q'],context) if context else None
        if output is None:
            print(" No answer (counted as fail)")
            fails.append({"q": case["q"],"reason":"No answer"})
            continue
        grade = grade_answer(case['q'],context,output.answers)
        rows.append({
            "q": case["q"],
            "answer": output.answers,
            "context": context,
            "grounded": grade.grounded,
            "answers_question": grade.answers_question,
        })
        same = output.is_answerable == case['answerable']
        grounded += grade.grounded
        answered += grade.answers_question
        answerable_ok += same
        if not (grade.grounded and grade.answers_question and same):
            fails.append({
               "q": case["q"],
                "grounded": grade.grounded,
                "answer":output.answers,
                "answers_question": grade.answers_question,
                "answerable_ok": same,
                "reason": grade.reason, 
            })
    ragas = asyncio.run(score_ragas(rows))

    return {
        "grounded":grounded/n,
        "answers_question":answered/n,
        "answerable":answerable_ok/n,
        **ragas,
        "answer_fails":fails
    }


if __name__ == '__main__':
    result = score_answers()
    print(result)