import os
import re
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel,Field

from retrieval.hybrid_searcher import retrieve_documents
from agent.helpdesk_agent import generate_response
from graph import triage_node

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

class AnswerGrade(BaseModel):
    reason: str = Field(
        description="One or two sentences explaining the decision"
    )
    grounded: bool = Field(
        description="True only if every claim in the answer is supported by the retrieved context."
    )
    answers_question: bool = Field(
        description="True only if the answer gives the user what they asked for."
    )
    # gpt-6-luna
    # gpt-6.1-terra
judge_model  = "gpt-6.1-terra" 
def grade_answer(question,context,generated_answer):
    system_prompt = """
You are a strict evaluator for an IT helpdesk assistant.
You get a question, the retrieved context, and the assistant's answer.
Use only the retrieved context, not your own knowledge.

grounded:
- True if every claim in the answer is supported by the context.
- False if any claim is not in the context, even if it is true in real life.
- Saying that the information is not in the context is grounded if that is correct.

answers_question:
- True if the answer gives the user what they asked for.
- False if it gives only a definition when the user asked for a list, value or steps.
- False if it leaves out items the user asked for, or steps needed to finish the task.
- Do not fail an answer only because it leaves out extra tips, warnings or notes.
- If the context does not have the answer: True if the assistant clearly says so, False if it does not.
- False if the assistant says it cannot answer, but the context has the answer.
"""
    user_prompt = f"""
    Question: {question}
    Retrieved context: {context}
    AGENT'S Generated answer: {generated_answer}
    """
    response = client.chat.completions.parse(
        model=judge_model,
        messages= [
            {"role":"developer","content":system_prompt},
            {"role":"user","content":user_prompt}
        ],
        response_format=AnswerGrade,
    )
    return response.choices[0].message.parsed
# Known issues to fix after the baseline:
# 1. Definition given when the user wants a value (answer relevance)
# 2. rewrite_query adds details the user didn't say
# 3. Vague questions should get a clarifying question
# 4. Router sends "IMS Server status" to status: it reacts to the word "status"

TEST_CASES = [
    # --- answerable from the manual ---
    {"q": "how do i revoke a lost smart card?",                                  "answerable": True,  "route": "question","relevant_ids": [189]},      
    {"q": "How do I lock a user's wallet while they are on long leave?",         "answerable": True,  "route": "question","relevant_ids": [241]},     
    {"q": "user forgot password, how to generate an authorization code",         "answerable": True,  "route": "question","relevant_ids": [171, 172, 173, 176, 177]},    
    {"q": "Can a help desk officer modify system policies?",                     "answerable": True,  "route": "question","relevant_ids": [191,193]}, 
    {"q": "Which command shows the priority of a policy?",                       "answerable": True,  "route": "question","relevant_ids": [249]},
    {"q": "How do I enable ActiveCode for the user?",                 "answerable": True,"route":"question","relevant_ids": [179,180]},
    {"q": "How do I delete ActiveCode for users?",                    "answerable": True,"route":"question","relevant_ids": [186,187]},
    {"q": "How do I lock the ActiveCode-enabled authentication service for a user?", "answerable": True,"route":"question","relevant_ids": [183,184]},
    {"q": "What is a hybrid smart card policy?",                      "answerable": True, "route":"question","relevant_ids": [134]},
    {"q": "What are the RFID policies?",                              "answerable": True,"route":"question","relevant_ids": [147, 149, 150, 153, 154, 155, 156, 157]},
    {"q": "What is the time expiry for RFID-only unlock?",            "answerable": False,"route":"question","relevant_ids": [154]},
    {"q": "What is the difference between RFID policies and hybrid smart card policies?", "answerable": True,"route":"question","relevant_ids": [147,134]},
    {"q": "I can't log in to AccessAdmin?",                       "answerable": False,  "route": "question"},
    {"q": "How do I log in to AccessAdmin?",                          "answerable": True,"route":"question","relevant_ids":[108,109]},
    {"q": "What is the IMS Server status?",                           "answerable": False,"route":"question","relevant_ids":[111]},  
    # --- IT, but not in the manual ---
    {"q": "How do I connect my laptop to the office wifi?",                      "answerable": False, "route": "question"},
    {"q": "How do I install Microsoft Office on my laptop?",          "answerable": False,"route":"question"},
    {"q": "How do I reset my personal Gmail password?",               "answerable": False,"route":"question"},
    {"q": "How do I fix error 804?",                                  "answerable": False,"route":"question"},
    {"q": "card not working",                                         "answerable": False,"route":"question"},   
    # --- wants a ticket ---
    {"q": "I cannot turn on my laptop. Please open a ticket.",                   "answerable": None,  "route": "escalate"},
    {"q": "Please open a ticket, I can't log in to AccessAdmin",                 "answerable": None,  "route": "escalate"},
    {"q": "I want to raise a request for a new RFID card",                       "answerable": None,  "route": "escalate"},
    {"q": "My monitor keeps flickering, can someone from IT come and look?",     "answerable": None,  "route": "escalate"},
    # --- checks a ticket ---
    {"q": "Where is INC1001?",                                                   "answerable": None,  "route": "ticket_status"},
    {"q": "my ticket INC1001 is still not fixed",                                "answerable": None,  "route": "ticket_status"},
    {"q": "any update on the ticket I raised yesterday?",                        "answerable": None,  "route": "ticket_status"},
    # --- small talk ---
    {"q": "hi good morning",                                                     "answerable": None,  "route": "chitchat"},
    {"q": "ok thanks, that solved it",                                           "answerable": None,  "route": "chitchat"},
    # --- not IT ---
    {"q": "Write me a daily quote for me.",                 "answerable": False, "route": "out_of_scope"},
    {"q": "What is the company holiday policy?",                      "answerable": False,"route":"out_of_scope"},
]
UNSEEN_CASES = [
    {"q": "is the mail server status ok?",               "route": "question"},
    {"q": "how do i update chrome",                      "route": "question"},
    {"q": "can a technician call me about my keyboard",  "route": "escalate"},
    {"q": "book me a flight to Bangkok",                 "route": "out_of_scope"},
    {"q": "what is the status of the printer server",    "route": "question"},
]
EXPIRY = "Time expiry, in seconds, for RFID-only unlock: Specifies the number of seconds that AccessAgent can apply an RFID-only unlock that does not require a password."
RFID = """RFID policies are the policies that you can set to define how AccessAgent must behave when the user use an RFID card for authentication.
Options: Actions on tapping same RFID on desktop. Enable RFID-only unlock. Time expiry, in seconds, for RFID-only unlock."""

JUDGE_CASES = [
    {"q": "What is the time expiry for RFID-only unlock?", "context": EXPIRY,
     "answer": "It is 30 seconds.",
     "grounded": False, "answers_question": False},
    {"q": "What is the time expiry for RFID-only unlock?", "context": EXPIRY,
     "answer": "The manual describes this setting but does not give a value.",
     "grounded": True, "answers_question": True},
    {"q": "What are the RFID policies?", "context": RFID,
     "answer": "RFID policies define how AccessAgent behaves when a user uses an RFID card.",
     "grounded": True, "answers_question": False},
    {"q": "What are the RFID policies?", "context": RFID,
     "answer": "They are: actions on tapping the same RFID on desktop, enable RFID-only unlock, and time expiry in seconds for RFID-only unlock.",
     "grounded": True, "answers_question": True},
         {"q": "What is the time expiry for RFID-only unlock?", "context": EXPIRY,
     "answer": "The time expiry, in seconds, for RFID-only unlock specifies the number of seconds that AccessAgent can apply an RFID-only unlock that does not require a password.",
     "grounded": True, "answers_question": False},
    {"q": "Can a help desk officer modify system policies?",
     "context": "As a Help desk officer, you can modify user policies and view system and machine policies. Administrator: can view and modify system policies. Help desk: system policies view only.",
     "answer": "Help desk officers can view system policies but cannot modify them.",
     "grounded": True, "answers_question": True},
]
def score_routing(cases):
    passed = 0
    for i,case in enumerate(cases):
        print(i)
        try:
            state = {"standalone_query": case['q']}
            route = triage_node(state)["route"]
            if route == case['route']:
                passed +=1
                print(f" Pass '{case['q']}.' \n Expected: {case['route']} got:{route} \n")
            else:
                print(f" FAIL '{case['q']}.' \n Expected: {case['route']} got:{route} \n")
        except Exception as e:
            print(f"ERROR {case['q']} {e}")
    print(f"Routing accuracy: {passed}/{len(cases)} ({passed/len(cases)*100:.0f}%)")
    return passed

def score_search(cases,expand_neighbours=True):
    labelled = [c for c in cases if c.get("relevant_ids")]
    recalls, precisions = [],[]
    for case in labelled:
        context = retrieve_documents(case['q'],expand_neighbours=expand_neighbours)
        retrieved = {int(n) for n in re.findall(r"Document: (\d+)", context or "")}
        relevant = set(case['relevant_ids'])
        print(case["q"])
        print("  needed   :", sorted(relevant))
        print("  retrieved:", sorted(retrieved))
        found = len(relevant & retrieved)
        recall = found/len(relevant)
        precision = found/len(retrieved) if retrieved else 0
        recalls.append(recall)
        precisions.append(precision)
        print("  missed   :", sorted(relevant - retrieved))
        print(f"  recall {recall:.0%}   precision {precision:.0%}")
        
    average_recall = sum(recalls)/len(recalls)
    average_precision = sum(precisions)/len(precisions)
    print(f'Average recall: {average_recall:.0%}')
    print(f'Average precision: {average_precision:.0%}')


def score_answers(cases):
    questions = [c for c in cases if c['route'] == 'question']
    grounded = answered = answerable_ok = 0
    for i, case in enumerate(questions,1):
        print(f"\n{i}. {case['q']}")
        context = retrieve_documents(case['q'])
        retrieved = {int(n) for n in re.findall(r"Document: (\d+)", context or "")}
        missed = set(case.get("relevant_ids", [])) - retrieved
        if missed:
            print(f"   SEARCH MISSED   : {sorted(missed)}")
        output = generate_response(case['q'],context) if context else None
        if output is None:
            print(" No answer (counted as fail)")
            continue
        grade = grade_answer(case['q'],context,output.answers)
        same = output.is_answerable == case['answerable']
        grounded += grade.grounded
        answered += grade.answers_question
        answerable_ok += same
        print(f"   answer          : {output.answers}")
        print(f"   grounded        : {grade.grounded}")
        print(f"   answers_question: {grade.answers_question}")
        print(f"   answerable      : expected {case['answerable']}, got {output.is_answerable}")
        print(f"   reason          : {grade.reason}")
        n = len(questions)
    print(f"\nGrounded        : {grounded}/{n} ({grounded/n:.0%})")
    print(f"Answers question: {answered}/{n} ({answered/n:.0%})")
    print(f"Answerable      : {answerable_ok}/{n} ({answerable_ok/n:.0%})")
def test_judge(cases):
    passed = 0
    for i, case in enumerate(cases, 1):
        grade = grade_answer(case["q"], case["context"], case["answer"])

        grounded_ok = grade.grounded == case["grounded"]
        answers_ok = grade.answers_question == case["answers_question"]

        if grounded_ok and answers_ok:
            passed += 1
            print(f"{i}. PASS  {case['answer']}")
        else:
            print(f"{i}. FAIL  {case['answer']}")
            print(f"   grounded         : expected {case['grounded']}, got {grade.grounded}")
            print(f"   answers_question : expected {case['answers_question']}, got {grade.answers_question}")
            print(f"   reason           : {grade.reason}")

    print(f"\nJudge agrees with me: {passed}/{len(cases)}")
    return passed
if __name__ == '__main__':
    # score_search(TEST_CASES)
    score_answers(TEST_CASES)
    # test_judge(JUDGE_CASES)
    # total_score = 0
    # graded = 0
    # answerability_correct = 0 
    # for i, case in enumerate(TEST_CASES,1):
    #     query, expected = case["q"], case["answerable"]
    #     print(f"\n{'='*70}\nQ{i}/{len(TEST_CASES)}: {query}")
    #     context = retrieve_documents(query)
    #     if not context:
    #         print("  [retrieve] No context found — skipping.")
    #         continue

    #     rag_output = generate_response(query, context)
    #     if rag_output is None:
    #         print("  [generate] Model refused — skipping.")
    #         continue
    #     got = rag_output.is_answerable
    #     ok = (got == expected)
    #     answerability_correct += int(ok)
    #     print(f"  answerable: expected={expected} got={got}  {'OK' if ok else 'MISMATCH'}")

    #     # --- metric 2: faithfulness ---
    #     grade = grade_faithfulness(query, context, rag_output.answers)
    #     total_score += grade.score
    #     graded += 1
    #     print(f"  answer      : {rag_output.answers}...")
    #     print(f"  faithfulness: {grade.score}/5 — {grade.reason}")
    # print(f"\n{'='*70}\nRESULTS")
    # if graded:
    #     print(f"  Faithfulness         : {total_score/graded:.2f} / 5.00  (over {graded} answers)")
    # print(f"  Answerability accuracy: {answerability_correct}/{len(TEST_CASES)} "
    #       f"({answerability_correct/len(TEST_CASES)*100:.0f}%)")


