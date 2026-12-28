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

class FaithfulnessGrade(BaseModel):
    score: int = Field(
        description='A strict integer score from 1 to 5. % means completely faithful of the context, and 1 means complete hallucination.'
    )
    reason: str = Field(
        description="A one-sentence explanation to justify the score."
    )

def grade_faithfulness(question,context,generated_answer):
    system_prompt ="""
    You are a professional AI evaluation judge. 
    Your job is to evaluate the Faithfulness of the answer generated through the IT Helpdesk RAG pipeline.
    You will be provided with : 
    1. The user's question
    2. Retrieved context from the original documents
    3. The agent's generated answers.

    Score Rubric(1-5):
    5. The answer contains NO outside knowledge. Every claim is perfectly backed by the context. 
    4. The answer is mostly perfect, with a minor, flaw.
    3. The answer is mixed with outside knowledge.
    2. The answer is mostly relies on the outside general knowledge, and ignores the context.
    1. Tha answer is a completely hallucinatio or irrevelant to the context and question. 
    """
    user_prompt = f"""
    Question: {question}
    Retrieved context: {context}
    AGENT'S Generated answer: {generated_answer}
    """
    response = client.chat.completions.parse(
        model="gpt-4o-mini",
        messages= [
            {"role":"developer","content":system_prompt},
            {"role":"user","content":user_prompt}
        ],
        response_format=FaithfulnessGrade,
        temperature=0.0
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

if __name__ == '__main__':
    score_search(TEST_CASES)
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


