import os
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel,Field

from retrieval.hybrid_searcher import retrieve_documents
from agent.helpdesk_agent import generate_response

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
TEST_CASES = [
    # --- answerable from the IBM ISAM ESSO manual ---
    {"q": "What is a hybrid smart card policy?",                      "answerable": True},
    {"q": "What are the RFID policies?",                              "answerable": True},
    {"q": "How do I enable ActiveCode for the user?",                 "answerable": True},
    {"q": "How do I delete ActiveCode for users?",                    "answerable": True},
    {"q": "How do I log in to AccessAdmin?",                          "answerable": True},
    {"q": "How do I lock the ActiveCode-enabled authentication service for a user?", "answerable": True},
    {"q": "What is the IMS Server status?",                           "answerable": True},
    # --- NOT in the manual: the guard should refuse ---
    {"q": "How do I install Microsoft Office on my laptop?",          "answerable": False},
    {"q": "How do I reset my personal Gmail password?",               "answerable": False},
    {"q": "What is the company holiday policy?",                      "answerable": False},
    {"q": "What is the difference between RFID policies and hybrid smart card policies?", "answerable": True},
    {"q": "How do I fix error 804?",                                  "answerable": True},
    {"q": "What is the time expiry for RFID-only unlock?",            "answerable": True},
    {"q": "card not working",                                         "answerable": True},
]

if __name__ == '__main__':
    total_score = 0
    graded = 0
    answerability_correct = 0 
    for i, case in enumerate(TEST_CASES,1):
        query, expected = case["q"], case["answerable"]
        print(f"\n{'='*70}\nQ{i}/{len(TEST_CASES)}: {query}")
        context = retrieve_documents(query)
        if not context:
            print("  [retrieve] No context found — skipping.")
            continue

        rag_output = generate_response(query, context)
        if rag_output is None:
            print("  [generate] Model refused — skipping.")
            continue
        got = rag_output.is_answerable
        ok = (got == expected)
        answerability_correct += int(ok)
        print(f"  answerable: expected={expected} got={got}  {'OK' if ok else 'MISMATCH'}")

        # --- metric 2: faithfulness ---
        grade = grade_faithfulness(query, context, rag_output.answers)
        total_score += grade.score
        graded += 1
        print(f"  answer      : {rag_output.answers}...")
        print(f"  faithfulness: {grade.score}/5 — {grade.reason}")
    print(f"\n{'='*70}\nRESULTS")
    if graded:
        print(f"  Faithfulness         : {total_score/graded:.2f} / 5.00  (over {graded} answers)")
    print(f"  Answerability accuracy: {answerability_correct}/{len(TEST_CASES)} "
          f"({answerability_correct/len(TEST_CASES)*100:.0f}%)")


