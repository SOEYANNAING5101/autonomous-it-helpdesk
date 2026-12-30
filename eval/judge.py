import os
from openai import OpenAI
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
judge_model  = "gpt-6.1-terra" 
SYSTEM_PROMPT = """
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

def grade_answer(question,context,generated_answer):
    user_prompt = f"""
        Question: {question}
        Retrieved context: {context}
        AGENT'S Generated answer: {generated_answer}
        """
    respone = client.chat.completions.parse(
        model=judge_model,
        messages=[
            {"role":"developer","content":SYSTEM_PROMPT},
            {"role":"user","content":user_prompt}
        ],
        response_format=AnswerGrade
    )
    return respone.choices[0].message.parsed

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

if __name__ == "__main__":
    passed = 0
    for case in JUDGE_CASES:
        grade = grade_answer(case['q'],case['context'],case['answer'])
        if (grade.grounded,grade.answers_question) == (case['grounded'],case['answers_question']):
            passed +=1
        else:
            print(f"  DISAGREE {case['answer']} | {grade.reason}")
    print(f"\nJudge agrees with me: {passed}/{len(JUDGE_CASES)}")