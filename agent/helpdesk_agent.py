import os
import re
from openai import OpenAI
from langsmith.wrappers import wrap_openai
from pydantic import BaseModel,Field
from dotenv import load_dotenv
from monitoring import track
from config import CHAT_MODEL, CHAT_SETTINGS
load_dotenv()
client = wrap_openai(OpenAI(api_key=os.getenv("OPENAI_API_KEY")))

# Pydantic
class HelpDeskResponse(BaseModel):
    user_wants: str = Field(
        description="What the user wants, in a few words: a definition, list, value, steps, current state, or a fix for a problem."
    )
    evidence: str = Field(
        description="The exact words from the context that give what the user wants. Write NOT FOUND if the context only mentions the topic."
    )
    is_answerable: bool = Field(
        description="False if evidence is NOT FOUND. Otherwise True."
    )
    answers: str = Field(
        description="The answer, based only on the context. If is_answerable is False, first say what the documents do not provide, then share any related information they do contain."
    )
    cited_chunk_ids: list[int] = Field(
        description="A list of the exact document IDs (e.g. 47, 55, 76, etc) from full context"
    )


def generate_response(user_query,full_context):
    system_prompt = """You are a strict Level 1 IT Helpdesk agent. 
                You must answer the user's question explicitly and EXCLUSIVELY using the provided Context Documents. 
                
                CRITICAL RULES:
                1. DO NOT use your outside knowledge, general IT knowledge, or memory.
                2. First decide what the user wants: a definition, a list, a value, steps, or the current state of something. Give exactly that.
                    - List: name every item in the context.
                    - Steps: give every step in order. If there are different cases, make clear which steps apply to each.
                    - Value or current state: if the context does not give it, say so first. Then explain what the context does say, such as how to check it.
                3. Do not invent features, security concepts, or steps that are not explicitly written in the source text.
                4. Set is_answerable to True only if the context contains what the user asked for. Set it to False if the context only mentions the topic.
                """
    user_prompt = f"Context documents: {full_context}\n User Issue: {user_query}"
    response = client.chat.completions.parse(
        model=CHAT_MODEL,
        reasoning_effort="low",
        messages=[
            {"role":"developer","content":system_prompt},
            {"role":"user","content":user_prompt}
        ],
        response_format=HelpDeskResponse
    )
    track(response)
    return response.choices[0].message.parsed

def rewrite_query(chat_history:list,latest_query:str)->str:
    if not chat_history:
        return latest_query
    history_text = "\n".join([f"{msg['role'].capitalize()}: {msg['content']}" for msg in chat_history])
    prompt = f"""
    You rewrite a user's latest message into a standalone question, using the conversation
    history ONLY when the message depends on it.

    Rules:
    - If the latest message is already self-contained, return it EXACTLY as written.
    - If it is a greeting, thanks, small talk, or a new topic unrelated to the history,
    return it EXACTLY as written.
    - Only rewrite when the message clearly refers back to something earlier, e.g.
    "what fields", "and that one?", "how do I do it".
    - Never answer the question. Never add information the user did not imply.

    Conversation History:
    {history_text}

    Latest message: {latest_query}
    Standalone message:"""
    response = client.chat.completions.create(
        **CHAT_SETTINGS,
        messages=[{"role":"user","content":prompt}],
        temperature=0.0
    )
    track(response)
    return response.choices[0].message.content.strip()