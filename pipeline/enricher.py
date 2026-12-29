import json
import os
from openai import OpenAI
from dotenv import load_dotenv
from pathlib import Path
from config import CHAT_MODEL

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

CURRENT_DIR = Path(__file__).parent
DAY10_DIR = CURRENT_DIR.parent
INPUT_JSON = DAY10_DIR / "data" / "parsed_md" / "base_chunks.json"
OUTPUT_JSON = DAY10_DIR / "data" / "parsed_md" / "enriched_chunks.json"

with open(INPUT_JSON,'r',encoding='utf-8')as f:
    chunks = json.load(f)

enriched_chunks = []
print(f"Loaded {len(chunks)} chunks.")
for chunk in chunks:
    print(f"Enriching chunk id: {chunk['chunk_id']}")
    system_prompt ="""
    You are an advanced technical data enricher for an IT helpdesk system.
    Analyze the provided document section and text. You must return your analysis EXCLUSIVELY in JSON object with the following exact details:
    -"summary": A 1-sentence summary of the key purpose and instruction.
    -"hyde_questions": A list of exactly 3 hypothetical questions a struggling user might ask that this text directly answers.
    -"entities":A list of exactly 5 key technical entities, product name, error code, or specific IT jargon found in the text. 
    Do not include markdown formattinglike '''json. Output only the raw JSON object.
    """
    user_prompt = f"Document selection: {chunk['section']}\n Raw test: {chunk['content']}\n\n Write a 1-sentence summary of this text."

    response = client.responses.create(
        model=CHAT_MODEL,
        instructions=system_prompt,
        input=user_prompt
    )
    raw_response = response.output_text.strip()
    try:
        enrichment_data = json.loads(raw_response)
        chunk['contextual_summary'] = enrichment_data.get("summary","")
        chunk['entities'] = enrichment_data.get("entities",[])
        chunk['hyde_questions']=enrichment_data.get("hyde_questions",[])

    except:
        print("failed to parse.")
        chunk['contextual_summary'] = ""
        chunk['entities'] = []
        chunk['hyde_questions']= []

    enriched_chunks.append(chunk)


with open(OUTPUT_JSON,'w',encoding='utf-8')as f:
    json.dump(enriched_chunks,f,indent=4)

print(f"Enrichment complete! Saved to {OUTPUT_JSON}")


# command : python -m pipeline.enricher