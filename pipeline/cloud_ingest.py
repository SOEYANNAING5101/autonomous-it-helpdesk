import os
import json
import psycopg2
import hashlib
from openai import OpenAI
from dotenv import load_dotenv
from pathlib import Path
from pgvector.psycopg2 import register_vector

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

CURRENT_DIR = Path(__file__).parent
DAY10_DIR = CURRENT_DIR.parent
INPUT_JSON = DAY10_DIR / "data" / "parsed_md" / "enriched_chunks.json"
with open(INPUT_JSON,'r',encoding='utf-8')as f:
    chunks = json.load(f)
print(f"Loaded {len(chunks)} chunks.")

print("Connecting to Neon PostgreSQL")
conn = psycopg2.connect(os.getenv("DATABASE_URL"))
register_vector(conn)
cursor = conn.cursor()

skipped_count = 0
inserted_count = 0
for chunk in chunks:
    text_content = chunk['content']
    chunk_hash =hashlib.sha256(text_content.encode('utf-8')).hexdigest()
    cursor.execute("SELECT id FROM documents WHERE content_hash =%s",(chunk_hash,))
    if cursor.fetchone():
        print(f"Skipping (Already exists in Cloud): {chunk['chunk_id']}")
        skipped_count += 1
        continue
    hyde_text = " ".join(chunk.get("hyde_questions",[]))
    entities_text = " ".join(chunk.get("entities",[]))

    search_string = (
        f"Section: {chunk['context_path']}\n"
        f"Summary: {chunk['contextual_summary']}\n"
        f"Questions: {hyde_text}\n"
        f"Keywords: {entities_text}\n"
        f"Content: {text_content}\n"
        )
    response = client.embeddings.create(
        model='text-embedding-3-small',
        input=search_string
    )
    embedding = response.data[0].embedding
    metadata = {
        "chunkd_id":chunk['chunk_id'],
        "source_file":chunk.get("source_file",''),
        "section":chunk.get("section",""),
        "subsection":chunk.get("subsection",""),
        "context_path":chunk.get("context_path","")
    }
    cursor.execute(
        """
        INSERT INTO documents (content,metadata,content_hash,embedding)
        VALUES (%s,%s,%s,%s)
        """,
        (text_content,json.dumps(metadata),chunk_hash,embedding)
    )
    inserted_count += 1

conn.commit()
cursor.close()
conn.close()
print("\n================ CLOUD INGESTION COMPLETE ================")
print(f"Rows Inserted: {inserted_count}")
print(f"Rows Skipped: {skipped_count}")
print("==========================================================")

