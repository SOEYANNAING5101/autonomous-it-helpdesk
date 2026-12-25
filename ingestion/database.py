import os
import re
import psycopg2
from rank_bm25 import BM25Okapi
from pgvector.psycopg2 import register_vector
from dotenv import load_dotenv

load_dotenv()

DB_URL = os.getenv("DATABASE_URL")
_conn = None

def _connect():
    c = psycopg2.connect(DB_URL, keepalives=1, keepalives_idle=30,
                         keepalives_interval=10, keepalives_count=5)
    c.autocommit = True
    register_vector(c)
    return c

def get_conn():
    """Return a live connection. Neon closes idle connections, so reconnect if needed."""
    global _conn
    if _conn is None or _conn.closed:
        _conn = _connect()
        return _conn
    try:
        with _conn.cursor() as cur:
            cur.execute("SELECT 1")
    except (psycopg2.OperationalError, psycopg2.InterfaceError):
        try:
            _conn.close()
        except Exception:
            pass
        _conn = _connect()
    return _conn

print("Connecting to PostgreSQL...")
get_conn()

def load_bm25_index():
    print("Loading documents from database for BM25 indexing...")
    cursor = get_conn().cursor()
    cursor.execute("SELECT id,content,metadata->>'section' FROM documents")
    rows = cursor.fetchall()
    cursor.close()

    documents_dict = {}
    tokenized_corpus = []
    corpus_ids = []
    for row in rows:
        doc_id = row[0]
        content = row[1]
        section = row[2]

        documents_dict[doc_id] = {"content":content,"section":section}
        corpus_ids.append(doc_id)

        tokenized_corpus.append(re.findall(r'\w+',content.lower()))
    bm25 = BM25Okapi(tokenized_corpus)
    print(f"BM25 initialized with {len(corpus_ids)} documents.\n")
    return bm25,documents_dict,corpus_ids

bm25index,documents_dict,corpus_ids = load_bm25_index()