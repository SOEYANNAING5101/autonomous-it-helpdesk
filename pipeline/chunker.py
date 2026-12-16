import json
from langchain_text_splitters import MarkdownHeaderTextSplitter,RecursiveCharacterTextSplitter
from pathlib import Path

CURRENT_DIR = Path(__file__).parent
DAY10_DIR = CURRENT_DIR.parent
MARKDOWN_FILE =  DAY10_DIR / "data" / "parsed_md" / "parsed_result.md" 

with open(MARKDOWN_FILE ,'r',encoding='utf-8') as f:
    raw_md = f.read()
# Headers
headers_to_split_on = [
    ("##","section"),
    ("###","subsection")
]

markdown_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on,
    strip_headers=False
)
headers_splits = markdown_splitter.split_text(raw_md)


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=256,
    chunk_overlap=30,
    separators=["\n\n","\n",". "," "]
)
final_chunks = text_splitter.split_documents(headers_splits)
processed_chunks = []

for chunk in final_chunks:
    section = chunk.metadata.get("section","General").replace("*","").strip()
    subsection = chunk.metadata.get("subsection","").replace("*","").strip()
    noise_sections = ["Contents", "Notices", "Edition notice", "Glossary", "Index"]
    if any(noise in section for noise in noise_sections):
        continue
    full_section = f"{section} ? {subsection}"if subsection else section
    chunk_data = {
        "chunk_id":f"ibm_isam_chunk_{len(processed_chunks):04d}",
        "source_file":"IBM_ISAM_HelpDesk_Guide_v8.2.pdf",
        "section": section,
        "subsection":subsection,
        "context_path":full_section,
        "content":chunk.page_content.strip(),
        "char_length":len(chunk.page_content)
    }
    processed_chunks.append(chunk_data)

print(f"Generated {len(processed_chunks)} clean, structured chunks.")

if processed_chunks:
    OUTPUT_JSON = DAY10_DIR / "data" / "parsed_md" / "base_chunks.json"
    with open(OUTPUT_JSON,'w',encoding='utf-8') as f:
        json.dump(processed_chunks,f,indent=4)
    print(f"Saved {len(processed_chunks)} chunks to {OUTPUT_JSON}")

