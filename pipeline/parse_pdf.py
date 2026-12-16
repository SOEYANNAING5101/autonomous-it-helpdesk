import os
from llama_cloud import LlamaCloud
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

def parse_documents(file_path):
    print(f"Uploading '{file_path}' to LlamaCloud...")
    client = LlamaCloud()

    uploaded_file = client.files.create(
        file=Path(file_path),
        purpose='parse'
    )
    print(" Parsing document (using Agentic tier)...")
    result = client.parsing.parse(
        tier='agentic',
        file_id=uploaded_file.id,
        version='latest',
        expand=['markdown']
    )
    full_markdown = "\n\n".join([page.markdown for page in result.markdown.pages])
    return full_markdown
if __name__ == '__main__':
    CURERNT_DIR = Path(__file__).parent
    DAY10_DIR = CURERNT_DIR.parent

    INPUT_PDF = DAY10_DIR / "data" / "raw_pdfs" / "test_manual.pdf"
    OUTPUT_MD = DAY10_DIR / "data" / "parsed_md" / "parsed_result.md"
    if INPUT_PDF.exists():
        markdown_text = parse_documents(INPUT_PDF)
        if markdown_text:
            with open(OUTPUT_MD,'w',encoding='utf-8')as f:
                f.write(markdown_text)
            print(f"Success! Saved to {OUTPUT_MD}")
    else:
        print(f"Could not find {INPUT_PDF}. Please put a PDF in the folder!")
