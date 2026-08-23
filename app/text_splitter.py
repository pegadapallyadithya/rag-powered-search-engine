from langchain_text_splitters import RecursiveCharacterTextSplitter
from document_loader import load_pdf


def split_text(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=50
    )

    chunks = splitter.split_text(text)

    return chunks


if __name__ == "__main__":
    file_path = "data/documents/sample_company_policy.pdf"

    extracted_text = load_pdf(file_path)

    chunks = split_text(extracted_text)

    for i, chunk in enumerate(chunks):
        print(f"\n--- Chunk {i + 1} ---")
        print(chunk)