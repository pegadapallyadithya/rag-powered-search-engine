from document_loader import load_pdf
from text_splitter import split_text
from vector_store import create_vector_store
from rag_pipeline import generate_answer
from settings import DOCUMENT_PATH


def main():
    print("Loading PDF...")
    text = load_pdf(DOCUMENT_PATH)

    print("Splitting text into chunks...")
    chunks = split_text(text)

    print("Creating vector store...")
    create_vector_store(chunks)

    print("\nRAG Powered Search Engine is ready!")

    while True:
        query = input("\nAsk a question (or type 'exit'): ")

        if query.lower() == "exit":
            print("Thank you for using RAG Powered Search Engine!")
            break

        answer = generate_answer(query)

        print("\nAnswer:")
        print(answer)


if __name__ == "__main__":
    main()