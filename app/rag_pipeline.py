from functools import lru_cache

from langchain_ollama import OllamaLLM
from vector_store import search_documents


@lru_cache(maxsize=1)
def get_llm():
    return OllamaLLM(model="llama3")


def generate_answer(query):

    try:

        results = search_documents(
            query,
            n_results=4
        )

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]

        # Check if documents were found
        if not documents:
            return (
                "I could not find relevant information in the uploaded documents.",
                []
            )

        context = "\n".join(documents)

        sources = []

        for metadata in metadatas:

            source = metadata.get(
                "source",
                "Unknown"
            )

            if source not in sources:
                sources.append(source)

        llm = get_llm()

        prompt = f"""
Use only the following context to answer the question.

If the answer is not available in the context, say:
"I could not find the answer in the uploaded documents."

Context:
{context}

Question:
{query}

Answer:
"""

        answer = llm.invoke(prompt)

        return answer, sources

    except Exception as error:

        error_message = str(error)

        if (
            "connection" in error_message.lower()
            or "ollama" in error_message.lower()
        ):
            return (
                "⚠️ Unable to connect to Ollama. Please make sure Ollama is running.",
                []
            )

        return (
            f"⚠️ An error occurred while generating the answer: {error_message}",
            []
        )


def summarize_documents():

    try:

        results = search_documents(
            "Give me the main information, policies, rules, numbers, and important details from all uploaded documents.",
            n_results=10
        )

        documents = results["documents"][0]

        # Check if documents exist
        if not documents:
            return "⚠️ No documents are available to summarize."

        context = "\n".join(documents)

        llm = get_llm()

        prompt = f"""
Summarize the following uploaded documents clearly.

Include:
- Important policies
- Rules
- Important numbers
- Leave information
- Working hours
- Notice period
- Other key information

Use simple bullet points.

Context:
{context}

Summary:
"""

        summary = llm.invoke(prompt)

        return summary

    except Exception as error:

        error_message = str(error)

        if (
            "connection" in error_message.lower()
            or "ollama" in error_message.lower()
        ):
            return (
                "⚠️ Unable to connect to Ollama. "
                "Please make sure Ollama is running."
            )

        return (
            f"⚠️ An error occurred while generating the summary: "
            f"{error_message}"
        )