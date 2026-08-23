import streamlit as st
import os

from document_loader import load_pdf
from text_splitter import split_text
from vector_store import create_vector_store, clear_vector_store
from rag_pipeline import generate_answer, summarize_documents


st.set_page_config(
    page_title="RAG-Powered Search Engine",
    page_icon="🔍",
    layout="wide"
)


# -------------------------
# Session State
# -------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "documents_ready" not in st.session_state:
    st.session_state.documents_ready = False

if "document_count" not in st.session_state:
    st.session_state.document_count = 0


# -------------------------
# Main Header
# -------------------------

st.title("🔍 RAG-Powered Search Engine")

st.caption(
    "Upload one or more PDF documents and ask questions using AI."
)


# Welcome message
if (
    not st.session_state.messages
    and not st.session_state.documents_ready
):

    st.info(
        "👋 Welcome! Upload your PDF documents from the sidebar, "
        "click **Process Documents**, and start asking questions."
    )


# -------------------------
# Sidebar
# -------------------------

with st.sidebar:

    st.title("📄 Document Manager")

    st.caption(
        "Upload and manage your documents."
    )

    st.divider()


    # Upload documents
    uploaded_files = st.file_uploader(
        "Upload PDF Files",
        type=["pdf"],
        accept_multiple_files=True,
        help="You can upload one or multiple PDF documents."
    )


    if uploaded_files:

        st.success(
            f"📚 {len(uploaded_files)} document(s) selected"
        )

        with st.expander(
            "View Selected Documents",
            expanded=False
        ):

            for uploaded_file in uploaded_files:
                st.write(f"📄 {uploaded_file.name}")


        # Process button
        if st.button(
            "⚙️ Process Documents",
            use_container_width=True
        ):

            os.makedirs(
                "data/documents",
                exist_ok=True
            )

            try:

                with st.spinner(
                    "Processing documents..."
                ):

                    all_chunks = []
                    all_sources = []

                    for uploaded_file in uploaded_files:

                        file_path = os.path.join(
                            "data/documents",
                            uploaded_file.name
                        )

                        with open(
                            file_path,
                            "wb"
                        ) as file:

                            file.write(
                                uploaded_file.getbuffer()
                            )

                        text = load_pdf(file_path)

                        chunks = split_text(text)

                        all_chunks.extend(chunks)

                        all_sources.extend(
                            [uploaded_file.name] * len(chunks)
                        )


                    if not all_chunks:

                        st.error(
                            "No readable text was found in the uploaded documents."
                        )

                    else:

                        create_vector_store(
                            all_chunks,
                            all_sources
                        )

                        st.session_state.documents_ready = True

                        st.session_state.document_count = len(
                            uploaded_files
                        )

                        st.success(
                            "Documents processed successfully!"
                        )

                        st.rerun()


            except Exception as error:

                st.error(
                    f"Error processing documents: {error}"
                )


    else:

        st.info(
            "Upload one or more PDF files to begin."
        )


    # -------------------------
    # Document Status
    # -------------------------

    if st.session_state.documents_ready:

        st.divider()

        st.subheader("📊 Document Status")

        st.success(
            f"🟢 {st.session_state.document_count} "
            "document(s) ready"
        )

        st.caption(
            "Status: Ready to Search"
        )


        # Document actions
        st.subheader("⚡ Actions")


        if st.button(
            "📝 Summarize Documents",
            use_container_width=True
        ):

            with st.spinner(
                "Generating document summary..."
            ):

                summary = summarize_documents()

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": "📝 **Document Summary**\n\n"
                    + summary
                }
            )

            st.rerun()


        if st.button(
            "💬 Clear Chat",
            use_container_width=True
        ):

            st.session_state.messages = []

            st.rerun()


    st.divider()


    # -------------------------
    # Clear Documents
    # -------------------------

    if st.button(
        "🗑️ Clear Documents",
        use_container_width=True
    ):

        success = clear_vector_store()

        if success:

            st.session_state.messages = []

            st.session_state.documents_ready = False

            st.session_state.document_count = 0

            st.success(
                "Documents and chat history cleared!"
            )

            st.rerun()

        else:

            st.warning(
                "No documents found to clear."
            )


# -------------------------
# Welcome Screen
# -------------------------

if (
    st.session_state.documents_ready
    and not st.session_state.messages
):

    st.info(
        "✨ Your documents are ready! "
        "Ask a question below or use **Summarize Documents** "
        "from the sidebar."
    )


# -------------------------
# Chat History
# -------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.write(
            message["content"]
        )

        if (
            message["role"] == "assistant"
            and "sources" in message
        ):

            st.caption(
                "📄 Sources: "
                + ", ".join(message["sources"])
            )


# -------------------------
# Chat Input
# -------------------------

query = st.chat_input(
    "Ask a question about your documents..."
)


if query:

    if not st.session_state.documents_ready:

        st.warning(
            "📄 Please upload and process documents first."
        )

    else:

        # User message
        with st.chat_message("user"):

            st.write(query)


        st.session_state.messages.append(
            {
                "role": "user",
                "content": query
            }
        )


        # AI response
        with st.chat_message("assistant"):

            with st.spinner(
                "🔍 Searching documents and generating answer..."
            ):

                answer, sources = generate_answer(
                    query
                )


            st.write(answer)


            if sources:

                st.caption(
                    "📄 Sources: "
                    + ", ".join(sources)
                )


        # Save AI response
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "sources": sources
            }
        )