# RAG-Powered Search Engine

A RAG (Retrieval-Augmented Generation) based AI application that allows users to upload PDF documents and ask questions about their content.

The application searches the uploaded documents using a vector database and generates answers using a Large Language Model.

---

## 🚀 Features

- Upload one or multiple PDF documents
- Extract text from PDF files
- Split documents into smaller text chunks
- Store document embeddings in ChromaDB
- Semantic search across uploaded documents
- AI-powered question answering using Ollama and Llama 3
- Source document tracking
- Chat history
- Document summarization
- Clear chat history
- Clear uploaded documents and vector database
- Document processing status
- Basic error handling
- User-friendly Streamlit interface

---

## 🛠️ Technologies Used

- Python
- Streamlit
- LangChain
- Ollama
- Llama 3
- ChromaDB
- PyPDF

---

## 🏗️ Project Architecture

```text
User Uploads PDF
        │
        ▼
PDF Text Extraction
        │
        ▼
Text Chunking
        │
        ▼
Vector Embeddings
        │
        ▼
ChromaDB Vector Database
        │
        ▼
Semantic Search
        │
        ▼
Relevant Context
        │
        ▼
Llama 3
        │
        ▼
AI Generated Answer

📁 Project Structure
rag-powered-search-engine/
│
├── app/
│   ├── document_loader.py
│   ├── main.py
│   ├── rag_pipeline.py
│   ├── settings.py
│   ├── streamlit_app.py
│   ├── text_splitter.py
│   └── vector_store.py
│
├── .gitignore
├── requirements.txt
└── README.md

⚙️ Installation

1. Clone the repository
git clone https://github.com/pegadapallyadithya/rag-powered-search-engine.git
2. Move into the project folder
cd rag-powered-search-engine
3. Create a virtual environment
python -m venv venv
4. Activate the virtual environment

Windows:

venv\Scripts\activate
5. Install required packages
pip install -r requirements.txt
🤖 Ollama Setup

Install Ollama and download the Llama 3 model:

ollama pull llama3

Make sure Ollama is running before starting the application.

▶️ Run the Application

From the app folder, run:

streamlit run streamlit_app.py

Then open the local Streamlit URL in your browser.

🔄 How It Works
Upload one or more PDF documents.
Click Process Documents.
The application extracts text from the PDFs.
The text is split into smaller chunks.
The chunks are converted into vector embeddings and stored in ChromaDB.
Ask a question about the uploaded documents.
The application performs semantic search to find relevant chunks.
Relevant document content is retrieved.
The retrieved context is sent to Llama 3.
The AI generates an answer based on the retrieved context.
The application displays the answer and source document names.

💡 Example Questions
What are the working hours?
What is the notice period?
How many casual leaves are allowed?
What is the remote work policy?
Give me a summary of the documents.

🚀 Future Improvements
Support DOCX, CSV, and Excel files
User authentication
Persistent chat history
Document management dashboard
Advanced document analytics
Cloud deployment
Multi-user support

👨‍💻 Author

Adithya Pegadapally

Aspiring AI Engineer | Python | Machine Learning | Generative AI
