# Policy Search Engine (PRJ-086)

A GenAI semantic search and question-answering system over company policies, circulars, and procedures.

## Project Details
- **Project Code**: PRJ-086
- **Project Name**: Policy Search Engine
- **Category**: Semantic Search Systems
- **Domain**: Operations
- **Focus**: GenAI / RAG (Retrieval-Augmented Generation)

---

## Problem Statement
Traditional keyword-based policy searches fail to capture the intent behind natural language queries. Employees asking indirect questions, using synonyms, or making spelling errors (e.g. searching "medicl insurence" instead of "medical insurance") are often met with zero results. Additionally, generating answers by selecting a single sentence prefixed with "According to company policy" does not provide contextual, comprehensive answers. This project implements a robust, grounded, and high-performance Retrieval-Augmented Generation (RAG) system to solve these issues.

## Project Objective
To develop a modular, explainable, and performant GenAI RAG system that indexes company policies (PDF, DOCX, TXT) into a persistent vector database (Chroma), processes natural language queries with typo-tolerance, performs semantic retrieval, and generates grounded, cited answers using Google Gemini.

---

## Technical Stack & Architecture

```
                 Streamlit Frontend (app.py)
                           │
                           ▼
                  FastAPI Backend (main.py)
                           │
                           ▼
             Services Layer (Core search / RAG)
               /           │             \
              ▼            ▼              ▼
       LangChain       Chroma DB    Google Gemini API
     (Text Splitting) (Vector Store) (Grounded generation)
```

- **Frontend**: Streamlit (premium UI, chat interface, sliders for confidence thresholds and top-k, source document download, result highlighting).
- **Backend API**: FastAPI (fully documented, schemas validation, health check, index stats, query, admin rebuild).
- **RAG Orchestrator**: LangChain (document representation, `RecursiveCharacterTextSplitter`, persistent vector store integrations).
- **Vector Database**: Chroma (persistent disk storage under `chroma_db/`).
- **Embedding Model**: SentenceTransformers (`all-MiniLM-L6-v2` via LangChain `HuggingFaceEmbeddings`).
- **GenAI Provider**: Google Gemini (`gemini-1.5-flash` via LangChain `ChatGoogleGenerativeAI`).

---

## Official 3-Week Implementation Mapping

### Week 1: Knowledge Base, Loading, and Chunking
- Created custom document services (`document_service.py`) supporting PDF (`pypdf`), DOCX (`python-docx`), and TXT loaders.
- Configured intelligent recursive text splitting (`RecursiveCharacterTextSplitter` with chunk size 600 and overlap 80).
- Built baseline document upload and indexing status indicators.
- Created Week 1 tests (`test_document_loading.py`, `test_chunking.py`).

### Week 2: Semantic Retrieval, Citations, and Admin Workflow
- Added persistent vector database (`Chroma`) and cached embedding model loading (loaded once in memory via `lru_cache`).
- Developed metadata extraction and preservation (source filename, document type, page number, chunk ID, document hash).
- Prevented redundant embedding rebuilding using file hashes.
- Implemented query pre-processing (typo normalization mapping for "medicl", "insurence", etc.).
- Developed retrieval pipeline with configurable thresholds, source filters, and keyword-matching fallbacks (`retrieval_service.py`).
- Added admin rebuild workflow with password access control.
- Created Week 2 tests (`test_retrieval.py`, `test_fallback.py`).

### Week 3: Grounded Answers, Chat UX, APIs, and Final Polish
- Built grounded GenAI answer-generation layer using Google Gemini (`rag_service.py`).
- Added conversational context retention (query rewriting based on chat history).
- Implemented dual-mode operation: falls back gracefully to local extractive summaries if no `GEMINI_API_KEY` is present.
- Designed premium Streamlit chat UX with HTML-based result highlighting, expandable source evidence cards, and original file downloads.
- Exposed FastAPI endpoints with input/output validation (`schemas.py`, `main.py`).
- Completed Week 3 tests (`test_api.py`) and final report documentation.

---

## Installation & Setup

1. **Clone or Copy the Workspace**:
   Ensure all files are placed in the root directory.
   
2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Environment Variables**:
   Create a `.env` file in the root directory based on `.env.example`:
   ```env
   ADMIN_PASSWORD=admin123
   GEMINI_API_KEY=AIzaSy... (optional)
   ```

4. **Start the API Backend**:
   ```bash
   uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```

5. **Start the Streamlit UI**:
   ```bash
   streamlit run app.py
   ```

---

## API Documentation
Access the automatic Swagger UI docs at `http://127.0.0.1:8000/docs`.

- `GET /health`: System health status check.
- `GET /stats`: Returns active chunks, document count, and list of files.
- `POST /index`: Uploads and chunks a single policy file.
- `POST /query`: Processes natural language search queries with filters.
- `POST /admin/rebuild`: Clears the Chroma database and indexes files in the directory.

---

## Testing & Validation
Run `pytest` to execute the automated test suite verifying loading, chunking, retrieval, fallback, and API schemas:
```bash
pytest tests/
```

---

## Limitations & Future Scope
- **Current Limitations**: 
  - Word documents (`.docx`) are currently treated as single combined documents since page numbers are not stored natively in DOCX files.
  - Typo normalization relies on a static mapping for common student query spelling errors rather than a heavy, resource-intensive spellchecking model.
- **Future Scope**:
  - Implement optical character recognition (OCR) for scanned PDF circulars.
  - Incorporate user role definitions (e.g. HR vs. General Employee) to restrict search visibility of sensitive policy files.
