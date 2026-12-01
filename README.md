# 🔍 Policy Search Engine

A semantic search and question-answering app over company policy documents. Upload a policy file, ask a question in plain English, and get the most relevant policy section, even when you use different words from the document.

## 🔴 Live Demo

**👉 [PASTE-YOUR-STREAMLIT-LINK-HERE](PASTE-YOUR-STREAMLIT-LINK-HERE)**

**How to try it:**
1. Open the link. The first load may take about 30 seconds while the app wakes up.
2. Upload `Company Policy Handbook.pdf` from this repository.
3. Ask a question such as *"What is the leave policy?"* or *"How do I claim travel reimbursement?"*

## ❓ Problem

Keyword search fails when employees phrase a question differently from the document. Asking about a "vacation" finds nothing if the policy says "annual leave". This project searches by **meaning** instead of exact words.

## ✨ Features

- Upload **PDF, DOCX or TXT** policy files
- **Semantic search** using sentence embeddings
- **Query expansion** that maps everyday words to policy terms (for example, vacation → annual leave)
- Adjustable **confidence threshold** and **top-k results**
- **Match scores** and the matching policy sections shown for every answer
- Chat-style interface built with Streamlit

## 🧠 How It Works

```
Upload policy file (PDF / DOCX / TXT)
        │
        ▼
Extract text (pypdf / python-docx)
        │
        ▼
Split into sections (120 words, 20-word overlap)
        │
        ▼
Convert sections to embeddings (all-MiniLM-L6-v2)
        │
        ▼
Embed the user's question
        │
        ▼
Cosine similarity → rank sections → show best match
```

## 🛠️ Tech Stack

| Area | Tools |
|---|---|
| Interface | Streamlit |
| Embeddings | Sentence-Transformers (`all-MiniLM-L6-v2`) |
| Similarity search | scikit-learn (cosine similarity) |
| File parsing | pypdf, python-docx |
| Language | Python |

## 🚀 Run Locally

```bash
git clone https://github.com/sowlakwork-hub/Policy-Search-Engine.git
cd Policy-Search-Engine
pip install -r requirements.txt
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

## 🧩 Extended Version

I also built a larger local version of this project with a **FastAPI** backend, **LangChain** text splitting, a **ChromaDB** vector store, and grounded answer generation with **Google Gemini**. This live demo is the lightweight version, so it runs for free without any API key.

## ⚠️ Limitations

- Returns the best-matching sections and does not generate a written summary
- Query expansion uses a fixed word list, so unusual phrasing may need a lower confidence threshold
- Scanned PDFs without selectable text are not supported (OCR is not included)

## 🔮 Future Scope

- Add OCR for scanned PDFs
- Add grounded answer generation with an LLM
- Add source citations with page numbers
- Support multiple documents at once

## 👩‍💻 Author

**Saraswathi**
B.Tech Information Technology | BS Data Science and Applications, IIT Madras
GitHub: [sowlakwork-hub](https://github.com/sowlakwork-hub)
