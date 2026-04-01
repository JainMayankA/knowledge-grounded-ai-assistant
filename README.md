# Knowledge-Grounded AI Assistant

A Retrieval-Augmented Generation (RAG) assistant built with Python, FastAPI, FAISS, Streamlit, and OpenAI.

The system ingests `.txt` and text-based `.pdf` documents, splits them into chunks, embeds them with `sentence-transformers`, stores them in a local FAISS index, and answers questions with context-grounded responses and inline citations. It also includes a small evaluation workflow to check retrieval quality and answer grounding.

## Overview

I built this project to practice the core building blocks of modern AI applications:

- document ingestion
- chunking and retrieval
- embedding-based semantic search
- grounded LLM answering
- lightweight API and UI integration

The current app supports:

- question answering over indexed documents
- inline citations like `[doc_2/chunk_6]`
- local FAISS index persistence
- upload and re-index flow from the UI
- `.txt` and text-based `.pdf` document support
- fixed evaluation set with retrieval and answer scoring
- FastAPI backend plus Streamlit frontend

## Why I Built This

I wanted a hands-on project that goes beyond calling an LLM directly. This repo helped me learn how to:

- reduce hallucinations with retrieval
- structure document pipelines for small knowledge bases
- expose model workflows through an API
- build an interactive interface for testing and iteration
- extend a prototype safely without breaking the core flow

## Architecture

The application follows a simple end-to-end RAG workflow:

1. Upload documents from the Streamlit UI.
2. Extract text from `.txt` or text-based `.pdf` files.
3. Split documents into overlapping chunks.
4. Convert chunks into embeddings using `sentence-transformers`.
5. Store embeddings in a FAISS index.
6. Retrieve the top matching chunks for a user question.
7. Build a grounded prompt using retrieved context.
8. Generate an answer with OpenAI and return sources.

## Tech Stack

- Python
- FastAPI
- Streamlit
- FAISS
- sentence-transformers
- OpenAI API
- pypdf

## Project Structure

```text
llm-rag-knowledge-assistant/
|-- app/
|   |-- chunking.py
|   |-- embeddings.py
|   |-- ingest.py
|   |-- llm.py
|   |-- loader.py
|   |-- main.py
|   |-- persistence.py
|   |-- prompts.py
|   |-- rag.py
|-- data/
|   |-- sample_docs/
|   |-- uploads/
|-- storage/
|   |-- faiss.index
|   |-- metadata.json
|-- ui_streamlit.py
|-- requirements.txt
|-- README.md
```

## Features

- Semantic retrieval with FAISS
- Chunk-based document indexing
- Grounded answer generation using retrieved context only
- Inline source citations in model answers
- Uploaded document indexing from the UI
- Support for `.txt` and text-based `.pdf` files
- Stored FAISS index for faster restarts
- Fixed benchmark evaluation script for retrieval quality and grounded answers
- API endpoints for health check, asking questions, and re-indexing

## Local Setup

Use Python `3.10` or `3.11`.

```powershell
git clone <your-repo-url>
cd llm-rag-knowledge-assistant
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

Set your OpenAI API key in the terminal:

```powershell
$env:OPENAI_API_KEY="your_api_key_here"
```

## Run The App

Start the FastAPI backend:

```powershell
uvicorn app.main:app --reload
```

Backend URLs:

- API root: `http://127.0.0.1:8000`
- Swagger docs: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

In a second terminal, start Streamlit:

```powershell
.\.venv\Scripts\Activate.ps1
$env:OPENAI_API_KEY="your_api_key_here"
streamlit run ui_streamlit.py
```

Frontend URL:

- Streamlit UI: `http://127.0.0.1:8501`

## How To Use

1. Open the Streamlit app.
2. Upload `.txt` or text-based `.pdf` files.
3. Click `Build Knowledge Base`.
4. The app rebuilds the index using both bundled sample docs and your uploaded files.
5. Ask questions about the combined knowledge base.
6. Review the answer and cited source chunks.

## API Endpoints

- `GET /health`
- `GET /ask?q=...&top_k=3`
- `POST /ask`
- `POST /reindex`

## Evaluation Workflow

This repo includes a small fixed evaluation set to measure retrieval quality and answer grounding on the bundled sample knowledge base.

Important note:
The evaluation workflow now builds a temporary in-memory store from `data/sample_docs` and does not overwrite the live FAISS index used by the main application.

What the evaluation currently checks:

- whether the expected document was retrieved
- whether the generated answer includes citations
- whether citations point only to retrieved chunks
- whether the answer includes expected keywords
- whether unsupported questions correctly return a no-answer response

Run retrieval-only evaluation:

```powershell
python run_evals.py
```

Run full evaluation with answer scoring:

```powershell
python run_evals.py --with-answers
```

The report is saved by default to:

- `storage/eval_report.json`

Example `POST /ask` payload:

```json
{
  "question": "What does FastAPI use for automatic validation?",
  "top_k": 3
}
```

## Technical FAQ

### How does the app avoid hallucinations?

It reduces hallucinations by retrieving relevant document chunks first and instructing the model to answer using only the provided context. If the answer is not in the retrieved context, the prompt tells the model to say it does not know.

### What is actually stored in FAISS?

The app stores dense vector embeddings for each chunk of text. Metadata such as `doc_id`, `chunk_id`, `source`, and chunk text is stored separately and aligned with the FAISS index.

### Why are documents chunked before indexing?

Chunking improves retrieval quality by making semantic search more granular. Instead of comparing a question against a full long document, the app compares against smaller overlapping sections.

### Why is chunk overlap used?

Overlap helps preserve context near chunk boundaries. Without overlap, important information could get split across adjacent chunks and become harder to retrieve.

### Why use FAISS here instead of a hosted vector database?

FAISS is lightweight, fast, and a great fit for local experimentation and learning. It keeps the project simple while still teaching the core retrieval workflow used in larger systems.

### Does the app support scanned PDFs?

Not yet. Current PDF support works for text-based PDFs. Scanned or image-only PDFs would require OCR.

### Why are citations useful here?

Citations make responses more transparent and easier to validate. They also make the project stronger from an engineering perspective because retrieval quality is visible to the user.

### What happens if no documents are indexed?

The API returns a clear error telling the user to upload documents and rebuild the index first.

## Current Limitations

- Best suited for small local document collections
- PDF support is limited to text-based PDFs
- No OCR pipeline for scanned files
- No reranking layer after retrieval
- No authentication or multi-user separation
- Evaluation coverage is still small and based on a fixed sample benchmark

## Planned Extensions

These are the improvements I would like to add next:

- OCR support for scanned PDFs and images
- document list view showing what is currently indexed
- delete or replace specific uploaded documents from the UI
- hybrid retrieval with keyword + vector search
- reranking step for stronger retrieval precision
- larger evaluation suite with harder negative cases
- LLM-as-judge or rubric-based answer evaluation
- answer confidence or low-relevance warnings
- conversation memory grounded to prior retrieved context
- support for Markdown, CSV, and web page ingestion
- Docker setup for easier deployment
- test coverage for ingestion, retrieval, and API routes
- observability around latency and retrieval quality

## Resume-Oriented Highlights

This project demonstrates:

- building an end-to-end RAG pipeline for unstructured document question answering
- grounding LLM responses with retrieved context and inline source citations
- implementing embedding-based semantic search with `sentence-transformers` and FAISS
- exposing the workflow through a FastAPI backend and Streamlit frontend
- supporting upload, re-index, and persisted local knowledge base workflows
- evaluating retrieval and answer quality with a fixed benchmark set
- organizing the application with configuration, persistence, and service layers

## Troubleshooting

### `pip install` fails during build

Use Python `3.10` or `3.11`. Older Python versions commonly fail for packages used in this project.

### `401` or authentication errors

Make sure `OPENAI_API_KEY` is set in the terminal where the backend is running.

### `/ask` returns an error about the knowledge base being empty

Upload documents from the UI and click `Build Knowledge Base` first.

### Uploaded PDF gives poor answers

The PDF may be scanned or image-based. Current extraction works best for text PDFs.

## License

This project is licensed under the MIT License. See `license.txt`.
