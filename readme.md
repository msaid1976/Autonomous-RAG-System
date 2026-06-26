# Autonomous RAG System

An autonomous retrieval-augmented generation app built with LangGraph and Streamlit. It plans retrieval, gathers evidence from multiple source types, synthesizes an answer, reflects on answer quality, and can retry with a refined query.

## What It Uses

- LangGraph for the autonomous workflow
- LangChain for loaders, splitting, and retrieval utilities
- Groq for LLM inference
- Hugging Face sentence-transformer embeddings
- FAISS for local vector retrieval
- Tavily for live web search
- YouTube transcript retrieval
- Wikipedia and arXiv retrieval
- PyMuPDF for PDF loading
- Streamlit for the GUI
- LangSmith tracing, optional

## Project Structure

```text
.
+-- autonomous_rag_system.py
+-- streamlit_app.py
+-- langgraph.json
+-- Autonomous RAG System.ipynb
+-- document_sources/
+-- .env.example
+-- requirements.txt
+-- pyproject.toml
+-- uv.lock
+-- .gitignore
+-- .python-version
+-- readme.md
```

## Setup

Create your local environment file:

```powershell
Copy-Item .env.example .env
```

Then edit `.env` and add your keys:

```text
GROQ_API_KEY=...
TAVILY_API_KEY=...
LANGCHAIN_API_KEY=...
```

Install dependencies with `uv`:

```powershell
uv sync
```

Or with pip:

```powershell
pip install -r requirements.txt
```

## Run The Streamlit App

From this folder:

```powershell
uv run streamlit run streamlit_app.py
```

Then open the local URL printed by Streamlit, usually:

```text
http://localhost:8501
```

## Run LangGraph Studio

From this folder:

```powershell
uv run langgraph dev --config langgraph.json
```

After the server starts, open the Studio URL shown in the terminal. The Streamlit app also includes a `LangGraph Studio` panel with the command and a button for the local Studio URL.

## Sources

The app can use:

- files inside `document_sources/`
- uploaded files
- web page URLs
- YouTube URLs with transcripts
- Tavily web search
- Wikipedia
- arXiv

YouTube retrieval depends on captions or transcripts being available for the video.

## Notes

- `.env` is intentionally ignored by Git.
- Use `.env.example` as the template for required settings.
- Uploaded files are stored locally in `streamlit_uploads/`, which is also ignored by Git.
