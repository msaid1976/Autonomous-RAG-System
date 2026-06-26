from __future__ import annotations

from pathlib import Path
from typing import Iterable

import streamlit as st

from autonomous_rag_system import DEFAULT_SOURCE_DIR, discover_local_sources, graph


APP_DIR = Path(__file__).resolve().parent
LANGGRAPH_CONFIG = APP_DIR / "langgraph.json"
UPLOAD_DIR = APP_DIR / "streamlit_uploads"
SUPPORTED_UPLOAD_EXTENSIONS = ["txt", "text", "pdf", "md", "markdown", "csv", "json", "html"]
LANGGRAPH_STUDIO_URL = "http://localhost:2024"


def split_lines(value: str) -> list[str]:
    return [line.strip() for line in value.splitlines() if line.strip()]


def save_uploads(files: Iterable) -> list[str]:
    UPLOAD_DIR.mkdir(exist_ok=True)
    paths = []
    for file in files:
        path = UPLOAD_DIR / file.name
        path.write_bytes(file.getbuffer())
        paths.append(str(path))
    return paths


def source_preview(path: str) -> str:
    display_path = Path(path)
    try:
        return str(display_path.relative_to(APP_DIR))
    except ValueError:
        return str(display_path)


def apply_theme() -> None:
    st.markdown(
        """
        <style>
        :root {
            --rag-ink: #1f2937;
            --rag-muted: #64748b;
            --rag-line: #d9e2ec;
            --rag-soft: #f6f8fb;
            --rag-accent: #0f766e;
        }
        .main .block-container {
            max-width: 1240px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        h1, h2, h3 {
            letter-spacing: 0;
            color: var(--rag-ink);
        }
        [data-testid="stSidebar"] {
            background: #f8fafc;
            border-right: 1px solid var(--rag-line);
        }
        div[data-testid="stMetric"] {
            background: var(--rag-soft);
            border: 1px solid var(--rag-line);
            border-radius: 8px;
            padding: 0.85rem 1rem;
        }
        div.stButton > button:first-child {
            width: 100%;
            border-radius: 8px;
            border: 1px solid var(--rag-accent);
            background: var(--rag-accent);
            color: white;
            font-weight: 650;
        }
        div.stButton > button:first-child:hover {
            border-color: #115e59;
            background: #115e59;
            color: white;
        }
        .source-chip {
            display: inline-block;
            margin: 0 0.35rem 0.35rem 0;
            padding: 0.2rem 0.5rem;
            border: 1px solid var(--rag-line);
            border-radius: 999px;
            color: var(--rag-muted);
            background: white;
            font-size: 0.82rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sources(paths: list[str]) -> None:
    if not paths:
        st.caption("No local files discovered.")
        return

    chips = "".join(
        f'<span class="source-chip">{source_preview(path)}</span>' for path in paths[:12]
    )
    st.markdown(chips, unsafe_allow_html=True)
    if len(paths) > 12:
        st.caption(f"{len(paths) - 12} more local files available.")


def render_langgraph_studio_help() -> None:
    with st.expander("LangGraph Studio", expanded=False):
        st.write("Run the Studio server from this project folder:")
        st.code(
            "uv run langgraph dev --config langgraph.json",
            language="powershell",
        )
        st.write("After the server starts, open the local Studio URL shown in the terminal.")
        st.link_button("Open LangGraph Studio", LANGGRAPH_STUDIO_URL)
        st.caption(f"Config: {LANGGRAPH_CONFIG}")


def render_technology_summary() -> None:
    st.subheader("Enhanced Technologies")
    cols = st.columns(4)
    technologies = [
        ("LangGraph", "stateful graph orchestration"),
        ("LangChain", "document loading and retrieval"),
        ("Groq", "fast LLM inference"),
        ("Hugging Face", "sentence-transformer embeddings"),
        ("FAISS", "local vector search"),
        ("Tavily", "live web search"),
        ("YouTube", "transcript-based retrieval"),
        ("Wikipedia", "encyclopedic context"),
        ("arXiv", "research paper context"),
        ("PyMuPDF", "PDF ingestion"),
        ("Streamlit", "interactive GUI"),
        ("LangSmith", "optional tracing"),
    ]
    for index, (name, detail) in enumerate(technologies):
        with cols[index % len(cols)]:
            st.markdown(f"**{name}**")
            st.caption(detail)


def build_state(
    question: str,
    source_dir: str,
    uploaded_paths: list[str],
    web_urls: list[str],
    youtube_urls: list[str],
    use_web_search: bool,
    web_search_max_results: int,
    use_wikipedia: bool,
    use_arxiv: bool,
    max_attempts: int,
) -> dict:
    local_paths = discover_local_sources(source_dir)
    local_paths.extend(uploaded_paths)

    return {
        "question": question,
        "source_dir": source_dir,
        "local_paths": local_paths,
        "web_urls": web_urls,
        "youtube_urls": youtube_urls,
        "use_web_search": use_web_search,
        "web_search_max_results": web_search_max_results,
        "use_wikipedia": use_wikipedia,
        "use_arxiv": use_arxiv,
        "max_attempts": max_attempts,
    }


def render_result(result: dict) -> None:
    metrics = [
        ("Local docs", result.get("local_doc_count", 0)),
        ("Web pages", result.get("web_doc_count", 0)),
        ("YouTube docs", result.get("youtube_doc_count", 0)),
        ("Search results", result.get("web_search_result_count", 0)),
        ("Attempts", result.get("attempts", 0)),
        ("Verified", "Yes" if result.get("verified") else "No"),
    ]
    columns = st.columns(len(metrics))
    for column, (label, value) in zip(columns, metrics):
        column.metric(label, value)

    answer_tab, plan_tab, evidence_tab, reflection_tab, warnings_tab = st.tabs(
        ["Answer", "Plan", "Evidence", "Reflection", "Warnings"]
    )

    with answer_tab:
        st.markdown(result.get("answer", ""))

    with plan_tab:
        sub_questions = result.get("sub_questions", [])
        if sub_questions:
            for index, item in enumerate(sub_questions, start=1):
                st.write(f"{index}. {item}")
        if result.get("refined_question"):
            st.divider()
            st.write("Refined query")
            st.code(result["refined_question"], language="text")

    with evidence_tab:
        docs = result.get("retrieved_docs", [])
        st.write(f"Retrieved document chunks: {len(docs)}")
        for index, doc in enumerate(docs[:8], start=1):
            source = doc.metadata.get("source") or doc.metadata.get("title") or "unknown"
            with st.expander(f"Document {index}: {source}", expanded=index == 1):
                st.caption(str(doc.metadata))
                st.write(doc.page_content[:2500])

        if result.get("web_search_context"):
            with st.expander("Web search context"):
                st.write(result["web_search_context"][:5000])
        if result.get("wiki_context"):
            with st.expander("Wikipedia context"):
                st.write(result["wiki_context"][:5000])
        if result.get("arxiv_context"):
            with st.expander("arXiv context"):
                st.write(result["arxiv_context"][:5000])

    with reflection_tab:
        st.write(result.get("reflection", "No reflection returned."))

    with warnings_tab:
        errors = result.get("errors", [])
        if errors:
            for error in errors:
                st.warning(error)
        else:
            st.success("No retrieval warnings.")


def main() -> None:
    st.set_page_config(
        page_title="Autonomous RAG System",
        page_icon=None,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_theme()

    with st.sidebar:
        st.header("Sources")
        source_dir = st.text_input("Local source folder", value=str(DEFAULT_SOURCE_DIR))
        render_sources(discover_local_sources(source_dir))

        uploaded_files = st.file_uploader(
            "Add files",
            type=SUPPORTED_UPLOAD_EXTENSIONS,
            accept_multiple_files=True,
        )
        web_url_text = st.text_area(
            "Web page URLs",
            placeholder="https://example.com/article\nhttps://example.com/report",
            height=96,
        )
        youtube_url_text = st.text_area(
            "YouTube URLs",
            placeholder="https://www.youtube.com/watch?v=VIDEO_ID",
            height=96,
        )

        st.header("Retrieval")
        use_web_search = st.toggle("Web search", value=True)
        web_search_max_results = st.slider("Search results", 1, 8, 3)
        use_wikipedia = st.toggle("Wikipedia", value=True)
        use_arxiv = st.toggle("arXiv", value=True)
        max_attempts = st.slider("Reflection attempts", 1, 4, 2)

    st.title("Autonomous RAG System")
    render_technology_summary()
    render_langgraph_studio_help()

    question = st.text_area(
        "Question",
        value="How do autonomous RAG agents combine planning, retrieval, and self-reflection?",
        height=110,
    )

    run = st.button("Run autonomous retrieval", type="primary")

    if run:
        if not question.strip():
            st.error("Enter a question before running retrieval.")
            return

        uploaded_paths = save_uploads(uploaded_files or [])
        state = build_state(
            question=question.strip(),
            source_dir=source_dir,
            uploaded_paths=uploaded_paths,
            web_urls=split_lines(web_url_text),
            youtube_urls=split_lines(youtube_url_text),
            use_web_search=use_web_search,
            web_search_max_results=web_search_max_results,
            use_wikipedia=use_wikipedia,
            use_arxiv=use_arxiv,
            max_attempts=max_attempts,
        )

        with st.status("Running graph", expanded=True) as status:
            st.write("Loading sources and planning retrieval.")
            result = graph.invoke(state)
            status.update(label="Graph run complete", state="complete")

        st.session_state["last_result"] = result

    if "last_result" in st.session_state:
        render_result(st.session_state["last_result"])


if __name__ == "__main__":
    main()
