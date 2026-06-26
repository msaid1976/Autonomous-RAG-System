import os
from pathlib import Path
from typing import List, TypedDict

os.environ.setdefault("USER_AGENT", "autonomous-rag-system/1.0")

from dotenv import load_dotenv
from langchain_community.document_loaders import (
    PyMuPDFLoader,
    TextLoader,
    WebBaseLoader,
    YoutubeLoader,
)
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_tavily import TavilySearch
from langgraph.graph import END, START, StateGraph


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

SUPPORTED_EXTENSIONS = {
    ".txt",
    ".text",
    ".pdf",
    ".md",
    ".markdown",
    ".csv",
    ".json",
    ".html",
}
DEFAULT_SOURCE_DIR = BASE_DIR / os.getenv(
    "AUTONOMOUS_RAG_SOURCE_DIR", "document_sources"
)

_llm = None
_embedding = None


class AutonomousRAGState(TypedDict, total=False):
    question: str
    source_dir: str
    local_paths: List[str]
    web_urls: List[str]
    youtube_urls: List[str]
    use_wikipedia: bool
    use_arxiv: bool
    use_web_search: bool
    web_search_max_results: int
    max_attempts: int
    sub_questions: List[str]
    refined_question: str
    local_doc_count: int
    web_doc_count: int
    youtube_doc_count: int
    retrieved_docs: List[Document]
    wiki_context: str
    arxiv_context: str
    web_search_context: str
    web_search_result_count: int
    answer: str
    reflection: str
    verified: bool
    attempts: int
    errors: List[str]


def get_llm():
    global _llm
    if _llm is None:
        from langchain_groq import ChatGroq

        _llm = ChatGroq(model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"))
    return _llm


def get_embedding():
    global _embedding
    if _embedding is None:
        from langchain_huggingface import HuggingFaceEmbeddings

        _embedding = HuggingFaceEmbeddings(
            model_name=os.getenv(
                "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            )
        )
    return _embedding


def load_one_source(source: str) -> List[Document]:
    if source.startswith(("http://", "https://")):
        return WebBaseLoader(source).load()

    path = Path(source).expanduser()
    if not path.is_absolute():
        path = BASE_DIR / path

    suffix = path.suffix.lower()
    if suffix in {".txt", ".text", ".csv", ".json", ".html"}:
        return TextLoader(str(path), encoding="utf-8").load()
    if suffix == ".pdf":
        return PyMuPDFLoader(str(path)).load()
    if suffix in {".md", ".markdown"}:
        return TextLoader(str(path), encoding="utf-8").load()
    raise ValueError(f"Unsupported source extension: {path}")


def load_youtube_source(url: str) -> List[Document]:
    return YoutubeLoader.from_youtube_url(
        url,
        add_video_info=True,
        language=["en"],
        continue_on_failure=True,
        chunk_size_seconds=120,
    ).load()


def parse_env_list(name: str) -> List[str]:
    raw_value = os.getenv(name, "")
    return [item.strip() for item in raw_value.split(",") if item.strip()]


def discover_local_sources(source_dir: str | Path | None = None) -> List[str]:
    root = Path(source_dir or DEFAULT_SOURCE_DIR).expanduser()
    if not root.is_absolute():
        root = BASE_DIR / root
    if not root.exists():
        return []

    return [
        str(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]


def format_docs(docs: List[Document], limit: int = 12) -> str:
    snippets = []
    for index, doc in enumerate(docs[:limit], start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        label = f"{source}" if page is None else f"{source} page {page}"
        snippets.append(f"[Local/Web/YouTube Doc {index}: {label}]\n{doc.page_content}")
    return "\n\n".join(snippets)


def format_web_search_results(raw_result) -> tuple[str, int]:
    if isinstance(raw_result, str):
        return raw_result, 1 if raw_result.strip() else 0

    if isinstance(raw_result, list):
        results = raw_result
        answer = ""
    elif isinstance(raw_result, dict):
        results = raw_result.get("results", [])
        answer = raw_result.get("answer", "")
    else:
        return str(raw_result), 1

    snippets = []
    if answer:
        snippets.append(f"[Web Search Answer]\n{answer}")

    for index, item in enumerate(results, start=1):
        if isinstance(item, str):
            snippets.append(f"[Web Search Result {index}]\n{item}")
            continue

        title = item.get("title", "Untitled")
        url = item.get("url", "unknown")
        content = item.get("content") or item.get("raw_content") or ""
        snippets.append(f"[Web Search Result {index}: {title}]\nURL: {url}\n{content}")

    return "\n\n".join(snippets), len(results)


def load_sources(state: AutonomousRAGState) -> AutonomousRAGState:
    errors = list(state.get("errors", []))
    local_paths = state.get("local_paths")
    if local_paths is None:
        local_paths = parse_env_list("AUTONOMOUS_RAG_LOCAL_PATHS")
    if not local_paths:
        local_paths = discover_local_sources(state.get("source_dir"))

    web_urls = state.get("web_urls")
    if web_urls is None:
        web_urls = parse_env_list("AUTONOMOUS_RAG_WEB_URLS")

    youtube_urls = state.get("youtube_urls")
    if youtube_urls is None:
        youtube_urls = parse_env_list("AUTONOMOUS_RAG_YOUTUBE_URLS")

    local_docs: List[Document] = []
    web_docs: List[Document] = []
    youtube_docs: List[Document] = []
    for path in local_paths:
        try:
            local_docs.extend(load_one_source(path))
        except Exception as exc:
            errors.append(f"Local source failed ({path}): {exc}")

    for url in web_urls:
        try:
            web_docs.extend(load_one_source(url))
        except Exception as exc:
            errors.append(f"Web source failed ({url}): {exc}")

    for url in youtube_urls:
        try:
            youtube_docs.extend(load_youtube_source(url))
        except Exception as exc:
            errors.append(f"YouTube source failed ({url}): {exc}")

    all_docs = local_docs + web_docs + youtube_docs
    return {
        **state,
        "retrieved_docs": all_docs,
        "local_doc_count": len(local_docs),
        "web_doc_count": len(web_docs),
        "youtube_doc_count": len(youtube_docs),
        "errors": errors,
        "attempts": state.get("attempts", 0),
        "max_attempts": state.get("max_attempts", 2),
        "use_wikipedia": state.get("use_wikipedia", True),
        "use_arxiv": state.get("use_arxiv", True),
        "use_web_search": state.get("use_web_search", True),
        "web_search_max_results": state.get("web_search_max_results", 3),
    }


def plan_query(state: AutonomousRAGState) -> AutonomousRAGState:
    question = state["question"]
    prompt = f"""
Break this research question into 2-4 focused retrieval sub-questions.
Keep each sub-question short and searchable.

Question: {question}

Sub-questions:
"""
    result = get_llm().invoke(prompt).content
    sub_questions = [
        line.strip("-0123456789. ").strip()
        for line in result.splitlines()
        if line.strip()
    ]
    return {**state, "sub_questions": sub_questions[:4] or [question]}


def retrieve_vector_context(state: AutonomousRAGState) -> AutonomousRAGState:
    docs = state.get("retrieved_docs", [])
    if not docs:
        return state

    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
    vectorstore = FAISS.from_documents(chunks, get_embedding())
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    queries = state.get("sub_questions") or [state["question"]]
    if state.get("refined_question"):
        queries = [state["refined_question"]] + queries

    selected: List[Document] = []
    for query in queries:
        selected.extend(retriever.invoke(query))

    return {**state, "retrieved_docs": selected}


def retrieve_web_search(state: AutonomousRAGState) -> AutonomousRAGState:
    if not state.get("use_web_search", True):
        return {**state, "web_search_context": "", "web_search_result_count": 0}

    try:
        query = state.get("refined_question") or state["question"]
        tool = TavilySearch(
            max_results=state.get("web_search_max_results", 3),
            search_depth=os.getenv("TAVILY_SEARCH_DEPTH", "basic"),
            include_answer=True,
            include_raw_content="text",
        )
        raw_result = tool.invoke({"query": query})
        context, count = format_web_search_results(raw_result)
        return {
            **state,
            "web_search_context": context,
            "web_search_result_count": count,
        }
    except Exception as exc:
        errors = list(state.get("errors", []))
        errors.append(f"Web search retrieval failed: {exc}")
        return {
            **state,
            "web_search_context": "",
            "web_search_result_count": 0,
            "errors": errors,
        }


def retrieve_wikipedia(state: AutonomousRAGState) -> AutonomousRAGState:
    if not state.get("use_wikipedia", True):
        return {**state, "wiki_context": ""}
    try:
        tool = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=2))
        return {**state, "wiki_context": tool.invoke(state.get("refined_question") or state["question"])}
    except Exception as exc:
        errors = list(state.get("errors", []))
        errors.append(f"Wikipedia retrieval failed: {exc}")
        return {**state, "wiki_context": "", "errors": errors}


def retrieve_arxiv(state: AutonomousRAGState) -> AutonomousRAGState:
    if not state.get("use_arxiv", True):
        return {**state, "arxiv_context": ""}
    try:
        arxiv = ArxivAPIWrapper(top_k_results=2, doc_content_chars_max=5000)
        return {**state, "arxiv_context": arxiv.run(state.get("refined_question") or state["question"])}
    except Exception as exc:
        errors = list(state.get("errors", []))
        errors.append(f"arXiv retrieval failed: {exc}")
        return {**state, "arxiv_context": "", "errors": errors}


def synthesize_answer(state: AutonomousRAGState) -> AutonomousRAGState:
    context = f"""
[Local files, fixed web URLs, and YouTube transcripts]
{format_docs(state.get("retrieved_docs", []))}

[Web search]
{state.get("web_search_context", "")}

[Wikipedia]
{state.get("wiki_context", "")}

[arXiv]
{state.get("arxiv_context", "")}
"""
    prompt = f"""
You are an autonomous RAG research assistant.
Use the retrieved evidence to answer the question. Synthesize across sources,
call out disagreements or uncertainty, and cite source labels when useful.

Question: {state["question"]}

Retrieval plan:
{chr(10).join("- " + q for q in state.get("sub_questions", []))}

Context:
{context}

Final answer:
"""
    answer = get_llm().invoke(prompt).content.strip()
    return {**state, "answer": answer, "attempts": state.get("attempts", 0) + 1}


def reflect_on_answer(state: AutonomousRAGState) -> AutonomousRAGState:
    prompt = f"""
Evaluate whether this answer is complete, grounded in the retrieved context,
and directly responsive to the original question.

Question: {state["question"]}
Answer: {state.get("answer", "")}

Respond in this exact shape:
Verdict: YES or NO
Feedback: one short paragraph
"""
    reflection = get_llm().invoke(prompt).content.strip()
    verified = "verdict: yes" in reflection.lower()
    return {**state, "reflection": reflection, "verified": verified}


def refine_query(state: AutonomousRAGState) -> AutonomousRAGState:
    prompt = f"""
The current answer needs more evidence. Write one improved search query that
will retrieve missing details.

Original question: {state["question"]}
Sub-questions: {state.get("sub_questions", [])}
Reflection: {state.get("reflection", "")}
"""
    refined = get_llm().invoke(prompt).content.strip().splitlines()[0]
    return {**state, "refined_question": refined}


def route_after_reflection(state: AutonomousRAGState) -> str:
    if state.get("verified") or state.get("attempts", 0) >= state.get("max_attempts", 2):
        return "finalize"
    return "refine_query"


def finalize(state: AutonomousRAGState) -> AutonomousRAGState:
    return state


def build_graph():
    builder = StateGraph(AutonomousRAGState)

    builder.add_node("load_sources", load_sources)
    builder.add_node("plan_query", plan_query)
    builder.add_node("retrieve_vector_context", retrieve_vector_context)
    builder.add_node("retrieve_web_search", retrieve_web_search)
    builder.add_node("retrieve_wikipedia", retrieve_wikipedia)
    builder.add_node("retrieve_arxiv", retrieve_arxiv)
    builder.add_node("synthesize_answer", synthesize_answer)
    builder.add_node("reflect_on_answer", reflect_on_answer)
    builder.add_node("refine_query", refine_query)
    builder.add_node("finalize", finalize)

    builder.add_edge(START, "load_sources")
    builder.add_edge("load_sources", "plan_query")
    builder.add_edge("plan_query", "retrieve_vector_context")
    builder.add_edge("retrieve_vector_context", "retrieve_web_search")
    builder.add_edge("retrieve_web_search", "retrieve_wikipedia")
    builder.add_edge("retrieve_wikipedia", "retrieve_arxiv")
    builder.add_edge("retrieve_arxiv", "synthesize_answer")
    builder.add_edge("synthesize_answer", "reflect_on_answer")
    builder.add_conditional_edges(
        "reflect_on_answer",
        route_after_reflection,
        {"refine_query": "refine_query", "finalize": "finalize"},
    )
    builder.add_edge("refine_query", "retrieve_vector_context")
    builder.add_edge("finalize", END)

    return builder.compile()


graph = build_graph()


if __name__ == "__main__":
    result = graph.invoke(
        {
            "question": "How do autonomous RAG agents combine planning, retrieval, and self-reflection?",
            "max_attempts": 2,
        }
    )
    print(result["answer"])
    print("\nReflection:", result.get("reflection"))
