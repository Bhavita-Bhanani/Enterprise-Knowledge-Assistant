"""
Enterprise Knowledge Assistant (RAG) — Streamlit + FAISS + Groq
Deployable directly on Streamlit Community Cloud (share.streamlit.io) via GitHub.
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import streamlit as st
from docx import Document as DocxDocument
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
FALLBACK_MESSAGE = "I cannot find the intended information from the uploaded documents"
INDEX_DIR = Path("faiss_index")
MANIFEST_FILE = INDEX_DIR / "manifest.json"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Groq model options (defaults use active self-serve models; legacy Llama IDs
# remain selectable for Enterprise accounts with committed-spend contracts).
GROQ_MODELS: Dict[str, str] = {
    "openai/gpt-oss-20b (Fast · Active)": "openai/gpt-oss-20b",
    "openai/gpt-oss-120b (Reasoning · Active)": "openai/gpt-oss-120b",
    "llama-3.1-8b-instant (Enterprise / Legacy)": "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile (Enterprise / Legacy)": "llama-3.3-70b-versatile",
}

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
TOP_K = 4

# ---------------------------------------------------------------------------
# Page Setup & Minimal Neutral Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Enterprise Knowledge Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --bg-page: #F7F7F8;
        --bg-card: #FFFFFF;
        --bg-subtle: #F4F4F5;
        --border-subtle: #E4E4E7;
        --border-input: #D4D4D8;
        --text-primary: #18181B;
        --text-secondary: #52525B;
        --text-muted: #71717A;
        --accent: #3F3F46;
    }

    /* Force consistent light neutral theme regardless of browser dark mode */
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    header[data-testid="stHeader"],
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div {
        background-color: var(--bg-page) !important;
        color: var(--text-primary) !important;
    }

    section[data-testid="stSidebar"],
    section[data-testid="stSidebar"] > div {
        background-color: var(--bg-card) !important;
        border-right: 1px solid var(--border-subtle);
        color: var(--text-primary) !important;
    }

    /* Headings, labels, paragraphs, markdown, and help icons */
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] div[data-testid="stWidgetLabel"] p,
    [data-testid="stMain"] h1,
    [data-testid="stMain"] h2,
    [data-testid="stMain"] h3,
    [data-testid="stMain"] p,
    [data-testid="stMain"] label {
        color: var(--text-primary) !important;
    }

    /* Help (?) tooltip icons */
    [data-testid="stTooltipIcon"] svg,
    section[data-testid="stSidebar"] [data-testid="stTooltipIcon"] {
        color: var(--text-muted) !important;
        fill: var(--text-muted) !important;
    }

    /* Text inputs, password inputs & selectboxes */
    [data-testid="stTextInput"] input,
    [data-testid="stTextInput"] > div > div,
    [data-baseweb="input"],
    [data-baseweb="input"] input,
    [data-baseweb="select"] > div {
        background-color: var(--bg-card) !important;
        color: var(--text-primary) !important;
        border-color: var(--border-input) !important;
    }

    [data-baseweb="select"] span,
    [data-baseweb="select"] svg,
    [data-testid="stTextInput"] button svg {
        color: var(--text-primary) !important;
        fill: var(--text-primary) !important;
    }

    /* Dropdown popover menu */
    ul[role="listbox"],
    ul[role="listbox"] li,
    div[data-baseweb="popover"] > div {
        background-color: var(--bg-card) !important;
        color: var(--text-primary) !important;
    }
    ul[role="listbox"] li:hover {
        background-color: var(--bg-subtle) !important;
    }

    /* File uploader */
    [data-testid="stFileUploader"] section,
    [data-testid="stFileUploaderDropzone"] {
        background-color: var(--bg-subtle) !important;
        border: 1px dashed var(--border-input) !important;
        color: var(--text-primary) !important;
    }
    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzone"] span,
    [data-testid="stFileUploaderDropzone"] div {
        color: var(--text-secondary) !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        background-color: var(--bg-card) !important;
        color: var(--text-primary) !important;
        border: 1px solid var(--border-input) !important;
    }

    /* Secondary buttons (e.g. Clear) */
    button[kind="secondary"] {
        background-color: var(--bg-card) !important;
        color: var(--text-primary) !important;
        border: 1px solid var(--border-input) !important;
    }
    button[kind="secondary"]:hover {
        background-color: var(--bg-subtle) !important;
    }

    /* Chat input bar */
    [data-testid="stChatInput"] {
        background-color: var(--bg-card) !important;
        border: 1px solid var(--border-input) !important;
        border-radius: 10px !important;
    }
    [data-testid="stChatInput"] textarea {
        background-color: var(--bg-card) !important;
        color: var(--text-primary) !important;
    }
    [data-testid="stChatInput"] textarea::placeholder {
        color: var(--text-muted) !important;
    }
    [data-testid="stChatInput"] button {
        background-color: var(--bg-subtle) !important;
        color: var(--text-primary) !important;
    }

    /* Chat messages & expanders */
    [data-testid="stChatMessage"] {
        background-color: var(--bg-card) !important;
        border: 1px solid var(--border-subtle);
        border-radius: 10px;
    }
    [data-testid="stExpander"] details {
        background-color: var(--bg-card) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 8px;
    }
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary span {
        color: var(--text-primary) !important;
    }

    /* Dividers */
    hr {
        border-color: var(--border-subtle) !important;
    }

    .app-header {
        padding: 0.75rem 0 1.25rem 0;
        border-bottom: 1px solid var(--border-subtle);
        margin-bottom: 1.25rem;
    }
    .app-header h1 {
        font-size: 1.6rem;
        font-weight: 600;
        color: var(--text-primary) !important;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .app-header p {
        font-size: 0.92rem;
        color: var(--text-secondary) !important;
        margin: 0.35rem 0 0 0;
    }

    .meta-chip {
        display: inline-block;
        background-color: var(--bg-subtle);
        border: 1px solid var(--border-subtle);
        color: var(--text-secondary) !important;
        border-radius: 6px;
        padding: 0.15rem 0.5rem;
        font-size: 0.78rem;
        margin-right: 0.35rem;
        margin-bottom: 0.35rem;
    }

    .verbatim-box {
        background-color: #FAFAFA;
        border-left: 3px solid #A1A1AA;
        border-top: 1px solid var(--border-subtle);
        border-right: 1px solid var(--border-subtle);
        border-bottom: 1px solid var(--border-subtle);
        border-radius: 0 6px 6px 0;
        padding: 0.75rem 0.9rem;
        font-size: 0.88rem;
        line-height: 1.5;
        color: #27272A !important;
        white-space: pre-wrap;
    }

    .status-card {
        background-color: var(--bg-subtle);
        border: 1px solid var(--border-subtle);
        border-radius: 8px;
        padding: 0.65rem 0.8rem;
        font-size: 0.82rem;
        color: var(--text-secondary) !important;
        margin-top: 0.5rem;
    }
    .status-card strong {
        color: var(--text-primary) !important;
    }
    .status-card code {
        background-color: var(--bg-card) !important;
        color: var(--text-primary) !important;
        border: 1px solid var(--border-subtle);
        border-radius: 4px;
        padding: 0.1rem 0.35rem;
        font-size: 0.78rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers: Hashing, Metadata Extraction & Persistence
# ---------------------------------------------------------------------------
def compute_file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_year(text: str, filename: str, pdf_meta_date: Optional[str] = None) -> str:
    """Best-effort year detection from PDF metadata, filename, or opening text."""
    if pdf_meta_date:
        match = re.search(r"(19|20)\d{2}", str(pdf_meta_date))
        if match:
            return match.group(0)
    match = re.search(r"(19|20)\d{2}", filename)
    if match:
        return match.group(0)
    match = re.search(r"\b(19|20)\d{2}\b", text[:2000])
    if match:
        return match.group(0)
    return "Unknown"


def detect_heading(text: str, fallback: str = "General") -> str:
    """Detect the most likely section or heading from a text block."""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or len(line) < 3 or len(line) > 100:
            continue
        # Markdown heading
        if line.startswith("#"):
            return line.lstrip("#").strip()
        # Numbered section heading e.g. "1. Introduction", "2.3 Leave Policy"
        if re.match(r"^\d+(\.\d+)*\.?\s+[A-Z][A-Za-z0-9\s,&:/\-]+$", line):
            return line
        # Short ALL-CAPS heading
        if line.isupper() and len(line.split()) <= 10 and any(c.isalpha() for c in line):
            return line.title()
    return fallback


def load_manifest() -> Dict:
    if MANIFEST_FILE.exists():
        try:
            return json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"files": {}, "documents": [], "sections": [], "total_chunks": 0}


def save_manifest(manifest: Dict) -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_FILE.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def load_faiss_index(embeddings: HuggingFaceEmbeddings) -> Optional[FAISS]:
    if (INDEX_DIR / "index.faiss").exists() and (INDEX_DIR / "index.pkl").exists():
        try:
            return FAISS.load_local(
                str(INDEX_DIR),
                embeddings,
                allow_dangerous_deserialization=True,
            )
        except Exception as exc:
            st.warning(f"Could not load existing FAISS index: {exc}")
    return None


def clear_index() -> None:
    if INDEX_DIR.exists():
        for item in INDEX_DIR.iterdir():
            item.unlink(missing_ok=True)
    st.session_state.vectorstore = None
    st.session_state.manifest = {
        "files": {},
        "documents": [],
        "sections": [],
        "total_chunks": 0,
    }
    st.session_state.messages = []


# ---------------------------------------------------------------------------
# Document Parsing & Chunking with Rich Metadata
# ---------------------------------------------------------------------------
def parse_uploaded_file(name: str, data: bytes) -> List[Document]:
    """Parse PDF, DOCX, TXT, or MD into LangChain Documents with metadata."""
    ext = Path(name).suffix.lower()
    raw_docs: List[Document] = []
    current_section = "General"

    if ext == ".pdf":
        reader = PdfReader(BytesIO(data))
        pdf_date = None
        if reader.metadata:
            pdf_date = reader.metadata.get("/CreationDate") or reader.metadata.get("/ModDate")
        full_preview = ""
        if reader.pages:
            full_preview = reader.pages[0].extract_text() or ""
        doc_year = extract_year(full_preview, name, pdf_date)

        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            current_section = detect_heading(text, fallback=current_section)
            raw_docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": name,
                        "page": idx,
                        "year": doc_year,
                        "section": current_section,
                    },
                )
            )

    elif ext == ".docx":
        docx_file = DocxDocument(BytesIO(data))
        paragraphs_text = []
        buffer: List[str] = []
        page_approx = 1
        char_count = 0

        for para in docx_file.paragraphs:
            text = para.text.strip()
            if not text:
                continue
            paragraphs_text.append(text)
            is_heading = para.style and "heading" in para.style.name.lower()

            if is_heading:
                if buffer:
                    block = "\n".join(buffer)
                    raw_docs.append(
                        Document(
                            page_content=block,
                            metadata={
                                "source": name,
                                "page": page_approx,
                                "year": "Unknown",
                                "section": current_section,
                            },
                        )
                    )
                    buffer = []
                current_section = text
                buffer.append(text)
            else:
                buffer.append(text)

            char_count += len(text)
            if char_count > 2500:
                page_approx += 1
                char_count = 0

        if buffer:
            raw_docs.append(
                Document(
                    page_content="\n".join(buffer),
                    metadata={
                        "source": name,
                        "page": page_approx,
                        "year": "Unknown",
                        "section": current_section,
                    },
                )
            )

        doc_year = extract_year("\n".join(paragraphs_text[:40]), name)
        for d in raw_docs:
            d.metadata["year"] = doc_year

    elif ext in {".txt", ".md"}:
        text = data.decode("utf-8", errors="ignore").strip()
        if text:
            doc_year = extract_year(text, name)
            # Split by markdown headings if present, otherwise treat as single doc
            blocks = re.split(r"(?m)^(?=#+\s+)", text)
            for idx, block in enumerate(blocks, start=1):
                clean = block.strip()
                if not clean:
                    continue
                current_section = detect_heading(clean, fallback=current_section)
                raw_docs.append(
                    Document(
                        page_content=clean,
                        metadata={
                            "source": name,
                            "page": idx if len(blocks) > 1 else 1,
                            "year": doc_year,
                            "section": current_section,
                        },
                    )
                )

    return raw_docs


def index_documents(uploaded_files, embeddings: HuggingFaceEmbeddings) -> Tuple[int, int]:
    """Incrementally analyze, chunk, embed, and persist new files into FAISS."""
    manifest = st.session_state.manifest
    vectorstore: Optional[FAISS] = st.session_state.vectorstore
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    new_chunks: List[Document] = []
    added_files = 0
    skipped_files = 0

    for uf in uploaded_files:
        raw_bytes = uf.getvalue()
        file_hash = compute_file_hash(raw_bytes)
        if file_hash in manifest["files"]:
            skipped_files += 1
            continue

        docs = parse_uploaded_file(uf.name, raw_bytes)
        if not docs:
            continue

        chunks = splitter.split_documents(docs)
        for c_idx, chunk in enumerate(chunks, start=1):
            # Re-check heading inside each chunk for tighter section granularity
            detected = detect_heading(chunk.page_content, fallback=chunk.metadata["section"])
            chunk.metadata["section"] = detected
            chunk.metadata["chunk_id"] = f"{uf.name}::p{chunk.metadata['page']}::c{c_idx}"
            if detected not in manifest["sections"]:
                manifest["sections"].append(detected)

        new_chunks.extend(chunks)
        manifest["files"][file_hash] = {
            "name": uf.name,
            "chunks": len(chunks),
            "year": docs[0].metadata.get("year", "Unknown"),
        }
        if uf.name not in manifest["documents"]:
            manifest["documents"].append(uf.name)
        added_files += 1

    if new_chunks:
        if vectorstore is None:
            vectorstore = FAISS.from_documents(new_chunks, embeddings)
        else:
            vectorstore.add_documents(new_chunks)

        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        vectorstore.save_local(str(INDEX_DIR))
        manifest["total_chunks"] = manifest.get("total_chunks", 0) + len(new_chunks)
        manifest["documents"].sort()
        manifest["sections"].sort()
        save_manifest(manifest)

        st.session_state.vectorstore = vectorstore
        st.session_state.manifest = manifest

    return added_files, skipped_files


# ---------------------------------------------------------------------------
# Retrieval & Grounded Answer Generation
# ---------------------------------------------------------------------------
def retrieve_filtered_chunks(
    vectorstore: FAISS,
    query: str,
    filter_choice: str,
    k: int = TOP_K,
) -> List[Tuple[Document, float]]:
    """Search FAISS and apply sidebar filter by document or section/heading."""
    # Fetch a wider pool when filtering so enough matching chunks survive.
    fetch_k = k if filter_choice == "All Documents" else max(k * 8, 40)
    results = vectorstore.similarity_search_with_score(query, k=fetch_k)

    filtered: List[Tuple[Document, float]] = []
    for doc, score in results:
        if filter_choice == "All Documents":
            filtered.append((doc, score))
        elif filter_choice.startswith("Document: "):
            target = filter_choice.removeprefix("Document: ")
            if doc.metadata.get("source") == target:
                filtered.append((doc, score))
        elif filter_choice.startswith("Section: "):
            target = filter_choice.removeprefix("Section: ")
            if doc.metadata.get("section") == target:
                filtered.append((doc, score))

        if len(filtered) >= k:
            break

    return filtered


def generate_grounded_answer(
    api_key: str,
    model_id: str,
    query: str,
    retrieved: List[Tuple[Document, float]],
) -> str:
    """Ask Groq strictly using retrieved excerpts; refuse synthesis/guessing."""
    if not retrieved:
        return FALLBACK_MESSAGE

    context_blocks = []
    for i, (doc, _score) in enumerate(retrieved, start=1):
        meta = doc.metadata
        context_blocks.append(
            f"[Excerpt {i}]\n"
            f"Source: {meta.get('source', 'Unknown')} | "
            f"Page: {meta.get('page', 'N/A')} | "
            f"Year: {meta.get('year', 'Unknown')} | "
            f"Section: {meta.get('section', 'General')}\n"
            f"Text:\n{doc.page_content}"
        )

    context_str = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "You are a strict enterprise knowledge assistant.\n"
        "Answer the user's question USING ONLY the provided document excerpts below.\n"
        "Rules:\n"
        "1. Do NOT use outside knowledge, guess, infer unstated facts, or synthesize beyond the text.\n"
        f"2. If the answer is NOT explicitly present in the excerpts, respond with ONLY this exact sentence:\n"
        f'"{FALLBACK_MESSAGE}"\n'
        "3. When answering, be concise, accurate, and cite the source metadata "
        "(Source filename, Page number, Year, Section) inline."
    )

    user_prompt = f"Document Excerpts:\n{context_str}\n\nQuestion: {query}\n\nAnswer:"

    llm = ChatGroq(
        api_key=api_key,
        model=model_id,
        temperature=0.0,
    )
    response = llm.invoke(
        [
            ("system", system_prompt),
            ("human", user_prompt),
        ]
    )
    return response.content.strip()


# ---------------------------------------------------------------------------
# Session Initialization
# ---------------------------------------------------------------------------
if "manifest" not in st.session_state:
    st.session_state.manifest = load_manifest()

if "embeddings" not in st.session_state:
    st.session_state.embeddings = get_embeddings()

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = load_faiss_index(st.session_state.embeddings)

if "messages" not in st.session_state:
    st.session_state.messages = []


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Configuration")

    default_key = ""
    try:
        default_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        default_key = os.getenv("GROQ_API_KEY", "")

    groq_api_key = st.text_input(
        "Groq API Key",
        value=default_key,
        type="password",
        placeholder="gsk_...",
        help="Set GROQ_API_KEY in Streamlit Cloud Secrets or paste it here.",
    )

    model_label = st.selectbox(
        "Groq Model",
        options=list(GROQ_MODELS.keys()),
        index=0,
        help="Switch models instantly without modifying the code.",
    )
    selected_model = GROQ_MODELS[model_label]

    st.divider()
    st.markdown("### Knowledge Base")

    uploaded_files = st.file_uploader(
        "Upload Documents",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
        help="PDF, DOCX, TXT, and MD files are supported.",
    )

    col_idx, col_clr = st.columns([2, 1])
    with col_idx:
        if st.button("Analyze & Index", type="primary", use_container_width=True):
            if not uploaded_files:
                st.warning("Upload at least one document first.")
            else:
                with st.spinner("Chunking, embedding, and saving to FAISS..."):
                    added, skipped = index_documents(
                        uploaded_files, st.session_state.embeddings
                    )
                if added > 0:
                    st.success(f"Indexed {added} new file(s).")
                if skipped > 0:
                    st.info(f"Skipped {skipped} already-indexed file(s).")

    with col_clr:
        if st.button("Clear", use_container_width=True):
            clear_index()
            st.rerun()

    manifest = st.session_state.manifest
    filter_options = ["All Documents"]
    filter_options.extend([f"Document: {d}" for d in manifest.get("documents", [])])
    filter_options.extend([f"Section: {s}" for s in manifest.get("sections", [])])

    selected_filter = st.selectbox(
        "Search Scope Filter",
        options=filter_options,
        index=0,
        help="Search across all documents or restrict retrieval to a specific file or section.",
    )

    st.markdown(
        f"""
        <div class="status-card">
            <strong>Index Status</strong><br>
            Documents stored: {len(manifest.get("documents", []))}<br>
            Total chunks in FAISS: {manifest.get("total_chunks", 0)}<br>
            Active model: <code>{selected_model}</code>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main Interface
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="app-header">
        <h1>Enterprise Knowledge Assistant</h1>
        <p>Ask questions strictly grounded in your uploaded documents with metadata and exact source excerpts.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def render_sources(sources: List[Dict]) -> None:
    """Render metadata badges and verbatim document excerpts."""
    if not sources:
        return
    with st.expander(f"View Source Metadata & Exact Document Text ({len(sources)} excerpt(s))", expanded=True):
        for idx, src in enumerate(sources, start=1):
            st.markdown(
                f"""
                <div style="margin-bottom:0.85rem;">
                    <div>
                        <span class="meta-chip"><strong>Excerpt {idx}</strong></span>
                        <span class="meta-chip">File: {html.escape(str(src['source']))}</span>
                        <span class="meta-chip">Page: {html.escape(str(src['page']))}</span>
                        <span class="meta-chip">Year: {html.escape(str(src['year']))}</span>
                        <span class="meta-chip">Section: {html.escape(str(src['section']))}</span>
                        <span class="meta-chip">Score: {src['score']:.4f}</span>
                    </div>
                    <div class="verbatim-box">{html.escape(str(src['text']))}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# Render existing chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            render_sources(msg["sources"])

# Chat input
if user_query := st.chat_input("Ask a question about your uploaded documents..."):
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        if st.session_state.vectorstore is None:
            reply = "Please upload and index at least one document in the sidebar before asking questions."
            sources_payload = []
            st.warning(reply)
        elif not groq_api_key:
            reply = "Please enter your Groq API key in the sidebar (or configure `GROQ_API_KEY` in Streamlit Secrets)."
            sources_payload = []
            st.warning(reply)
        else:
            with st.spinner("Searching FAISS index and verifying sources..."):
                retrieved = retrieve_filtered_chunks(
                    st.session_state.vectorstore,
                    user_query,
                    selected_filter,
                    k=TOP_K,
                )
                try:
                    reply = generate_grounded_answer(
                        api_key=groq_api_key,
                        model_id=selected_model,
                        query=user_query,
                        retrieved=retrieved,
                    )
                except Exception as exc:
                    reply = f"Error calling Groq model `{selected_model}`: {exc}"
                    retrieved = []

            st.markdown(reply)

            sources_payload = []
            if FALLBACK_MESSAGE.lower() not in reply.lower() and retrieved:
                for doc, score in retrieved:
                    sources_payload.append(
                        {
                            "source": doc.metadata.get("source", "Unknown"),
                            "page": doc.metadata.get("page", "N/A"),
                            "year": doc.metadata.get("year", "Unknown"),
                            "section": doc.metadata.get("section", "General"),
                            "score": float(score),
                            "text": doc.page_content,
                        }
                    )
                render_sources(sources_payload)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": reply,
            "sources": sources_payload,
        }
    )
