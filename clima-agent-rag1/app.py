import os
import fitz  # PyMuPDF
import streamlit as st
from agent import ask_clima_agent

st.set_page_config(
    page_title="ClimaAgent-RAG",
    page_icon="🌍",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def render_pdf_page(pdf_path: str, page_num: int) -> bytes | None:
    if not os.path.exists(pdf_path):
        return None
    with fitz.open(pdf_path) as doc:
        if 0 <= page_num < len(doc):
            pix = doc[page_num].get_pixmap(dpi=150)
            return pix.tobytes("png")
    return None


def show_source_pages(sources: list[tuple[str, int]]) -> None:
    if not sources:
        return
    with st.expander(f"📄 View Referenced PDF Pages ({len(sources)})"):
        cols = st.columns(len(sources))
        for col, (src_path, page_idx) in zip(cols, sources):
            img_bytes = render_pdf_page(src_path, page_idx)
            filename = os.path.basename(src_path)
            with col:
                if img_bytes:
                    st.image(
                        img_bytes,
                        caption=f"{filename} — Page {page_idx + 1}",
                        use_container_width=True,
                    )
                else:
                    st.caption(f"{filename} — Page {page_idx + 1} (file not found)")


with st.sidebar:
    st.header("🌍 ClimaAgent-RAG")
    st.caption("Local Agentic RAG for Indian Climate & Disaster Guidelines")
    theme = st.selectbox(
        "UI Background Theme",
        [
            "Deep Ocean & Storm (Dark)",
            "Aurora Atmospheric (Dark)",
            "Clean Meteorological (Light)",
        ],
    )
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

THEMES = {
    "Deep Ocean & Storm (Dark)": {
        "bg": "radial-gradient(circle at 15% 20%, #0f2942 0%, #091526 50%, #050b14 100%)",
        "sidebar_bg": "#081220",
        "card_bg": "rgba(18, 42, 68, 0.65)",
        "input_bg": "#0f2238",
        "bottom_bg": "#07101d",
        "border": "rgba(56, 189, 248, 0.30)",
        "text": "#f1f5f9",
        "muted": "#cbd5e1",
    },
    "Aurora Atmospheric (Dark)": {
        "bg": "linear-gradient(135deg, #071921 0%, #0d2b36 45%, #122138 100%)",
        "sidebar_bg": "#06151c",
        "card_bg": "rgba(16, 52, 64, 0.60)",
        "input_bg": "#0d2a34",
        "bottom_bg": "#06141b",
        "border": "rgba(45, 212, 191, 0.30)",
        "text": "#ecfdf5",
        "muted": "#a7f3d0",
    },
    "Clean Meteorological (Light)": {
        "bg": "linear-gradient(135deg, #dbeafe 0%, #e0f2fe 50%, #d1fae5 100%)",
        "sidebar_bg": "#f0f9ff",
        "card_bg": "rgba(255, 255, 255, 0.88)",
        "input_bg": "#ffffff",
        "bottom_bg": "#e0f2fe",
        "border": "rgba(2, 132, 199, 0.35)",
        "text": "#0f172a",
        "muted": "#475569",
    },
}

t = THEMES[theme]

st.markdown(
    f"""
    <style>
    .stApp {{
        background: {t["bg"]};
        color: {t["text"]};
    }}
    header[data-testid="stHeader"] {{
        background: transparent !important;
    }}
    header[data-testid="stHeader"] * {{
        color: {t["text"]} !important;
    }}
    section[data-testid="stSidebar"] {{
        background: {t["sidebar_bg"]} !important;
        border-right: 1px solid {t["border"]};
    }}
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] div[data-baseweb="select"] div {{
        color: {t["text"]} !important;
    }}
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
        color: {t["muted"]} !important;
    }}
    section[data-testid="stSidebar"] div[data-baseweb="select"] > div {{
        background-color: {t["input_bg"]} !important;
        border: 1px solid {t["border"]} !important;
    }}
    section[data-testid="stSidebar"] div[data-baseweb="select"] svg {{
        fill: {t["text"]} !important;
    }}
    section[data-testid="stSidebar"] button {{
        background-color: {t["input_bg"]} !important;
        color: {t["text"]} !important;
        border: 1px solid {t["border"]} !important;
    }}
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div {{
        background: {t["bottom_bg"]} !important;
        border-top: 1px solid {t["border"]};
    }}
    [data-testid="stChatInput"],
    [data-testid="stChatInput"] > div,
    [data-testid="stChatInput"] div[data-baseweb="textarea"],
    [data-testid="stChatInput"] div[data-baseweb="base-input"] {{
        background-color: {t["input_bg"]} !important;
        color: {t["text"]} !important;
    }}
    [data-testid="stChatInput"] {{
        border: 1px solid {t["border"]} !important;
        border-radius: 14px !important;
    }}
    [data-testid="stChatInput"] textarea {{
        background-color: {t["input_bg"]} !important;
        color: {t["text"]} !important;
        -webkit-text-fill-color: {t["text"]} !important;
        caret-color: {t["text"]} !important;
    }}
    [data-testid="stChatInput"] textarea::placeholder {{
        color: {t["muted"]} !important;
        -webkit-text-fill-color: {t["muted"]} !important;
        opacity: 0.85 !important;
    }}
    [data-testid="stChatInput"] button {{
        background-color: transparent !important;
        color: {t["text"]} !important;
    }}
    [data-testid="stChatInput"] button svg {{
        fill: {t["text"]} !important;
    }}
    div[data-testid="stChatMessage"] {{
        background: {t["card_bg"]} !important;
        backdrop-filter: blur(10px);
        border: 1px solid {t["border"]} !important;
        border-radius: 14px;
        padding: 14px 18px;
        margin-bottom: 12px;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.08);
    }}
    div[data-testid="stChatMessage"] p,
    div[data-testid="stChatMessage"] li,
    div[data-testid="stChatMessage"] span {{
        color: {t["text"]} !important;
    }}
    /* Styled expanders (Architecture overview & Referenced PDF pages) */
    details[data-testid="stExpander"] {{
        background: {t["card_bg"]} !important;
        border: 1px solid {t["border"]} !important;
        border-radius: 14px !important;
        backdrop-filter: blur(10px);
        margin-bottom: 16px;
    }}
    details[data-testid="stExpander"] summary,
    details[data-testid="stExpander"] p,
    details[data-testid="stExpander"] li,
    details[data-testid="stExpander"] span {{
        color: {t["text"]} !important;
    }}
    details[data-testid="stExpander"] svg {{
        fill: {t["text"]} !important;
    }}
    .clima-banner {{
        padding: 18px 24px;
        border-radius: 16px;
        background: {t["card_bg"]};
        border: 1px solid {t["border"]};
        backdrop-filter: blur(10px);
        margin-bottom: 14px;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.06);
    }}
    .clima-banner h1 {{
        margin: 0;
        font-size: 1.85rem;
        color: {t["text"]} !important;
    }}
    .clima-banner p {{
        margin: 6px 0 0 0;
        color: {t["muted"]} !important;
        font-size: 0.95rem;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# Header Banner
st.markdown(
    """
    <div class="clima-banner">
        <h1>🌍 ClimaAgent-RAG</h1>
        <p>Ask questions across IMD meteorological reports, NDMA disaster guidelines, and Tamil Nadu climate plans.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Collapsible Project & Agentic AI Architecture Overview
with st.expander("ℹ️ About ClimaAgent-RAG & System Pipeline", expanded=False):
    st.markdown(
        """
        **How This System Works:**
        1. **Knowledge Ingestion:** 1,046 pages of official Indian climate and disaster management PDFs (IMD, NDMA, NIDM, MoEFCC, and Tamil Nadu action plans) are split into **3,177 text chunks** and indexed into a local **ChromaDB** vector store using `BAAI/bge-small-en-v1.5`.
        2. **Agentic Tool Routing:** A local `qwen2.5:3b` LLM hosted via **Ollama** connects to four tools inside a LangChain agent loop—a **ChromaDB document retriever**, a **live Open-Meteo weather forecast API**, and **IST date/time tools**.
        3. **Visual Citation Verification:** Responses include collapsible **150 DPI snapshots** of the exact referenced PDF pages rendered on the fly via **PyMuPDF (`fitz`)**.

        **Why It Is Agentic AI:** Unlike traditional single-pass RAG, **ClimaAgent-RAG** uses an autonomous reasoning loop where the LLM inspects your query, decides whether to search the local PDF corpus, fetch live meteorological forecasts, or combine both, and synthesizes a verified answer.
        """
    )

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            show_source_pages(msg["sources"])

if prompt := st.chat_input("Ask about climate anomalies, cyclone preparedness, or flood guidelines..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing climate data and guidelines..."):
            reply, sources = ask_clima_agent(st.session_state.messages)
            st.markdown(reply)
            show_source_pages(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "sources": sources}
    )