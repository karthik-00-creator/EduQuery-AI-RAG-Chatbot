import os
import tempfile
import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from rag_pipeline import RAGPipeline, OUT_OF_DATASET

# Load values from .env before building the interface.
load_dotenv()

st.set_page_config(
    page_title="EduQuery AI | Dataset Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Visual design ----------
st.markdown(
    """
    <style>
        .stApp { background: #0b1020; }
        [data-testid="stSidebar"] {
            background: #10182b;
            border-right: 1px solid #25314b;
        }
        [data-testid="stHeader"] { background: rgba(11,16,32,0.85); }

        .hero {
            padding: 1.35rem 1.5rem;
            border: 1px solid #293957;
            border-radius: 18px;
            background: linear-gradient(
                120deg, #172440 0%, #18213a 55%, #242044 100%
            );
            margin-bottom: 1.1rem;
        }
        .hero h1 {
            margin: 0;
            color: #f7f8ff;
            font-size: 2rem;
        }
        .hero p {
            color: #b8c4dc;
            margin: .45rem 0 0 0;
        }
        .metric-card {
            padding: 1rem 1.1rem;
            border: 1px solid #293957;
            border-radius: 14px;
            background: #121c31;
            min-height: 100px;
        }
        .metric-label { color: #aab8d0; font-size: .82rem; }
        .metric-value {
            color: #ffffff;
            font-size: 1.65rem;
            font-weight: 700;
            margin-top: .2rem;
        }
        .section-note { color: #9eacc5; font-size: .88rem; }
        .source-card {
            background: #111c30;
            border: 1px solid #2b3a58;
            border-radius: 12px;
            padding: .8rem 1rem;
            margin: .45rem 0;
        }
        .source-meta {
            color: #9eafd0;
            font-size: .8rem;
            margin-bottom: .35rem;
        }
        div[data-testid="stChatMessage"] {
            border: 1px solid #263550;
            border-radius: 14px;
        }
        .stButton button { border-radius: 10px; }
        div[data-testid="stFileUploader"] {
            border: 1px dashed #526587;
            border-radius: 12px;
            padding: .5rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Session state defaults ----------
if "messages" not in st.session_state:
    st.session_state["messages"] = []

if "dataset_path" not in st.session_state:
    st.session_state["dataset_path"] = "data/college_faq.csv"
    st.session_state["dataset_name"] = "College FAQ sample"
    st.session_state["dataset_signature"] = "bundled-college-faq"

# ---------- Sidebar controls ----------
with st.sidebar:
    st.markdown("## 🎓 EduQuery AI")
    st.caption("Grounded answers from your own dataset")
    st.divider()

    groq_key = st.text_input(
        "Groq API key",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
        help="Keep your key private. Never commit it to GitHub.",
    )

    model_name = st.text_input(
        "Groq model",
        value=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    )

    top_k = st.slider("Retrieved records (top-k)", 1, 8, 4)
    threshold = st.slider(
        "Minimum similarity",
        min_value=0.0,
        max_value=1.0,
        value=0.60,
        step=0.01,
    )

    st.divider()
    st.markdown("### 📂 Dataset")
    uploaded = st.file_uploader(
        "Upload CSV or JSON",
        type=["csv", "json"],
        help="Upload a dataset with useful text columns, such as question and answer.",
    )

    if uploaded is not None:
        uploaded_bytes = uploaded.getvalue()
        suffix = Path(uploaded.name).suffix.lower()
        digest = hashlib.sha256(uploaded_bytes).hexdigest()

        # Save a new upload only when its contents have changed.
        if st.session_state.get("uploaded_digest") != digest:
            stable_path = (
                Path(tempfile.gettempdir())
                / f"eduquery_upload_{digest[:16]}{suffix}"
            )
            stable_path.write_bytes(uploaded_bytes)

            st.session_state["dataset_path"] = str(stable_path)
            st.session_state["dataset_name"] = uploaded.name
            st.session_state["dataset_signature"] = digest
            st.session_state["uploaded_digest"] = digest
            st.session_state["messages"] = []
            st.rerun()

    st.caption(
        f"Active dataset: **{st.session_state.get('dataset_name', 'College FAQ sample')}**"
    )
    st.divider()
    st.caption("Embedding model: all-MiniLM-L6-v2")
    st.caption("Vector search: FAISS · Normalized inner-product similarity")

# ---------- Load RAG pipeline ----------
@st.cache_resource(show_spinner="Preparing dataset, embeddings and FAISS index...")
def load_pipeline(path, signature, key, model, k, min_score):
    # signature is included in the cache key so a changed upload rebuilds the index.
    return RAGPipeline(
        dataset_path=path,
        groq_api_key=key,
        groq_model=model,
        top_k=k,
        similarity_threshold=min_score,
    )


try:
    pipeline = load_pipeline(
        st.session_state["dataset_path"],
        st.session_state.get("dataset_signature", "default"),
        groq_key,
        model_name,
        top_k,
        threshold,
    )
except Exception as exc:
    st.error(f"Could not initialize EduQuery AI: {exc}")
    st.info(
        "Check the CSV/JSON structure, Groq configuration and installed dependencies."
    )
    st.stop()

# ---------- Header ----------
st.markdown(
    """
    <div class="hero">
        <h1>🎓 EduQuery AI</h1>
        <p>
            Ask questions about your dataset. Answers are generated from
            retrieved records, with sources shown for transparency.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- Dashboard metrics ----------
total_records = len(pipeline.dataframe)
total_columns = len(pipeline.dataframe.columns)
total_categories = (
    pipeline.dataframe.iloc[:, 0].nunique()
    if total_records and total_columns
    else 0
)

m1, m2, m3, m4 = st.columns(4)
metrics = [
    (m1, "Dataset records", total_records),
    (m2, "Dataset columns", total_columns),
    (m3, "Categories", total_categories),
    (m4, "Retrieval top-k", top_k),
]

for column, label, value in metrics:
    with column:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ---------- Main tabs ----------
tab_chat, tab_dataset, tab_eval = st.tabs(
    ["💬 Chat", "📚 Dataset Explorer", "🧪 Evaluation"]
)

# ==========================================================
# CHAT TAB
# Important: render all conversation messages FIRST.
# Place st.chat_input AFTER the conversation so it stays below
# the latest message instead of appearing in the middle.
# ==========================================================
with tab_chat:
    header_left, header_right = st.columns([3, 1])

    with header_left:
        st.markdown("### Ask your dataset")
        st.markdown(
            """
            <p class="section-note">
                Try a factual question, a paraphrase, or a question that
                is not covered by the dataset.
            </p>
            """,
            unsafe_allow_html=True,
        )

    with header_right:
        if st.button("🧹 Clear conversation", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()

    # 1. Display all existing messages in chronological order.
    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            sources = message.get("sources", [])
            if sources:
                with st.expander(f"📎 Retrieved sources ({len(sources)})"):
                    for source in sources:
                        st.markdown(
                            f"""
                            <div class="source-card">
                                <div class="source-meta">
                                    Record {source["record_id"]}
                                    · Similarity {source["score"]:.3f}
                                </div>
                                {source["text"]}
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

    # 2. Chat input comes AFTER the rendered conversation.
    prompt = st.chat_input("Ask a question about your dataset...")

    # 3. When a question is submitted, save the user message and answer.
    if prompt:
        st.session_state["messages"].append(
            {"role": "user", "content": prompt}
        )

        try:
            with st.spinner(
                "Retrieving relevant records and generating a grounded answer..."
            ):
                result = pipeline.answer(prompt)

            assistant_message = {
                "role": "assistant",
                "content": result["answer"],
                "sources": result.get("sources", []),
            }

        except Exception as exc:
            assistant_message = {
                "role": "assistant",
                "content": f"Answer generation failed: {exc}",
                "sources": [],
            }

        st.session_state["messages"].append(assistant_message)

        # 4. Rerun: the complete conversation is rendered above the input.
        st.rerun()

# ---------- Dataset Explorer tab ----------
with tab_dataset:
    st.markdown("### Dataset Explorer")
    st.markdown(
        """
        <p class="section-note">
            Review the records loaded into the retrieval pipeline.
        </p>
        """,
        unsafe_allow_html=True,
    )

    st.dataframe(
        pipeline.dataframe,
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "⬇️ Download active dataset as CSV",
        data=pipeline.dataframe.to_csv(index=False).encode("utf-8"),
        file_name="eduquery_active_dataset.csv",
        mime="text/csv",
    )

# ---------- Evaluation tab ----------
with tab_eval:
    st.markdown("### Evaluation workspace")
    st.markdown(
        "Review your test cases and recorded evaluation results. "
        "Update actual outputs only after running each test."
    )

    results_path = Path("tests/evaluation_results.csv")
    cases_path = Path("tests/test_cases.csv")

    if results_path.exists():
        st.markdown("#### Recorded evaluation results")
        evaluation_df = pd.read_csv(results_path)
        st.dataframe(
            evaluation_df,
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "⬇️ Download evaluation results",
            data=evaluation_df.to_csv(index=False).encode("utf-8"),
            file_name="eduquery_evaluation_results.csv",
            mime="text/csv",
        )
    elif cases_path.exists():
        st.markdown("#### Test cases")
        cases_df = pd.read_csv(cases_path)
        st.dataframe(
            cases_df,
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info(
            "No evaluation CSV found. Add tests/evaluation_results.csv "
            "or tests/test_cases.csv to display your test records."
        )

# ---------- Footer ----------
st.divider()
st.markdown(
    """
    <p class="section-note">
        EduQuery AI · RAG-based dataset assistant ·
        Always verify answers against the displayed source records.
    </p>
    """,
    unsafe_allow_html=True,
)
