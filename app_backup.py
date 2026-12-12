import os
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from rag_pipeline import RAGPipeline, OUT_OF_DATASET

load_dotenv()
st.set_page_config(page_title="EduQuery AI", page_icon="🎓", layout="wide")

st.title("🎓 EduQuery AI")
st.caption("A Retrieval-Augmented Generation chatbot that answers strictly from your dataset.")

with st.sidebar:
    st.header("Settings")
    groq_key = st.text_input("Groq API key", value=os.getenv("GROQ_API_KEY", ""), type="password",
                             help="Get a key from https://console.groq.com/keys")
    model_name = st.text_input("Groq model", value=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"))
    top_k = st.slider("Retrieved records (top-k)", 1, 8, 4)
    threshold = st.slider("Minimum similarity", 0.0, 1.0, 0.28, 0.01)
    st.divider()
    st.write("**Current dataset**")
    st.write(st.session_state.get("dataset_name", "data/college_faq.csv"))
    st.caption("The first run downloads the sentence-transformer model.")

uploaded = st.file_uploader("Upload your own CSV or JSON dataset (optional)", type=["csv", "json"])
if uploaded is not None:
    suffix = Path(uploaded.name).suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.getvalue())
        dataset_path = tmp.name
    st.session_state["dataset_path"] = dataset_path
    st.session_state["dataset_name"] = uploaded.name
elif "dataset_path" not in st.session_state:
    st.session_state["dataset_path"] = "data/college_faq.csv"
    st.session_state["dataset_name"] = "data/college_faq.csv"

@st.cache_resource(show_spinner="Loading dataset, embedding model and vector index...")
def load_pipeline(path, key, model, k, min_score):
    return RAGPipeline(dataset_path=path, groq_api_key=key, groq_model=model,
                       top_k=k, similarity_threshold=min_score)

try:
    pipeline = load_pipeline(st.session_state["dataset_path"], groq_key, model_name, top_k, threshold)
except Exception as exc:
    st.error(f"Could not initialize the chatbot: {exc}")
    st.info("Check that the dataset is a valid CSV/JSON file and that dependencies are installed.")
    st.stop()

with st.expander("Dataset preview", expanded=False):
    st.dataframe(pipeline.dataframe.head(20), use_container_width=True)
    st.caption(f"{len(pipeline.dataframe)} usable records loaded after cleaning.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Retrieved sources"):
                for source in message["sources"]:
                    st.markdown(f"**Record {source['record_id']} · Similarity {source['score']:.3f}**")
                    st.write(source["text"])

if prompt := st.chat_input("Ask a question about the uploaded dataset..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Searching the dataset and preparing a grounded answer..."):
            try:
                result = pipeline.answer(prompt)
                st.markdown(result["answer"])
                if result["sources"]:
                    with st.expander("Retrieved sources", expanded=True):
                        for source in result["sources"]:
                            st.markdown(f"**Record {source['record_id']} · Similarity {source['score']:.3f}**")
                            st.write(source["text"])
                elif result["answer"] == OUT_OF_DATASET:
                    st.caption("No sufficiently relevant dataset records were found.")
                st.session_state.messages.append({
                    "role": "assistant", "content": result["answer"], "sources": result["sources"]
                })
            except Exception as exc:
                st.error(f"Answer generation failed: {exc}")
                st.info("Verify your Groq API key and model name in the sidebar.")
if st.button("Clear conversation"):
    st.session_state.messages = []
    st.rerun()
