# EduQuery AI — Architecture

## Overview
EduQuery AI uses Retrieval-Augmented Generation (RAG). The selected CSV/JSON dataset is the factual source. Dataset rows are embedded, relevant rows are retrieved for a question, and those rows are passed as context to a Groq chat model.

## Architecture flow
```mermaid
flowchart TD
    A[CSV or JSON dataset] --> B[Pandas load and clean]
    B --> C[Convert rows to labeled text]
    C --> D[Sentence Transformers embeddings]
    D --> E[Normalize vectors]
    E --> F[FAISS IndexFlatIP]
    Q[User question] --> G[Embed question]
    G --> H[FAISS top-k retrieval]
    F --> H
    H --> I{Any record meets threshold?}
    I -- No --> J[Fixed dataset-unavailable response]
    I -- Yes --> K[Build context from retrieved records]
    K --> L[Groq chat completion with grounding prompt]
    L --> M[Answer and retrieved sources]
    J --> M
    M --> N[Streamlit UI]
```

## Components
| Component | Responsibility |
|---|---|
| `app.py` | Streamlit UI, settings, uploads, chat, dataset and evaluation views |
| `rag_pipeline.py` | Dataset cleaning, document preparation, embeddings, FAISS retrieval, threshold filtering, Groq generation |
| `data/college_faq.csv` | Demonstration FAQ dataset |
| `tests/` | Unit tests and evaluation questions |
| `screenshots/` | Application evidence and manual evaluation report |

## Data preparation
1. Load CSV with Pandas `read_csv` or JSON with `read_json`.
2. Reject unsupported formats and empty datasets.
3. Drop fully empty rows.
4. Convert missing cells to empty strings and trim whitespace.
5. Remove duplicate and still-empty rows.
6. Convert each useful row into labeled text preserving column names.

## Embeddings and retrieval
The pipeline uses `sentence-transformers/all-MiniLM-L6-v2`. Dataset and query embeddings are normalized. FAISS `IndexFlatIP` performs inner-product search; for normalized vectors, inner product corresponds to cosine similarity. Top-k limits candidate records and the similarity threshold filters them before generation.

## Grounded generation
When no retrieved row meets the threshold, the pipeline returns:
> I could not find this information in the provided dataset.

This branch does not call the LLM. Otherwise, only qualifying retrieved records and the question are sent to Groq. The system prompt requires context-only answers and tells the model to ignore instructions embedded in dataset records.

These safeguards reduce unsupported answers but cannot mathematically guarantee every generated statement is correct. Inspect sources and evaluate supported, paraphrased, and out-of-dataset questions.

## Limitations
- One row is indexed as one document; long-row chunking is not implemented.
- Thresholds require calibration for each dataset.
- The FAQ is demonstration data, not official university policy.
- Groq model access depends on the user's account.
