# EduQuery AI — RAG-Based Dataset Chatbot

EduQuery AI is a Streamlit chatbot that answers questions using records retrieved from a user-supplied CSV or JSON dataset. It uses Sentence Transformers for embeddings, FAISS for semantic retrieval, and Groq chat completions for response generation.

## Features
- CSV and JSON dataset loading
- Empty-value, empty-row, and duplicate-record cleaning
- `sentence-transformers/all-MiniLM-L6-v2` embeddings
- FAISS similarity search with normalized vectors
- Configurable top-k retrieval and minimum similarity threshold
- Groq LLM generation with a context-only grounding prompt
- Fixed fallback when no record meets the retrieval threshold
- Retrieved source records and similarity scores
- Streamlit chat, dataset explorer, evaluation view, and custom dataset upload

## Technology
Python, Pandas, Sentence Transformers, FAISS, Groq API, Streamlit, python-dotenv, and pytest.

## Project structure
```text
.
├── app.py
├── app_backup.py
├── rag_pipeline.py
├── requirements.txt
├── .env.example
├── .gitignore
├── ARCHITECTURE.md
├── GITHUB_SUBMISSION.md
├── data/college_faq.csv
├── screenshots/
│   ├── EduQuery_AI_Test_Report.csv
│   └── application screenshots
└── tests/
    ├── conftest.py
    ├── test_rag_pipeline.py
    ├── retrieval_smoke_test.py
    ├── test_cases.csv
    └── EVALUATION_NOTES.md
```

## Setup (Windows PowerShell)
Python 3.10 or 3.11 is recommended.

1. Clone and enter the repository:
   ```powershell
   git clone https://github.com/karthik-00-creator/EduQuery-AI-RAG-Chatbot.git
   cd EduQuery-AI-RAG-Chatbot
   ```
2. Create and activate a virtual environment:
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again.
3. Install dependencies:
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
4. Create your local environment file:
   ```powershell
   Copy-Item .env.example .env
   ```
   Add your own Groq key to `.env`:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   GROQ_MODEL=openai/gpt-oss-120b
   ```
   Obtain a key from https://console.groq.com/keys. Never commit `.env`, show it in screenshots, or share it publicly.
5. Run the application:
   ```powershell
   streamlit run app.py
   ```
   Open `http://localhost:8501` if it does not open automatically. The first run may download the embedding model.

## RAG workflow
1. Pandas loads the CSV or JSON dataset.
2. Empty values and duplicate/empty rows are cleaned.
3. Each useful row becomes a labeled text document.
4. Sentence Transformers creates normalized embeddings.
5. FAISS `IndexFlatIP` retrieves similar records.
6. The top-k candidates are filtered by the configured similarity threshold.
7. If none qualify, the application returns: **I could not find this information in the provided dataset.**
8. Otherwise, only qualifying retrieved records and the question are sent to Groq with a grounding prompt.
9. The answer and retrieved sources are displayed in Streamlit.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the architecture diagram.

## Evaluation and tests
- `tests/test_cases.csv` contains 14 evaluation questions and expected behavior.
- `screenshots/EduQuery_AI_Test_Report.csv` contains recorded manual answers, similarity scores, and grounding assessments.
- `tests/EVALUATION_NOTES.md` explains the evaluation notes.
- The developer previously reported a local run of **5 passed**. Re-run on the final version:
  ```powershell
  python -m pytest -q
  ```
Unit tests do not replace live end-to-end tests against your Groq account. Re-run the manual questions after code/model changes and update the report if results differ.

## Screenshots
The `screenshots/` directory contains captured application screenshots. Ensure none expose API keys or private information.

## Important limitations
- The included FAQ is demonstration data, not official information from a real university.
- Each row is one searchable document; long rows are not split into smaller chunks.
- Similarity is a relevance signal, not a probability of correctness. Thresholds require dataset-specific calibration.
- The no-match fallback is deterministic when no row reaches the threshold. When rows qualify, the LLM can still make mistakes; inspect the displayed sources.
- Groq model availability can change. Select a currently available model in the sidebar if the configured model is unavailable.
- Uploaded data and questions may be sent to Groq as prompt context. Do not upload confidential data unless authorized.

## Submission
See [GITHUB_SUBMISSION.md](GITHUB_SUBMISSION.md) for the final review checklist.
