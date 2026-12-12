# EduQuery AI — RAG-Based Dataset Chatbot

A Streamlit chatbot that retrieves relevant rows from a supplied CSV/JSON dataset and asks a Groq-hosted LLM to answer using only those rows.

## Features
- CSV and JSON dataset loading
- Missing-value and duplicate-row cleaning
- Sentence Transformers embeddings (`all-MiniLM-L6-v2`)
- FAISS cosine-similarity search (normalized vectors + inner product)
- Top-k retrieval and configurable relevance threshold
- Groq LLM answer generation with a strict grounding prompt
- Exact fallback message when no sufficiently relevant records are retrieved
- Retrieved source rows and similarity scores
- Dashboard metrics for records, columns, categories and top-k
- Dataset Explorer tab with CSV download
- Evaluation tab for reviewing test cases
- Chat history and user dataset upload

## Requirements
- Python 3.10 or 3.11 recommended
- Internet connection for first model download and Groq API calls
- Groq API key: https://console.groq.com/keys

## Windows setup (PowerShell)
1. Extract the ZIP and open the `EduQuery_AI_RAG_Chatbot` folder in VS Code.
2. Open Terminal > New Terminal.
3. Create a virtual environment:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   If activation is blocked, run:
   `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
   and activate again.

4. Install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

5. Copy `.env.example` to `.env`, then paste your Groq API key after `GROQ_API_KEY=`. Never upload `.env` to GitHub.

6. Start the app:

   ```powershell
   streamlit run app.py
   ```

7. Streamlit normally opens the app in your browser at `http://localhost:8501`.

## How to use
- Start with the included `data/college_faq.csv`.
- Enter your Groq API key in the sidebar (or store it in `.env`).
- Ask questions that are answered by the sample dataset.
- Try an unrelated question to check the refusal behavior.
- Upload your own CSV or JSON file to test another dataset. Each row is converted into a searchable text record.

## Architecture
Question → Sentence Transformer query embedding → FAISS top-k retrieval → relevance threshold → Groq LLM with retrieved context only → Streamlit answer and sources.

## Important grounding note
The retrieval threshold is a practical safeguard, not a mathematical guarantee that every retrieved row contains the answer. Always test paraphrases and out-of-dataset questions. A language model can still make mistakes; inspect the displayed source rows and test report. For a stricter production system, add dataset-specific validation and human evaluation.

## Test report
See `tests/test_cases.csv` for 12 test questions and expected behavior. Run the app and complete the `actual_answer` and `grounded_correctly` columns with the real observed outputs before submitting. Do not claim a test passed until you have run it.

## Screenshots
Save genuine screenshots of your running chatbot in `screenshots/` (for example, one in-dataset answer with sources and one out-of-dataset refusal). The folder includes a note explaining what to capture.

## GitHub submission
Create a public repository named `EduQuery-AI-RAG-Chatbot` (or another clear name), then from this project folder:

```powershell
git init
git add .
git commit -m "Build RAG-based dataset chatbot"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/EduQuery-AI-RAG-Chatbot.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username. Verify `.env` is not included in the repository.

## Limitations
- The included college FAQ is a small demonstration dataset, not official information from any real university.
- The model downloads on first run and may take a few minutes.
- Groq model availability can change; if the default model is unavailable to your account, select a currently available chat model in the sidebar.
- Similarity scores are not probabilities.


## Code-quality checks

The RAG pipeline validates dataset format and content, normalizes missing values,
removes duplicate/empty rows, validates retrieval settings, and refuses before
calling the LLM when no retrieved record meets the configured similarity threshold.

Run the automated unit tests from the project root:

```powershell
pytest -q
```

These tests cover dataset cleaning, unsupported file formats, row-to-document
conversion, blank questions, and the retrieval-threshold refusal path. They do
not replace end-to-end tests against your live Groq account.
