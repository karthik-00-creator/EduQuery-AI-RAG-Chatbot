# GitHub Submission Guide

## Final checks
- [ ] Run `streamlit run app.py` and confirm the interface opens.
- [ ] Run `python -m pytest -q` and record the actual result.
- [ ] Test one supported question and one out-of-dataset question.
- [ ] Check that displayed sources support the generated answer.
- [ ] Review `screenshots/EduQuery_AI_Test_Report.csv`; update it if final outputs differ.
- [ ] Check screenshots for API keys or private information.
- [ ] Confirm `.env` is not tracked or published.
- [ ] Confirm README and architecture documentation match the submitted code.

## Expected files
- Source: `app.py`, `rag_pipeline.py`
- Dependencies: `requirements.txt`
- Dataset: `data/college_faq.csv`
- Documentation: `README.md`, `ARCHITECTURE.md`, `GITHUB_SUBMISSION.md`
- Environment template: `.env.example`
- Tests/evaluation: `tests/` and `screenshots/EduQuery_AI_Test_Report.csv`
- Genuine screenshots: `screenshots/`

## Security
Keep the real Groq key only in your local `.env` file or the app's password-masked input. Never commit `.env`. If a real key was ever exposed, revoke or rotate it in Groq Console; deleting the file from the latest commit does not remove it from Git history.

## Repository
https://github.com/karthik-00-creator/EduQuery-AI-RAG-Chatbot

Submit this repository URL through the college's official form and follow the placement office's deadline and instructions.
