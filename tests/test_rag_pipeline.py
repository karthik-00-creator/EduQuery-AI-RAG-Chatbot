import pandas as pd
import pytest

from rag_pipeline import RAGPipeline, OUT_OF_DATASET


def test_load_dataset_removes_empty_and_duplicate_rows(tmp_path):
    path = tmp_path / "sample.csv"
    pd.DataFrame([
        {"question": "How to apply?", "answer": "Use the portal."},
        {"question": "How to apply?", "answer": "Use the portal."},
        {"question": None, "answer": None},
        {"question": "Library hours?", "answer": "8 AM to 8 PM."},
    ]).to_csv(path, index=False)

    result = RAGPipeline._load_dataset(path)

    assert len(result) == 2
    assert list(result.columns) == ["question", "answer"]


def test_load_dataset_rejects_unsupported_extension(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("not a dataset", encoding="utf-8")

    with pytest.raises(ValueError, match="CSV or JSON"):
        RAGPipeline._load_dataset(path)


def test_to_documents_labels_fields():
    dataframe = pd.DataFrame([
        {"category": "Library", "answer": "Open until 8 PM."},
        {"category": "Fees", "answer": "Two installments."},
    ])

    documents = RAGPipeline._to_documents(dataframe)

    assert len(documents) == 2
    assert documents[0]["record_id"] == 1
    assert "category: Library" in documents[0]["text"]
    assert "answer: Open until 8 PM." in documents[0]["text"]


def test_retrieve_returns_empty_for_blank_question():
    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline.records = [{"record_id": 1, "text": "answer: sample"}]

    assert pipeline.retrieve("   ") == []


def test_answer_refuses_when_no_record_meets_threshold():
    class FakeEncoder:
        def encode(self, *args, **kwargs):
            return [[1.0, 0.0]]

    class FakeIndex:
        def search(self, vectors, count):
            return ([[0.22]], [[0]])

    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline.records = [{"record_id": 1, "text": "answer: sample"}]
    pipeline.encoder = FakeEncoder()
    pipeline.index = FakeIndex()
    pipeline.top_k = 1
    pipeline.similarity_threshold = 0.60
    pipeline.groq_api_key = None

    result = pipeline.answer("What is unrelated?")

    assert result["answer"] == OUT_OF_DATASET
    assert result["sources"] == []
