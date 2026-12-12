from pathlib import Path
from rag_pipeline import RAGPipeline

pipeline = RAGPipeline(
    dataset_path=Path(__file__).parents[1] / "data" / "college_faq.csv",
    groq_api_key="not-needed-for-retrieval-test"
)
questions = [
    "How can I apply for admission?",
    "What time does the library close?",
    "Does the university have an airport?"
]
for question in questions:
    print("\nQUESTION:", question)
    for item in pipeline.retrieve(question):
        print(f"score={item['score']:.3f} | record={item['record_id']} | {item['text']}")
print("\nRetrieval smoke test complete. Review the results; this test does not call the LLM.")
