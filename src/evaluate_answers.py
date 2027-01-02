"""Kapalkundala RAG Evaluation Runner."""

import json
import sys
import time
from pathlib import Path

from src.chatbot import KapalkundulaChatbot


BASE_DIR = Path(__file__).resolve().parent.parent

QUESTIONS_FILE = BASE_DIR / "evaluation" / "test_questions.json"
RESULTS_FILE = BASE_DIR / "evaluation" / "results.json"


def load_questions():
    with open(QUESTIONS_FILE, "r", encoding="utf-8-sig") as file:
        return json.load(file)


def save_results(results):
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(RESULTS_FILE, "w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=4)


def main():

    questions = load_questions()

    print("=" * 65)
    print("KAPALKUNDALA AI - RAG EVALUATION")
    print("=" * 65)

    print("Total questions:", len(questions))

    chatbot = KapalkundulaChatbot()

    results = []

    for index, item in enumerate(questions, start=1):

        question_id = item["id"]
        question = item["question"]

        print("\n" + "=" * 65)
        print(f"TEST {index}/{len(questions)} - {question_id}")
        print("=" * 65)

        print("Question:", question)

        try:

            retrieved = chatbot.rag.retrieve_multi_query(
                question,
                top_k=5,
                candidate_k=20
            )

            retrieval_data = []

            for rank, chunk in enumerate(retrieved, start=1):

                retrieval_data.append({
                    "rank": rank,
                    "chunk_id": chunk.get("chunk_id"),
                    "chapter": chunk.get("title"),
                    "score": float(chunk.get("score", 0)),
                    "query_matches": chunk.get("query_matches", 0)
                })

            if not retrieved:

                answer = (
                    "দুঃখিত, উপন্যাসের প্রাসঙ্গিক তথ্য পাওয়া যায়নি।"
                )

            else:

                answer = chatbot.ask(question)

            result = {
                "id": question_id,
                "question": question,
                "category": item["category"],
                "retrieved_chunks": retrieval_data,
                "answer": answer,
                "status": "success"
            }

            print("\nRetrieved Chunks:")

            for chunk in retrieval_data:

                print(
                    f"{chunk['rank']}. "
                    f"{chunk['chunk_id']} | "
                    f"{chunk['chapter']} | "
                    f"Score: {chunk['score']:.5f}"
                )

            print("\nChatbot Answer:")
            print(answer)

        except Exception as error:

            result = {
                "id": question_id,
                "question": question,
                "category": item["category"],
                "retrieved_chunks": [],
                "answer": None,
                "status": "error",
                "error": str(error)
            }

            print("\nERROR:", error)

        results.append(result)

        save_results(results)

        print("\nResult saved:", RESULTS_FILE)

        if index < len(questions):
            print("\nNext question will start after 5 seconds...")
            time.sleep(5)

    successful = sum(
        1 for result in results
        if result["status"] == "success"
    )

    failed = len(results) - successful

    print("\n" + "=" * 65)
    print("EVALUATION RUN COMPLETED")
    print("=" * 65)

    print("Total questions:", len(results))
    print("Successful:", successful)
    print("Failed:", failed)
    print("Saved file:", RESULTS_FILE)


if __name__ == "__main__":
    main()




