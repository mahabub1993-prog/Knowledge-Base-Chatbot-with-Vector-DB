
from src.rag_pipeline import RAGPipeline

pipeline = RAGPipeline()

test_questions = [
    "কপালকুণ্ডলা উপন্যাসের প্রধান প্রধান চরিত্র কারা?",
    "কপালকুণ্ডলা কে ছিলেন?",
    "নবকুমারের সঙ্গে কপালকুণ্ডলার প্রথম পরিচয় কীভাবে হয়েছিল?",
    "কপালকুণ্ডলার অতীত জীবন সম্পর্কে কী জানা যায়?",
    "কাপালিকের ভূমিকা কী ছিল?",
    "নবকুমার ও কপালকুণ্ডলার সম্পর্ক কীভাবে গড়ে ওঠে?",
    "মতিবিবি কে ছিলেন?",
    "লুৎফ-উন্নিসার পরিচয় কী?",
    "উপন্যাসে নবকুমারের জীবনে কী কী গুরুত্বপূর্ণ ঘটনা ঘটে?",
    "কপালকুণ্ডলা উপন্যাসের শেষ পরিণতি কী?"
]

for number, question in enumerate(test_questions, start=1):

    print("\n" + "=" * 80)
    print(f"TEST {number}: {question}")
    print("=" * 80)

    results = pipeline.retrieve(question, top_k=5)

    if not results:
        print("No relevant chunks found.")
        continue

    for rank, result in enumerate(results, start=1):

        print(f"\n--- Retrieved Chunk {rank} ---")
        print("Chunk ID:", result["chunk_id"])
        print("Chapter:", result["title"])
        print("Similarity Score:", round(result["score"], 4))
        print("Text Preview:")
        print(result["text"][:700])
        print("-" * 60)
