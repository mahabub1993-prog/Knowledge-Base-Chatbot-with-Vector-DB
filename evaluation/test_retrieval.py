from src.rag_pipeline import RAGPipeline

pipeline = RAGPipeline()

questions = [
    "কপালকুণ্ডলা উপন্যাসের প্রধান চরিত্র কারা?",
    "কপালকুণ্ডলা কে ছিলেন?",
    "নবকুমারের সঙ্গে কপালকুণ্ডলার প্রথম পরিচয় কীভাবে হয়েছিল?",
    "কপালকুণ্ডলার অতীত জীবন সম্পর্কে কী জানা যায়?",
    "কাপালিকের ভূমিকা কী ছিল?",
    "নবকুমার ও কপালকুণ্ডলার সম্পর্ক কীভাবে গড়ে ওঠে?",
    "মতিবিবি কে ছিলেন?",
    "লুৎফ-উন্নিসার পরিচয় কী?",
    "নবকুমারের জীবনে কী কী গুরুত্বপূর্ণ ঘটনা ঘটে?",
    "কপালকুণ্ডলা উপন্যাসের শেষ পরিণতি কী?"
]

for i, question in enumerate(questions, 1):

    print("\n" + "=" * 90)
    print(f"QUESTION {i}: {question}")
    print("=" * 90)

    print("Expanded queries:", len(pipeline.expand_query(question)))

    results = pipeline.retrieve_multi_query(
        question,
        top_k=5,
        candidate_k=20
    )

    for rank, result in enumerate(results, 1):

        chapter = result["title"].split("/")[-1]

        print(
            f"Rank {rank} | "
            f"Chunk: {result['chunk_id']} | "
            f"RRF: {result['score']:.5f} | "
            f"Matches: {result['query_matches']} | "
            f"Chapter: {chapter}"
        )
