
from rag_pipeline import RAGPipeline

print("\nInitializing RAG Pipeline...")

rag = RAGPipeline()

question = "নবকুমার কাকে বিবাহ করেছিলেন?"

print("\nUser Question:", question)

# Retrieve relevant chunks
results = rag.retrieve(question, top_k=3)

print("\n========== RETRIEVED RESULTS ==========")

for i, result in enumerate(results, start=1):
    print(f"\nResult {i}")
    print("Chunk ID:", result["chunk_id"])
    print("Similarity Score:", round(result["score"], 4))
    print("Text:", result["text"][:300])

# Build context
context = rag.build_context(results)

print("\n========== GENERATED CONTEXT ==========")
print(context[:1500])

print("\nSUCCESS: RAG Retrieval and Context Building Completed!")
