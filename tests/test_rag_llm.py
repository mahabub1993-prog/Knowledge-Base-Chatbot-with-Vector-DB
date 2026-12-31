
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from rag_pipeline import RAGPipeline

# Load environment variables
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file!")

# Initialize RAG pipeline
print("Initializing RAG Pipeline...")
rag = RAGPipeline()

# Initialize Groq LLM
print("\nConnecting to Groq LLM...")

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2,
    api_key=api_key
)

print("Groq LLM connected successfully!")

# Ask a question
question = "নবকুমার কাকে বিবাহ করেছিলেন?"

print("\nUser Question:", question)

# Retrieve relevant context
results = rag.retrieve(question, top_k=5)
context = rag.build_context(results)

# Create instructions
system_prompt = """
তুমি কপালকুণ্ডলা উপন্যাসভিত্তিক একটি বাংলা RAG Assistant।

নিয়ম:
1. শুধুমাত্র প্রদত্ত Context ব্যবহার করে উত্তর দেবে।
2. Context-এ উত্তর না থাকলে বলবে যে বইয়ের প্রদত্ত অংশে
   উত্তরটি পাওয়া যায়নি।
3. নিজের থেকে কোনো তথ্য বানিয়ে বলবে না।
4. সহজ ও পরিষ্কার বাংলায় উত্তর দেবে।
5. সংক্ষিপ্ত উত্তর দেবে।
"""

human_prompt = f"""
প্রশ্ন: {question}

বই থেকে পাওয়া Context:
{context}

উপরের Context ব্যবহার করে প্রশ্নের উত্তর দাও।
"""

# Generate answer
print("\nGenerating answer...")

response = llm.invoke([
    SystemMessage(content=system_prompt),
    HumanMessage(content=human_prompt)
])

print("\n========== RAG ANSWER ==========")
print(response.content)

print("\nSUCCESS: Groq RAG integration completed!")
