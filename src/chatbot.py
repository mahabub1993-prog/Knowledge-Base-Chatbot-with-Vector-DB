"""Kapalkundula Bengali RAG Chatbot with evidence verification and citations."""

import os
from pathlib import Path

from dotenv import load_dotenv
from groq import RateLimitError
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from .rag_pipeline import RAGPipeline
from .langchain_retriever import HybridRAGRetriever


class KapalkundulaChatbot:

    NO_ANSWER = (
        "দুঃখিত, প্রদত্ত উপন্যাসের অংশে এই প্রশ্নের "
        "নির্ভরযোগ্য উত্তর পাওয়া যায়নি।"
    )

    def __init__(self):

        base_dir = Path(__file__).resolve().parent.parent
        load_dotenv(base_dir / ".env")

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError("GROQ_API_KEY not found in .env!")

        print("Initializing Kapalkundula Chatbot...")

        self.rag = RAGPipeline()

        self.retriever = HybridRAGRetriever(
            rag_pipeline=self.rag,
            top_k=5,
            candidate_k=20
        )

        self.llm = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0.1,
            api_key=api_key,
            max_tokens=700,
            max_retries=0
        )

        self.verification_prompt = """
তুমি একটি কঠোর কিন্তু যুক্তিসংগত Bengali RAG Evidence Verifier।

তোমাকে একটি প্রশ্ন এবং উপন্যাস থেকে উদ্ধার করা কয়েকটি
প্রাসঙ্গিক অংশ দেওয়া হবে।

তোমার কাজ:
প্রদত্ত অংশগুলো একসঙ্গে বিবেচনা করে প্রশ্নের উত্তর
দেওয়ার মতো যথেষ্ট তথ্য আছে কি না নির্ধারণ করা।

নিয়ম:
1. শুধুমাত্র Context ব্যবহার করবে।
2. প্রশ্নের প্রয়োজনীয় তথ্য Context-এ সরাসরি বা
   একাধিক অংশ মিলিয়ে পাওয়া গেলে YES লিখবে।
3. প্রশ্নের সব তথ্য এক জায়গায় না থাকলেও বিভিন্ন
   retrieved অংশে থাকলে সেগুলো মিলিয়ে বিবেচনা করবে।
4. চরিত্রের নামের মিলমাত্রকে প্রমাণ হিসেবে ধরবে না।
5. Context-এ উত্তর না থাকলে, অস্পষ্ট হলে বা
   অনুমানের প্রয়োজন হলে NO লিখবে।
6. বাইরের সাহিত্যজ্ঞান ব্যবহার করবে না।
7. কোনো ব্যাখ্যা লিখবে না।

শুধু YES অথবা NO লিখবে।
"""

        self.system_prompt = """
তুমি বঙ্কিমচন্দ্র চট্টোপাধ্যায়ের কপালকুণ্ডলা
উপন্যাসভিত্তিক একজন নির্ভুল বাংলা সাহিত্য সহকারী।

নিয়ম:
1. শুধুমাত্র প্রদত্ত Context থেকে উত্তর দেবে।
2. প্রশ্নের সরাসরি উত্তর প্রথমে দেবে।
3. Context-এর একাধিক অংশে প্রয়োজনীয় তথ্য থাকলে
   সেগুলো একত্র করে উত্তর দেবে।
4. চরিত্রের পরিচয়, সম্পর্ক, ধর্ম বা ঘটনা পরিবর্তন করবে না।
5. ঘটনার সময়ক্রম বজায় রাখবে।
6. Context-এর বাইরে কোনো তথ্য যোগ করবে না।
7. কোনো তথ্য না থাকলে অনুমান করবে না।
8. সহজ, স্বাভাবিক ও প্রাঞ্জল বাংলায় লিখবে।
9. অপ্রয়োজনীয় ভূমিকা বা পুনরাবৃত্তি করবে না।
10. কোনো কাল্পনিক citation তৈরি করবে না।
"""

        print("Chatbot initialized successfully!")
        print("LangChain Hybrid Retriever: Ready")
        print("Evidence Verification: Ready")
        print("Chapter Citation: Ready")

    @retry(
        retry=retry_if_exception_type(RateLimitError),
        wait=wait_exponential(multiplier=1, min=2, max=8),
        stop=stop_after_attempt(3),
        reraise=True
    )
    def _invoke_llm(self, messages):
        return self.llm.invoke(messages)

    def _safe_invoke_llm(self, messages):
        try:
            return self._invoke_llm(messages)
        except RateLimitError:
            print("Groq rate limit exceeded after retries.")
            return None

    def _build_citations(self, documents):

        citations = []
        seen = set()

        for document in documents:

            chapter = document.metadata.get(
                "chapter",
                document.metadata.get("title", "অজানা অধ্যায়")
            )

            chunk_id = document.metadata.get(
                "chunk_id",
                "Unknown"
            )

            key = (chapter, chunk_id)

            if key in seen:
                continue

            seen.add(key)
            citations.append(
                f"- {chapter} (Chunk ID: {chunk_id})"
            )

        if not citations:
            return ""

        return (
            "\n\n**উৎস (Retrieved Sources):**\n"
            + "\n".join(citations)
        )

    def ask(self, question):

        if not question or not question.strip():
            return "অনুগ্রহ করে একটি প্রশ্ন লিখুন।"

        question = question.strip()

        print("\nRetrieving documents through LangChain...")

        documents = self.retriever.invoke(question)

        if not documents:
            return self.NO_ANSWER

        context_parts = []

        for document in documents:

            chapter = document.metadata.get(
                "chapter",
                "অজানা অধ্যায়"
            )

            chunk_id = document.metadata.get(
                "chunk_id",
                "Unknown"
            )

            # Keep the complete retrieved chunk as evidence.
            context_parts.append(
                f"\nঅধ্যায়: {chapter}\n"
                f"Chunk ID: {chunk_id}\n"
                f"তথ্য:\n{document.page_content}\n"
            )

        context = "\n".join(context_parts)

        print("Verifying retrieved evidence...")

        verification_response = self._safe_invoke_llm([
            SystemMessage(content=self.verification_prompt),
            HumanMessage(content=(
                f"প্রশ্ন:\n{question}\n\n"
                f"Context:\n{context}"
            ))
        ])

        if verification_response is None:
            return (
                "দুঃখিত, সার্ভারে অতিরিক্ত অনুরোধের চাপ রয়েছে। "
                "অনুগ্রহ করে কিছুক্ষণ পর আবার চেষ্টা করুন।"
            )

        verdict = verification_response.content.strip().upper()

        # Accept only an explicit YES verdict.
        if verdict != "YES":
            print("Evidence verification: REJECTED")
            return self.NO_ANSWER

        print("Evidence verification: ACCEPTED")
        print("Generating answer...")

        human_prompt = f"""
ব্যবহারকারীর প্রশ্ন:
{question}

উপন্যাস থেকে উদ্ধার করা সম্পূর্ণ তথ্য:
{context}

উপরের তথ্যের ভিত্তিতে প্রশ্নের উত্তর দাও।
প্রথমে সরাসরি উত্তর দাও।
প্রয়োজন হলে সংক্ষিপ্ত ব্যাখ্যা দাও।
একাধিক Context অংশের তথ্য প্রয়োজন হলে একত্র করো।
কোনো বাইরের তথ্য বা অনুমান যোগ করবে না।
"""

        response = self._safe_invoke_llm([
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=human_prompt)
        ])

        if response is None:
            return (
                "দুঃখিত, সার্ভারে অতিরিক্ত অনুরোধের চাপ রয়েছে। "
                "অনুগ্রহ করে কিছুক্ষণ পর আবার চেষ্টা করুন।"
            )

        answer = response.content.strip()

        if not answer:
            return self.NO_ANSWER

        citations = self._build_citations(documents)

        return answer + citations
