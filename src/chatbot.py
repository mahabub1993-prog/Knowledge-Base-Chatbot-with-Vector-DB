"""Kapalkundala Bengali RAG Chatbot with Evidence Verification and Citations."""

import os
from pathlib import Path

from groq import RateLimitError
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from .rag_pipeline import RAGPipeline
from .langchain_retriever import HybridRAGRetriever


class KapalkundalaChatbot:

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

        print("Initializing Kapalkundala Chatbot...")

        self.rag = RAGPipeline()

        self.retriever = HybridRAGRetriever(
            rag_pipeline=self.rag,
            top_k=5,
            candidate_k=20
        )

        self.llm = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0.2,
            api_key=api_key,
            max_tokens=512,
            max_retries=0
        )

        self.verification_prompt = """
তুমি একটি RAG Evidence Verification System।

তোমার কাজ হলো প্রশ্নের উত্তর দেওয়ার মতো
সরাসরি প্রমাণ Context-এ আছে কি না যাচাই করা।

নিয়ম:

1. শুধুমাত্র প্রদত্ত Context বিবেচনা করবে।
2. প্রশ্নের বিষয় ও Context-এর তথ্যের মধ্যে
   সরাসরি সম্পর্ক থাকতে হবে।
3. শুধু একই চরিত্রের নাম থাকলেই প্রমাণ হিসেবে
   গ্রহণ করবে না।
4. প্রশ্নে যে ঘটনা, পরিচয়, সময়, স্থান বা সম্পর্ক
   জানতে চাওয়া হয়েছে, তার প্রমাণ থাকতে হবে।
5. অনুমান, বাইরের জ্ঞান বা সাধারণ সাহিত্যজ্ঞান
   ব্যবহার করবে না।
6. উত্তর দেওয়ার মতো পর্যাপ্ত প্রমাণ থাকলে
   শুধু YES লিখবে।
7. পর্যাপ্ত প্রমাণ না থাকলে শুধু NO লিখবে।
8. Context পরস্পরবিরোধী বা অস্পষ্ট হলে NO লিখবে।

শুধু YES অথবা NO লিখবে।
"""

        self.system_prompt = """
তুমি বঙ্কিমচন্দ্র চট্টোপাধ্যায়ের কপালকুণ্ডলা
উপন্যাসভিত্তিক একজন বাংলা সাহিত্য সহকারী।

কঠোর নিয়ম:

1. শুধুমাত্র প্রদত্ত Context-এর প্রমাণ ব্যবহার করবে।
2. প্রশ্নের সঙ্গে সরাসরি সম্পর্কিত তথ্য শনাক্ত করবে।
3. চরিত্রের নাম, ধর্ম, সম্পর্ক বা পরিচয় পরিবর্তন করবে না।
4. ঘটনাগুলোর সময়ক্রম বজায় রাখবে।
5. প্রশ্নের সঙ্গে সম্পর্কহীন তথ্য ব্যবহার করবে না।
6. Context-এর তথ্য অস্পষ্ট হলে অনুমান করবে না।
7. নিজের সাহিত্যজ্ঞান থেকে নতুন তথ্য যোগ করবে না।
8. প্রথমে সরাসরি উত্তর দেবে।
9. উত্তর সহজ, স্বাভাবিক ও প্রাঞ্জল বাংলায় দেবে।
10. Context-এর বাইরে কোনো অধ্যায় বা তথ্যের citation তৈরি করবে না।
11. Context-এ নির্ভরযোগ্য প্রমাণ না থাকলে উত্তর দেবে না।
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
        """Build source citations directly from retrieved document metadata."""

        citations = []
        seen = set()

        for document in documents:
            chapter = document.metadata.get(
                "chapter",
                "অজানা অধ্যায়"
            )

            chunk_id = document.metadata.get(
                "chunk_id",
                "Unknown"
            )

            citation_key = (chapter, chunk_id)

            if citation_key in seen:
                continue

            seen.add(citation_key)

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

            context_parts.append(
                f"\nঅধ্যায়: {chapter}\n"
                f"Chunk ID: {chunk_id}\n"
                f"তথ্য: {document.page_content[:600]}\n"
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

        if verdict != "YES":
            print("Evidence verification: REJECTED")
            return self.NO_ANSWER

        print("Evidence verification: ACCEPTED")
        print("Generating answer...")

        human_prompt = f"""
ব্যবহারকারীর প্রশ্ন:
{question}

উপন্যাস থেকে উদ্ধার করা তথ্য:
{context}

প্রশ্নের উত্তর শুধুমাত্র উপরের তথ্য থেকে দাও।
প্রথমে সরাসরি উত্তর দাও।
প্রয়োজন হলে সংক্ষিপ্ত ব্যাখ্যা দাও।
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
