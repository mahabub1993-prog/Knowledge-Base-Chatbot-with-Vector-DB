"""LangChain-compatible retriever for the Kapalkundala Hybrid RAG system."""

from typing import Any

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from pydantic import ConfigDict


class HybridRAGRetriever(BaseRetriever):
    """Wrap the existing FAISS + BM25 + RRF pipeline as a LangChain retriever."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    rag_pipeline: Any
    top_k: int = 10
    candidate_k: int = 20

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:

        results = self.rag_pipeline.retrieve_multi_query(
            query,
            top_k=self.top_k,
            candidate_k=self.candidate_k
        )

        documents = []

        for result in results:
            metadata = {
                "chunk_id": result["chunk_id"],
                "chapter": result["title"],
                "score": float(result["score"])
            }

            if "query_matches" in result:
                metadata["query_matches"] = int(
                    result["query_matches"]
                )

            documents.append(
                Document(
                    page_content=result["text"],
                    metadata=metadata
                )
            )

        return documents
