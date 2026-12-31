# কপালকুণ্ডলা AI

### A Bengali Literature Question Answering System using Hybrid RAG

কপালকুণ্ডলা AI is a Bengali literature assistant built around Bankim Chandra Chattopadhyay's novel **কপালকুণ্ডলা**. It uses Retrieval-Augmented Generation (RAG) to retrieve relevant passages and generate context-grounded answers in Bengali.

## Book Information

- **Book:** কপালকুণ্ডলা
- **Author:** বঙ্কিমচন্দ্র চট্টোপাধ্যায়
- **Publication:** 1870
- **Source:** https://bn.wikisource.org/
- **Language:** Bengali

## Key Features

- Full-book ingestion and text preprocessing.
- Overlapping text chunking.
- Multilingual sentence embeddings.
- FAISS semantic search.
- BM25 keyword retrieval.
- Reciprocal Rank Fusion (RRF).
- LangChain-compatible custom retriever.
- LLM-based evidence verification.
- Chapter and chunk references.
- Streamlit chat interface.
- No-answer response when evidence is insufficient.


## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| Embedding Model | intfloat/multilingual-e5-small |
| Vector Store | FAISS |
| Keyword Retrieval | BM25 |
| Hybrid Ranking | Reciprocal Rank Fusion |
| Retrieval Framework | LangChain Core |
| LLM | Groq - openai/gpt-oss-120b |
| Text Processing | BeautifulSoup, LangChain Text Splitters |
| Environment | python-dotenv |

## Embedding Model

**Model:** `intfloat/multilingual-e5-small`

This multilingual embedding model was selected because it supports semantic representation of Bengali text and produces 384-dimensional vectors.

The model uses the following prefixes:

- `query:` for user questions.
- `passage:` for document passages.

## Chunking Strategy

The project uses LangChain's `RecursiveCharacterTextSplitter`.

| Setting | Value |
|---|---:|
| Chunk Size | 800 characters |
| Chunk Overlap | 150 characters |
| Primary Separator | Bengali sentence delimiter |
| Secondary Separator | Space |
| Final Separator | Empty string |

Overlap helps preserve context across neighboring chunks.

## Dataset Statistics

| Item | Value |
|---|---:|
| Processed Chapters | 32 |
| Processed Text Characters | 158,152 |
| Text Chunks | 242 |
| Embedding Dimensions | 384 |
| FAISS Vectors | 242 |

These values describe the current local processed dataset.


## Hybrid Retrieval Architecture

The chatbot combines semantic and keyword-based retrieval.

### 1. Semantic Search

FAISS searches for passages based on the similarity between question and document embeddings.

### 2. Keyword Search

BM25 ranks passages using lexical term matching.

### 3. Reciprocal Rank Fusion (RRF)

RRF combines the rankings from semantic and keyword retrieval to produce a hybrid ranking.

### 4. Multi-Query Retrieval

The system uses deterministic alternative phrasings for predefined evaluation questions to improve retrieval coverage.

**Limitation:** Predefined query expansions do not cover every possible user question.

## LangChain Integration

A custom `HybridRAGRetriever` implements LangChain's `BaseRetriever` interface.

It connects the hybrid retrieval pipeline with LangChain's document retrieval workflow. Retrieved documents are then supplied to the LLM as supporting context.

## Evidence Verification and Answer Generation

The chatbot follows a two-stage LLM workflow:

1. **Evidence Verification:** The LLM checks whether the retrieved passages contain sufficient evidence to answer the question.
2. **Answer Generation:** If the evidence is accepted, the LLM generates an answer based on the retrieved context.

If evidence is rejected, the chatbot returns:

> দুঃখিত, প্রদত্ত উপন্যাসের অংশে এই প্রশ্নের নির্ভরযোগ্য উত্তর পাওয়া যায়নি।

Answers are instructed to reference chapter and chunk information.

**Important:** LLM-based verification is not a guaranteed fact-checking mechanism. The model may misunderstand evidence or produce incomplete answers.


## Installation and Setup

### Create virtual environment
python -m venv .venv

### Install dependencies
python -m pip install -r requirements.txt

### Configure Groq API Key
Create a .env file in the project root and add:

GROQ_API_KEY=your_groq_api_key_here

Never upload your actual API key to GitHub.

### Run the application
python -m streamlit run app.py

Open the local URL displayed by Streamlit.

## Evaluation
The project includes 10 evaluation questions in evaluation/test_questions.json.

Run the evaluation script:
python -m src.evaluate_answers

Retrieval scores do not guarantee answer accuracy. Answers require manual verification against the original novel.

## Limitations
- Bengali spelling variations may affect retrieval.
- Retrieval quality depends on chunking and embeddings.
- LLM-generated answers may contain errors.
- Evidence verification is not guaranteed to be correct.
- Query expansion currently covers predefined evaluation questions.
- API rate limits and network connectivity may affect responses.

## Future Improvements
- Improve Bengali query rewriting.
- Normalize character names and spelling variations.
- Compare different chunking strategies and embedding models.
- Improve citation and answerability validation.

## Author
Mahabub

Educational project - Applied AI / Retrieval-Augmented Generation (RAG).

## Project Tests
The tests directory contains the following test modules:
- test_chatbot.py
- test_embedding.py
- test_rag_llm.py
- test_rag_pipeline.py
- test_vector_search.py

These modules cover different components of the chatbot, embedding workflow, retrieval pipeline, and vector search.

## Project Structure
```text
Kapalkundala_AI/
|-- app.py
|-- README.md
|-- requirements.txt
|-- .env.example
|-- .gitignore
|-- data/
|   |-- raw/
|   |-- processed/
|-- evaluation/
|   |-- test_questions.json
|   |-- results.json
|   |-- test_retrieval.py
|   |-- inspect_retrieval.py
|   |-- update_prompt.py
|-- src/
|   |-- chatbot.py
|   |-- langchain_retriever.py
|   |-- rag_pipeline.py
|   |-- clean_and_chunk.py
|   |-- create_embeddings.py
|   |-- build_vector_store.py
|   |-- download_kapalkundala_full.py
|   |-- evaluate_answers.py
|-- tests/
|   |-- test_chatbot.py
|   |-- test_embedding.py
|   |-- test_rag_llm.py
|   |-- test_rag_pipeline.py
|   |-- test_vector_search.py
|-- vector_store/
    |-- faiss.index
    |-- embeddings.npy
    |-- chunk_metadata.json
```
