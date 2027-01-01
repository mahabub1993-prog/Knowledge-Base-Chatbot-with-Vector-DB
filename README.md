# Assignment — Knowledge Base Chatbot with Vector DB

# কপালকুণ্ডলা AI (Kapalkundala AI)

### A Bengali Literature Question Answering System Using Hybrid RAG

**Project:** Kapalkundala AI  
**Book:** কপালকুণ্ডলা  
**Author:** বঙ্কিমচন্দ্র চট্টোপাধ্যায়

Kapalkundala AI is a Bengali literature question-answering assistant built using Retrieval-Augmented Generation (RAG). It retrieves relevant passages from the novel *কপালকুণ্ডলা* and generates context-grounded answers in Bengali with chapter references.

The system is designed to answer questions using the book's content and to decline questions when sufficient supporting evidence cannot be found.

## 1. Book Information

| Item | Details |
|---|---|
| Book Title | কপালকুণ্ডলা |
| Author | বঙ্কিমচন্দ্র চট্টোপাধ্যায় |
| Publication Year | 1870 |
| Source | [Bengali Wikisource — কপালকুণ্ডলা](https://bn.wikisource.org/wiki/কপালকুণ্ডলা_(বঙ্কিমচন্দ্র_চট্টোপাধ্যায়,_১৮৭০)) |
| Language | Bengali |
| Book Type | Novel |

The project collects the book's chapter subpages rather than relying only on its main page.

## 2. Key Features

- Full-book ingestion and text preprocessing.
- Overlapping text chunking.
- Multilingual sentence embeddings for Bengali text.
- FAISS-based semantic search.
- BM25 keyword retrieval.
- Reciprocal Rank Fusion (RRF) for hybrid ranking.
- LangChain-compatible custom retriever.
- LLM-based evidence verification.
- Chapter and chunk references in answers.
- No-answer handling when supporting evidence is insufficient.
- Streamlit-based chat interface.
- Ten evaluation questions with expected answers.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| Embedding Model | intfloat/multilingual-e5-small |
| Vector Store | FAISS |
| Keyword Retrieval | BM25 |
| Hybrid Ranking | Reciprocal Rank Fusion |
| Retrieval Framework | LangChain Core |
| LLM | Groq — openai/gpt-oss-120b |
| Text Processing | BeautifulSoup, LangChain Text Splitters |
| Environment Management | python-dotenv |

## 4. Embedding Model

**Model:** `intfloat/multilingual-e5-small`

This model was selected because it supports multilingual semantic representations, including Bengali text.

It produces 384-dimensional embeddings, making it suitable for this lightweight vector-search project.

The model uses these prefixes:

- `query:` for user questions.
- `passage:` for document passages.

Using a multilingual embedding model helps the system retrieve Bengali passages based on semantic similarity rather than relying only on exact keyword matches.

## 5. Chunking Strategy

The project uses LangChain's `RecursiveCharacterTextSplitter`.

| Setting | Value |
|---|---:|
| Chunk Size | 800 characters |
| Chunk Overlap | 150 characters |
| Primary Separator | Bengali sentence delimiter |
| Secondary Separator | Space |
| Final Separator | Empty string |

The overlap preserves some contextual information between neighboring chunks and helps reduce information loss at chunk boundaries.

## 6. Dataset Statistics

The current processed dataset contains:

| Item | Value |
|---|---:|
| Processed Chapters | 32 |
| Processed Text Characters | 158,152 |
| Text Chunks | 242 |
| Embedding Dimensions | 384 |
| FAISS Vectors | 242 |

These statistics describe the processed local dataset used by the current project.

## 7. Hybrid Retrieval Architecture

The chatbot combines semantic and keyword-based retrieval.

### 7.1 Semantic Search

FAISS searches for passages based on the similarity between question embeddings and document embeddings.

### 7.2 Keyword Search

BM25 ranks passages using lexical term matching.

### 7.3 Reciprocal Rank Fusion (RRF)

RRF combines the rankings from semantic and keyword retrieval to produce a hybrid ranking.

### 7.4 Multi-Query Retrieval

The system uses deterministic alternative phrasings for predefined evaluation questions to improve retrieval coverage.

**Limitation:** Predefined query expansions do not cover every possible user question.

## 8. LangChain Integration

A custom `HybridRAGRetriever` implements LangChain's `BaseRetriever` interface.

It connects the hybrid retrieval pipeline with LangChain's document retrieval workflow. Retrieved documents are supplied to the LLM as supporting context.

## 9. Evidence Verification and Answer Generation

The chatbot follows a two-stage LLM workflow.

### Stage 1: Evidence Verification

The LLM checks whether the retrieved passages contain sufficient evidence to answer the user's question.

### Stage 2: Answer Generation

If the evidence is accepted, the LLM generates an answer based on the retrieved context.

If the evidence is rejected, the chatbot returns:

> দুঃখিত, প্রদত্ত উপন্যাসের অংশে এই প্রশ্নের নির্ভরযোগ্য উত্তর পাওয়া যায়নি।

Answers are instructed to reference chapter and chunk information.

**Important:** LLM-based evidence verification is not a guaranteed fact-checking mechanism. The model may misunderstand evidence or generate incomplete answers. Generated answers should be checked against the original novel.

## 10. Installation and Setup

### Prerequisites

- Python 3.12 (tested development environment)
- Git
- Groq API key
- Internet connection for initial dependency and embedding-model setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/mahabub1993-prog/Knowledge-Base-Chatbot-with-Vector-DB.git
cd Knowledge-Base-Chatbot-with-Vector-DB
```

### Step 2: Create a Virtual Environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4: Configure the Groq API Key

Create a `.env` file in the project root directory and add:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Never upload your actual API key to GitHub.

### Step 5: Run the Application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal by Streamlit.

## 11. Evaluation

The project includes ten evaluation questions and their expected answers.

Files:

- `evaluation/test_questions.json`
- `evaluation/expected_answers.json`

Run the evaluation script:

```bash
python -m src.evaluate_answers
```

**Evaluation note:** The evaluation script uses the LLM API. Results may be affected by API rate limits, retrieval quality, and model-generated answer variations. Evaluation outputs should be manually checked against the original novel. A successful API response does not automatically mean that an answer is correct.

## 12. Project Tests

The `tests` directory contains the following test modules:

- `test_chatbot.py`
- `test_embedding.py`
- `test_rag_llm.py`
- `test_rag_pipeline.py`
- `test_vector_search.py`

These modules cover different components of the chatbot, embedding workflow, retrieval pipeline, LLM integration, and vector search.

## 13. Limitations

- Bengali spelling variations may affect retrieval.
- Retrieval quality depends on chunking and embedding choices.
- LLM-generated answers may contain errors.
- Evidence verification is not guaranteed to be correct.
- Query expansion currently covers predefined evaluation questions.
- Groq API rate limits and network connectivity may affect responses.

## 14. Future Improvements

- Improve Bengali query rewriting.
- Normalize character names and spelling variations.
- Compare different chunking strategies and embedding models.
- Improve citation and answerability validation.
- Expand evaluation with additional Bengali questions.

## 15. Project Structure

```text
Knowledge-Base-Chatbot-with-Vector-DB/
|
|-- app.py
|-- README.md
|-- requirements.txt
|-- .env.example
|-- .gitignore
|
|-- data/
|   |-- raw/
|   |-- processed/
|
|-- evaluation/
|   |-- test_questions.json
|   |-- expected_answers.json
|   |-- results.json
|   |-- inspect_retrieval.py
|   |-- test_retrieval.py
|   |-- update_prompt.py
|
|-- src/
|   |-- chatbot.py
|   |-- langchain_retriever.py
|   |-- rag_pipeline.py
|   |-- clean_and_chunk.py
|   |-- create_embeddings.py
|   |-- build_vector_store.py
|   |-- download_kapalkundala_full.py
|   |-- prepare_dataset.py
|   |-- validate_kapalkundala.py
|   |-- evaluate_answers.py
|   |-- inspect_retrieval.py
|   |-- archive/
|
|-- tests/
|   |-- test_chatbot.py
|   |-- test_embedding.py
|   |-- test_rag_llm.py
|   |-- test_rag_pipeline.py
|   |-- test_vector_search.py
|
|-- vector_store/
    |-- faiss.index
    |-- embeddings.npy
    |-- chunk_metadata.json
```

## Author

**Mahabub**

Educational project — Applied AI / Retrieval-Augmented Generation (RAG).

**Assignment:** Knowledge Base Chatbot with Vector DB  
**Project:** Kapalkundala AI