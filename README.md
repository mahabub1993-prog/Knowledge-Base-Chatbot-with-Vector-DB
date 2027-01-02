# Kapalkundula AI — Bengali Literature RAG Chatbot

A Bengali literature question-answering system based on **Retrieval-Augmented Generation (RAG)**.

**Book:** কপালকুণ্ডলা  
**Author:** বঙ্কিমচন্দ্র চট্টোপাধ্যায়  
**Assignment:** Knowledge Base Chatbot with Vector DB  
**Repository:** [Knowledge Base Chatbot with Vector DB](https://github.com/mahabub1993-prog/Knowledge-Base-Chatbot-with-Vector-DB)

## 1. Project Overview

Kapalkundula AI is a Bengali literature assistant that answers questions using passages retrieved from the novel *কপালকুণ্ডলা*.

The system combines multilingual semantic search, BM25 keyword retrieval, and Reciprocal Rank Fusion (RRF) to identify relevant passages. A Groq-hosted Large Language Model (LLM) then generates Bengali answers based on the retrieved evidence.

The application includes evidence verification, chapter and chunk citations, and no-answer handling when sufficient supporting evidence is unavailable.

## 2. Key Features

- Full-book ingestion from chapter subpages.
- Bengali text cleaning and preprocessing.
- Overlapping text chunking.
- Multilingual sentence embeddings.
- FAISS-based semantic retrieval.
- BM25 keyword retrieval.
- Hybrid ranking using Reciprocal Rank Fusion.
- Multi-query retrieval with predefined query expansions.
- LangChain-compatible custom retriever.
- Groq LLM integration.
- Evidence verification before answer generation.
- Retrieved chapter and chunk citations.
- No-answer response for insufficient evidence.
- Streamlit-based Bengali chat interface.
- Ten evaluation questions with expected answers.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| Embedding Model | intfloat/multilingual-e5-small |
| Vector Database | FAISS |
| Keyword Retrieval | BM25 |
| Hybrid Ranking | Reciprocal Rank Fusion |
| Retrieval Framework | LangChain Core |
| LLM Integration | LangChain Groq |
| LLM Provider | Groq |
| LLM Model | openai/gpt-oss-120b |
| Text Processing | BeautifulSoup, LangChain Text Splitters |
| Environment Management | python-dotenv |

## 4. Dataset and Processing

**Book:** কপালকুণ্ডলা  
**Author:** বঙ্কিমচন্দ্র চট্টোপাধ্যায়  
**Source:** [Bengali Wikisource](https://bn.wikisource.org/wiki/কপালকুণ্ডলা_(বঙ্কিমচন্দ্র_চট্টোপাধ্যায়,_১৮৭০))

The project collects the novel's chapter subpages and processes the text for retrieval.

### Dataset Statistics

| Item | Value |
|---|---:|
| Processed Chapters | 32 |
| Text Chunks | 172 |
| Chunk Size | 1,200 characters |
| Chunk Overlap | 200 characters |
| Embedding Dimensions | 384 |
| FAISS Vectors | 172 |

These values describe the current processed local dataset.

### Chunking Strategy

The project uses LangChain's `RecursiveCharacterTextSplitter`.

- Chunk size: 1,200 characters.
- Chunk overlap: 200 characters.
- Bengali sentence delimiters and paragraph boundaries are prioritized during splitting.

Overlapping chunks help preserve contextual information between neighboring passages.

## 5. Embedding Model

**Model:** `intfloat/multilingual-e5-small`

The multilingual embedding model supports Bengali text and generates 384-dimensional embeddings.

The system uses:

- `query:` prefix for user questions.
- `passage:` prefix for document passages.

Embeddings are normalized before similarity-based retrieval.

## 6. Hybrid Retrieval Architecture

The retrieval system combines two retrieval methods.

### Semantic Retrieval

FAISS searches for passages using the similarity between question embeddings and stored document embeddings.

### Keyword Retrieval

BM25 ranks passages using lexical term matching.

### Reciprocal Rank Fusion

The system combines semantic and keyword rankings through Reciprocal Rank Fusion (RRF).

### Multi-Query Retrieval

Predefined alternative phrasings are used for selected evaluation questions to improve retrieval coverage.

Retrieval quality may vary with Bengali spelling variations, character-name variations, and question wording.

## 7. RAG Workflow

```text
User Question
      |
      v
Question Processing
      |
      v
Query Expansion
      |
      v
+-----------------------+
|   Hybrid Retrieval    |
|                       |
|   FAISS Semantic      |
|   BM25 Keyword        |
+-----------------------+
      |
      v
Reciprocal Rank Fusion
      |
      v
LangChain Retriever
      |
      v
Retrieved Evidence
      |
      v
LLM Evidence Verification
      |
      +------ Insufficient Evidence
      |                |
      |                v
      |          No-Answer Response
      |
      +------ Sufficient Evidence
                       |
                       v
                Bengali Answer
                       |
                       v
              Chapter Citations
```

## 8. LLM Integration and Evidence Verification

The project uses LangChain's `ChatGroq` integration with:

**Model:** `openai/gpt-oss-120b`

The chatbot follows a two-stage LLM workflow.

### Stage 1: Evidence Verification

The LLM checks whether retrieved passages contain sufficient evidence to answer the question.

It is instructed to reject unsupported assumptions and insufficient or ambiguous evidence.

### Stage 2: Answer Generation

When the evidence is accepted, a second LLM request generates a Bengali answer using the retrieved passages.

### No-Answer Handling

When sufficient evidence is unavailable, the chatbot returns:

> দুঃখিত, প্রদত্ত উপন্যাসের অংশে এই প্রশ্নের নির্ভরযোগ্য উত্তর পাওয়া যায়নি।

### Chapter and Chunk Citations

Citations are generated programmatically using retrieved document metadata.

Each citation identifies the chapter title and corresponding chunk ID.

Citations identify retrieved passages; they do not independently guarantee that every generated statement is supported by those passages.

## 9. Installation and Setup

### Prerequisites

- Python 3.12 recommended.
- Git.
- Groq API key.
- Internet connection for initial dependency and embedding-model setup.

### Step 1: Clone the Repository

```bash
git clone https://github.com/mahabub1993-prog/Knowledge-Base-Chatbot-with-Vector-DB.git
cd Knowledge-Base-Chatbot-with-Vector-DB
```

### Step 2: Create a Virtual Environment

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
python -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4: Configure the API Key

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Never upload your actual API key to GitHub.

### Step 5: Run the Application

```bash
python -m streamlit run app.py
```

Open the local Streamlit URL displayed in the terminal.

## 10. Evaluation

The project includes ten evaluation questions and their expected answers.

Evaluation files:

- `evaluation/test_questions.json`
- `evaluation/expected_answers.json`
- `evaluation/results.json`

Run the evaluation:

```bash
python -m src.evaluate_answers
```

The evaluation requires Groq API requests for evidence verification and answer generation.

Results may be affected by:

- API rate limits.
- Retrieval quality.
- Model-generated answer variations.
- Network and server availability.

**Important:** A successfully written evaluation record does not necessarily indicate a correct answer. Results must be manually reviewed against the original novel.

## 11. Tests

The `tests/` directory contains test modules covering:

- Chatbot functionality.
- Embedding workflow.
- RAG and LLM integration.
- Retrieval pipeline.
- Vector search.

## 12. Limitations

1. Bengali spelling variations may affect retrieval.
2. Predefined query expansions do not cover every possible question.
3. Retrieval quality depends on chunking and embedding choices.
4. LLM-generated answers may be incomplete or inaccurate.
5. LLM-based evidence verification is not a guaranteed fact-checking mechanism.
6. Retrieved-source citations do not guarantee sentence-level factual support.
7. Groq API rate limits and network failures may interrupt answer generation.
8. The system may decline to answer when relevant evidence is not retrieved.

## 13. Future Improvements

- Improve Bengali query rewriting.
- Normalize character names and spelling variations.
- Compare alternative embedding models and chunking strategies.
- Improve evidence-to-answer validation.
- Develop more reliable sentence-level citations.
- Expand the Bengali evaluation dataset.
- Improve API failure and retry handling.

## 14. Project Structure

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
|
|-- tests/
|   |-- test_chatbot.py
|   |-- test_embedding.py
|   |-- test_rag_llm.py
|   |-- test_rag_pipeline.py
|   |-- test_vector_search.py
|
|-- docs/
|   |-- evidence/
|
|-- vector_store/
    |-- faiss.index
    |-- embeddings.npy
    |-- chunk_metadata.json
```

## Author

**Mahabub**

Educational project — Applied AI / Retrieval-Augmented Generation.

**Assignment:** Knowledge Base Chatbot with Vector DB  
**Project:** Kapalkundula AI
