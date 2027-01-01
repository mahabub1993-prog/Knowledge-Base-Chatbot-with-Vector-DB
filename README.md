# Assignment — Knowledge Base Chatbot with Vector DB

# কপালকুণ্ডলা AI (Kapalkundala AI)

### A Bengali Literature Question Answering System Using Hybrid RAG

**Project:** Kapalkundala AI  
**Book:** কপালকুণ্ডলা  
**Author:** বঙ্কিমচন্দ্র চট্টোপাধ্যায়

Kapalkundala AI is a Bengali literature question-answering assistant built using Retrieval-Augmented Generation (RAG).

The system retrieves relevant passages from the novel *কপালকুণ্ডলা* and uses a Large Language Model (LLM) to generate context-grounded answers in Bengali.

It combines multilingual semantic search, BM25 keyword retrieval, and Reciprocal Rank Fusion (RRF). A LangChain-compatible retriever connects the retrieval pipeline to the LLM.

The chatbot also includes evidence verification, retrieved-source citations, and a no-answer response when sufficient supporting evidence is not available.

## 1. Book Information

| Item | Details |
|---|---|
| Book Title | কপালকুণ্ডলা |
| Author | বঙ্কিমচন্দ্র চট্টোপাধ্যায় |
| Publication Year | 1870 |
| Source | [Bengali Wikisource — কপালকুণ্ডলা](https://bn.wikisource.org/wiki/কপালকুণ্ডলা_(বঙ্কিমচন্দ্র_চট্টোপাধ্যায়,_১৮৭০)) |
| Language | Bengali |
| Book Type | Novel |

The project collects the novel's chapter subpages rather than relying only on the main book page.

## 2. Key Features

- Full-book ingestion from chapter subpages.
- Bengali text preprocessing and overlapping chunking.
- Multilingual sentence embeddings.
- FAISS-based semantic retrieval.
- BM25 keyword retrieval.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Multi-query retrieval with predefined query expansions.
- LangChain-compatible custom retriever.
- Groq LLM integration.
- LLM-based evidence verification.
- Retrieved chapter and chunk citations.
- No-answer handling when evidence is insufficient.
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
| LLM Integration | LangChain Groq |
| LLM Provider | Groq |
| LLM Model | openai/gpt-oss-120b |
| Text Processing | BeautifulSoup, LangChain Text Splitters |
| Environment Management | python-dotenv |

## 4. Embedding Model

**Model:** `intfloat/multilingual-e5-small`

This model was selected because it supports multilingual semantic representations, including Bengali text.

It generates 384-dimensional embeddings, making it suitable for this lightweight vector-search project.

The model uses the following prefixes:

- `query:` for user questions.
- `passage:` for document passages.

Using a multilingual embedding model helps retrieve Bengali passages based on semantic similarity rather than relying exclusively on exact keyword matches.

## 5. Chunking Strategy

The project uses LangChain's `RecursiveCharacterTextSplitter`.

| Setting | Value |
|---|---:|
| Chunk Size | 800 characters |
| Chunk Overlap | 150 characters |
| Primary Separator | Bengali sentence delimiter |
| Secondary Separator | Space |
| Final Separator | Empty string |

The overlap preserves contextual information between neighboring chunks and helps reduce information loss at chunk boundaries.

## 6. Dataset Statistics

The current processed dataset contains:

| Item | Value |
|---|---:|
| Processed Chapters | 32 |
| Processed Text Characters | 158,152 |
| Text Chunks | 242 |
| Embedding Dimensions | 384 |
| FAISS Vectors | 242 |

These statistics describe the processed local dataset used by the project.

## 7. Hybrid Retrieval Architecture

The chatbot combines semantic and keyword-based retrieval.

### 7.1 Semantic Search

FAISS searches for passages based on the similarity between question embeddings and document embeddings.

### 7.2 Keyword Search

BM25 ranks passages using lexical term matching.

### 7.3 Reciprocal Rank Fusion (RRF)

RRF combines semantic and keyword rankings to produce a hybrid ranking.

### 7.4 Multi-Query Retrieval

The system uses deterministic alternative phrasings for predefined evaluation questions to improve retrieval coverage.

**Limitation:** Predefined query expansions do not cover every possible user question. Retrieval quality may vary with Bengali spelling, wording, and character-name variations.

## 8. LangChain Retriever and LLM Integration

A custom `HybridRAGRetriever` implements LangChain's `BaseRetriever` interface.

It connects the existing FAISS and BM25 hybrid retrieval pipeline with LangChain's document retrieval workflow.

The retriever returns LangChain `Document` objects containing:

- Retrieved passage text.
- Chapter title.
- Chunk ID.
- Retrieval score.
- Query-match information when available.

The chatbot uses LangChain's `ChatGroq` integration to communicate with the Groq-hosted LLM.

**Model:** `openai/gpt-oss-120b`

The retrieved documents are passed to the LLM as contextual evidence for answering user questions.

## 9. Evidence Verification and Answer Generation

The chatbot follows a two-stage LLM workflow.

### Stage 1: Evidence Verification

The first LLM request checks whether the retrieved passages contain sufficient evidence to answer the user's question.

The verification prompt instructs the model to:

- Use only the retrieved context.
- Check for a direct relationship between the question and evidence.
- Reject unsupported assumptions.
- Return `YES` when sufficient evidence is available.
- Return `NO` when evidence is insufficient or ambiguous.

### Stage 2: Answer Generation

If evidence is accepted, a second LLM request generates a Bengali answer using the retrieved passages.

The answer is instructed to remain within the supplied context and avoid unsupported external information.

### No-Answer Handling

If evidence verification rejects the retrieved context, the chatbot returns:

> দুঃখিত, প্রদত্ত উপন্যাসের অংশে এই প্রশ্নের নির্ভরযোগ্য উত্তর পাওয়া যায়নি।

The chatbot also returns this response when no documents are retrieved or the generated answer is empty.

### Chapter and Chunk Citations

The chatbot builds citations directly from the metadata of retrieved LangChain documents.

Each citation contains:

- Retrieved chapter title.
- Corresponding chunk ID.

These citations are appended programmatically after the generated answer.

This approach avoids relying entirely on the LLM to invent chapter references.

**Citation limitation:** Citations identify retrieved source passages, not independently verified sentence-level quotations. A retrieved passage may not support every statement in a generated answer.

## 10. Installation and Setup

### Prerequisites

- Python 3.12 (development environment).
- Git.
- Groq API key.
- Internet connection for initial dependency and embedding-model setup.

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

Evaluation files:

- `evaluation/test_questions.json`
- `evaluation/expected_answers.json`
- `evaluation/results.json`

Run the evaluation script:

```bash
python -m src.evaluate_answers
```

The evaluation process uses the LLM API. Its results may be affected by:

- API rate limits.
- Retrieval quality.
- Model-generated answer variations.
- Network and server availability.

Evaluation outputs should be manually checked against the original novel.

A successful API response does not automatically mean that an answer is factually correct.

## 12. Project Tests

The `tests` directory contains test modules for different components:

- `test_chatbot.py`
- `test_embedding.py`
- `test_rag_llm.py`
- `test_rag_pipeline.py`
- `test_vector_search.py`

These modules are intended to cover chatbot functionality, embedding workflow, retrieval pipeline, LLM integration, and vector search.

## 13. Limitations

The project has several known limitations:

1. Bengali spelling variations and alternative character names may affect retrieval.
2. Predefined query expansions do not cover every possible question.
3. Retrieval quality depends on chunking and embedding choices.
4. LLM-generated Bengali answers may be incomplete or inaccurate.
5. LLM-based evidence verification is not a guaranteed fact-checking mechanism.
6. Retrieved-source citations do not guarantee that every generated statement is supported by the cited passage.
7. Groq API rate limits, server errors, and network connectivity may interrupt answer generation.
8. The system may decline to answer when relevant evidence is not included in the retrieved passages.

These limitations are documented to distinguish successful retrieval from reliable answer generation.

## 14. Future Improvements

- Improve Bengali query rewriting.
- Normalize character names and spelling variations.
- Compare different chunking strategies and embedding models.
- Improve evidence-to-answer validation.
- Develop more reliable sentence-level citations.
- Expand evaluation with additional Bengali questions.
- Improve handling of API failures and model response limitations.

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
