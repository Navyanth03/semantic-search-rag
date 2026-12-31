# Semantic Search & RAG from Scratch

A hands-on Python implementation of semantic search, cross-encoder re-ranking, Retrieval-Augmented Generation (RAG), and automated evaluation using Sentence Transformers and Google Gemini.

Built from scratch without relying on frameworks such as LangChain or LangGraph.

## Features

- **Keyword Search:** TF-IDF-based document retrieval.
- **Semantic Search:** Dense vector embeddings and cosine similarity.
- **Top-K Retrieval:** Retrieve the most relevant documents for a query.
- **Re-ranking:** Cross-encoder-based relevance scoring.
- **RAG:** Context-aware answer generation using Google Gemini.
- **Source Citations:** Generate answers with references to retrieved documents.
- **Abstention:** Return "I don't know" when sufficient information is unavailable.
- **Evaluation:** Automated retrieval and answer correctness checks.

## Architecture

```mermaid
flowchart TD
    A[User Query] --> B[Bi-Encoder]
    B --> C[Query Embedding]
    D[Knowledge Base] --> E[Document Embeddings]
    E --> F[Semantic Search]
    C --> F
    F --> G[Top-K Documents]
    G --> H[Cross-Encoder Re-ranking - Optional]
    G --> I[Prompt Construction]
    H --> I
    I --> J[Google Gemini LLM]
    J --> K[Answer with Citations]
    J --> L[I don't know]
```

## Tech Stack

| Technology            | Purpose                            |
| --------------------- | ---------------------------------- |
| Python                | Core implementation                |
| Sentence Transformers | Embedding generation and retrieval |
| all-MiniLM-L6-v2      | Bi-encoder model                   |
| ms-marco-MiniLM-L6-v2 | Cross-encoder model                |
| Scikit-learn          | TF-IDF and cosine similarity       |
| Google Gemini         | LLM answer generation              |
| Python-dotenv         | Environment variable management    |
| Docker                | Isolated development environment   |

## Project Structure

```text
semantic-search-rag/
├── semantic_search.py
├── reranking.py
├── rag.py
├── eval.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Navyanth03/semantic-search-rag.git
cd semantic-search-rag
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure the API key

Generate an API key from [Google AI Studio](https://aistudio.google.com/apikey).

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_api_key_here
```

Do not commit your actual API key to GitHub.

### 4. Run the implementations

**Semantic Search**

```bash
python semantic_search.py
```

**Cross-Encoder Re-ranking**

```bash
python reranking.py
```

**RAG Pipeline**

```bash
python rag.py
```

**Automated Evaluation**

```bash
python eval.py
```

## Example Queries

The following are illustrative expected outputs:

| Question                             | Expected Answer                                                  |
| ------------------------------------ | ---------------------------------------------------------------- |
| Can I take a vacation?               | Employees get 20 days of paid leave each year. [1]               |
| How often are laptops replaced?      | Every three years. [1]                                           |
| Does the company sponsor work visas? | The company sponsors H-1B petitions for full-time engineers. [1] |
| How many sick leave days do I get?   | I don't know                                                     |
| What is the capital of France?       | I don't know                                                     |

Citation numbers depend on the retrieved document order.

## RAG Pipeline

1. **Retrieval:** Retrieve the top-K relevant documents using semantic search.
2. **Augmentation:** Combine retrieved documents and the user query into a structured prompt.
3. **Generation:** Pass the augmented prompt to Gemini to generate a grounded answer.

Cross-encoder re-ranking is implemented separately and can optionally be integrated into the retrieval pipeline.

## Evaluation

The evaluation pipeline measures:

- **Hit Rate@K:** Whether the correct document appears among the top-K retrieved documents.
- **Answer Correctness:** Whether the generated answer contains the expected information.
- **Abstention:** Whether the system returns "I don't know" for unsupported questions.

The current evaluation uses keyword matching rather than comprehensive semantic correctness or citation verification.

## Future Improvements

- [ ] FAISS integration
- [ ] ChromaDB integration
- [ ] Document ingestion and chunking integration
- [ ] Hybrid search
- [ ] Metadata filtering
- [ ] Advanced RAG evaluation
- [ ] Citation validation
- [ ] Retrieval latency benchmarking

## Learning Objectives

- Understand vector embeddings and cosine similarity.
- Compare keyword search with semantic search.
- Understand bi-encoder and cross-encoder architectures.
- Build an end-to-end RAG pipeline from scratch.
- Generate grounded answers with source citations.
- Evaluate retrieval and generation independently.
