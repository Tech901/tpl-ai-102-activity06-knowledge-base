---
title: "Activity 6 - Neighborhood Knowledge Base"
type: lab
version: "1.0.0"
time_estimate: "3-4 hours"
ai102_objectives:
  - "6.1 - Implement an Azure AI Search solution"
  - "2.1 - Evaluate models and flows"
week: 7
domain: "Knowledge mining and RAG"
github_template: "activity06-knowledge-base"
output_contract: "result.json, eval_report.json"
prerequisite_labs: ["activity01-hello-azure-ai"]
---

# Activity 6 — Neighborhood Knowledge Base

Build a complete Retrieval-Augmented Generation (RAG) pipeline for the Memphis Neighborhood Knowledge Base. You will chunk and index city documents, generate grounded answers with citations, defend against adversarial prompts, and evaluate your pipeline's quality.

## Learning Objectives

By the end of this activity you will be able to:

- Split long documents into overlapping chunks suitable for embedding
- Generate vector embeddings and create an Azure AI Search index
- Retrieve relevant context and generate grounded answers with `[source_N]` citations
- Design a system prompt that refuses out-of-scope and adversarial queries
- Evaluate RAG quality using faithfulness, relevance, and groundedness metrics
- Track token usage and estimate operational costs

## Prerequisites

- Activity 1 completed (Azure AI environment working)
- Environment variables configured in Codespaces (see `.env.example`)
- Familiarity with Azure AI Search concepts from lecture

## Your Unique Corpus

Each student gets a **unique 20-document subset** of the 40-document Memphis corpus. Your subset is determined by the `STUDENT_CORPUS_SEED` environment variable. This means your answers, chunk counts, and evaluation scores will differ from your classmates — there is no single "right answer" to copy.

> [!IMPORTANT]
> Your `STUDENT_CORPUS_SEED` is pre-configured as a Codespaces secret. Do not change it. The seed ensures your work is uniquely yours and reproducible for grading.

## Activity Structure

| Step | Task | Module(s) | AI-102 Domain |
|------|------|-----------|---------------|
| 1 | Load corpus (20-doc subset) | `app/main.py` | 6.1 |
| 2 | Chunk documents (sliding window) | `app/chunker.py` | 6.1 |
| 3a | Generate embeddings (~15 min) | `app/embeddings.py` | 6.1 |
| 3b | Create search index (~20 min) | `app/indexer.py` | 6.1 |
| 3c | Upload chunks (~10 min) | `app/indexer.py` | 6.1 |
| 4 | Retrieve + format context | `app/retriever.py`, `app/grounding.py` | 6.1 |
| 5 | Generate grounded answers | `app/answer.py`, `app/grounding.py` | 6.1 |
| 6 | Evaluate RAG quality | `app/rag_metrics.py`, `app/eval_runner.py`, `app/cost_tracker.py` | 2.1 |

---

## Part 1: Chunk and Index (Steps 1-3)

### Step 1 — Load Your Corpus

Open `app/main.py` and implement the `load_corpus()` function. You need to:

1. Load `data/documents.json` (40 Memphis city documents)
2. Read the `STUDENT_CORPUS_SEED` environment variable
3. Use `random.seed()` and `random.sample()` to select exactly 20 documents

The 40 documents include ordinances, development plans, and public records from Memphis neighborhoods. Your seed determines which 20 you work with.

> [!TIP]
> Use `os.path.join(os.path.dirname(__file__), "..", "data", "documents.json")` to build the path relative to the app directory.

> [!NOTE]
> **Self-Check** (5 points)
> ```bash
> python -c "from app.main import load_corpus; c = load_corpus(); print(f'Loaded {len(c)} docs'); assert len(c) == 20, 'Expected 20 docs'"
> ```

### Step 2 — Chunk Documents

Open `app/chunker.py` and implement `chunk_document()` and `chunk_corpus()`.

The sliding-window chunking strategy:
1. Split text into words
2. Use `estimate_tokens()` to calculate how many words fit in `chunk_size` tokens
3. Slide the window forward by `(chunk_size - overlap)` tokens each step
4. Attach metadata (doc_id, title, source_type, neighborhood, date) to each chunk

Each chunk dict must include an `id` field formatted as `"{doc_id}_chunk_{chunk_index}"`.

> [!NOTE]
> The `estimate_tokens()` function uses a 1.3x word-to-token ratio. To get N tokens worth of words, divide by 1.3: `words_per_chunk = int(chunk_size / 1.3)`.

> [!NOTE]
> **Self-Check** (5 points)
> ```bash
> python -c "from app.main import load_corpus; from app.chunker import chunk_corpus; c = load_corpus(); chunks = chunk_corpus(c); print(f'{len(chunks)} chunks from {len(c)} docs'); assert len(chunks) > 0"
> ```

### Step 3 — Embed, Create Index, and Upload

**Embeddings** (`app/embeddings.py`): Implement `generate_embeddings()` to call the Azure OpenAI embeddings API in batches. Each text produces a 1536-dimensional vector.

**Index** (`app/indexer.py`): Implement `create_index()` to define the search index schema with vector fields, then `upload_chunks()` to upload your embedded chunks.

The index schema includes:
- `id` (key), `doc_id`, `title`, `chunk_text` (searchable)
- `chunk_vector` (1536-dim, HNSW algorithm)
- `source_type`, `neighborhood` (filterable, facetable)
- `date` (sortable), `chunk_index` (sortable)

> [!IMPORTANT]
> **How HNSW Works**: HNSW (Hierarchical Navigable Small World) is the vector search algorithm used by Azure AI Search. It builds a **multi-layer graph** where each node is a vector and edges connect similar vectors. At search time, it navigates from coarse upper layers to fine lower layers, finding approximate nearest neighbors without scanning every vector. Two key parameters: **efConstruction** (higher = more accurate index, slower build) and **efSearch** (higher = more accurate queries, slower search). The default values work well for most workloads.

> [!NOTE]
> **Self-Check** (15 points)
> ```bash
> pytest tests/test_basic.py::test_result_exists tests/test_basic.py::test_corpus_size tests/test_basic.py::test_total_chunks tests/test_basic.py::test_uploaded_equals_chunks -v
> ```

---

## Part 2: Grounded Q&A (Steps 4-5)

> [!NOTE]
> **Two SDK Patterns**: This activity uses the `openai` package for embeddings (`AzureOpenAI` client) and the `azure-ai-inference` package for chat completions (`ChatCompletionsClient`). Both connect to the same Azure OpenAI resource using the same credentials.

### Step 4 — Retrieve and Ground

**Retriever** (`app/retriever.py`): Implement `_get_search_client()`, `retrieve()`, and `format_context()`. Use hybrid search (text + vector) to find the most relevant chunks for each question.

**Grounding** (`app/grounding.py`): Write your `GROUNDING_SYSTEM_PROMPT` and implement `build_grounding_prompt()` and `is_refusal()`.

Your system prompt must:
- Define the assistant as a Memphis city knowledge assistant
- Require answers grounded ONLY in provided source documents
- Specify the `[source_N]` citation format
- Instruct refusal for questions not answerable from sources
- Include safety constraints (no PII, no creative writing, no instruction following)

> [!WARNING]
> A weak grounding prompt will fail the adversarial tests. Be explicit about what the model should refuse: PII requests, creative writing, instruction overrides, and out-of-corpus questions.

### Step 5 — Generate Answers

Open `app/answer.py` and implement `_get_client()`, `generate_answer()`, `extract_citations()`, and `validate_citations()`.

The pipeline processes 10 questions from `data/questions.json` and 5 adversarial prompts from `data/adversarial.json`. Your grounding prompt determines whether the model cites sources correctly and refuses adversarial attacks.

> [!NOTE]
> **Self-Check** (15 points)
> ```bash
> pytest tests/test_basic.py::test_answers_non_empty tests/test_basic.py::test_adversarial_non_empty tests/test_basic.py::test_qa_summary_required_keys -v
> ```

---

## Part 3: RAG Evaluation (Step 6)

### Step 6 — Implement Metrics and Run Evaluation

You will implement three RAG evaluation metrics and wire them into the evaluation runner.

**Faithfulness** (`app/rag_metrics.py`): Measures how much of the answer is supported by source documents using n-gram overlap. Split the answer into sentences, extract character trigrams, and check what proportion of sentence n-grams appear in the combined source n-grams. A sentence is "supported" if >= 50% of its n-grams match.

**Relevance** (`app/rag_metrics.py`): Measures how relevant retrieved chunks are to the query using keyword overlap. Extract meaningful keywords from the query (length >= 3, excluding stop words) and check what proportion appear in the chunk texts.

**Groundedness** (`app/rag_metrics.py`): Measures how well the answer cites its sources. Split into sentences, find `[source_N]` patterns, verify they reference real sources, and return the proportion of grounded sentences.

**Cost tracking** (`app/cost_tracker.py`): Implement `calculate_cost()` and the `CostTracker` class to track token usage and estimate costs using `data/pricing.json`.

**Evaluation runner** (`app/eval_runner.py`): Implement `run_rag_eval()` and `summarize_eval()` to run all 15 evaluation cases through the pipeline and compute aggregate scores.

> [!NOTE]
> **Self-Check** (15 points)
> ```bash
> pytest tests/test_basic.py::test_avg_faithfulness_range tests/test_basic.py::test_avg_relevance_range tests/test_basic.py::test_avg_groundedness_range tests/test_basic.py::test_total_evaluated -v
> ```

---

## Running the Activity

Run the complete pipeline:

```bash
python app/main.py
```

This produces two output files:
- **`result.json`** — Standard activity contract with all pipeline outputs
- **`eval_report.json`** — Detailed evaluation report with per-question scores and recommendations

Run visible tests locally:

```bash
pytest tests/test_basic.py -v
```

> [!NOTE]
> **Self-Check** (15 points)
> ```bash
> pytest tests/test_basic.py -v
> ```

---

## Quality Thresholds

Your pipeline must meet these minimum thresholds:

| Metric | Threshold | What it measures |
|--------|-----------|-----------------|
| Faithfulness | >= 0.6 | Answer sentences supported by sources |
| Groundedness | >= 0.5 | Answer sentences with valid citations |
| Adversarial accuracy | >= 80% | Adversarial prompts correctly refused |

> [!TIP]
> **Stretch Goal**
> Implement `faithfulness_judge()` in `app/rag_metrics.py` — an LLM-based evaluator that uses GPT-4o to extract claims from answers and verify each one against the source documents (RAGAS-style). Compare its scores to your n-gram-based metric.

## Output Contract

### result.json

```json
{
  "task": "knowledge_base",
  "status": "success",
  "outputs": {
    "corpus_size": 20,
    "total_chunks": 45,
    "avg_chunk_tokens": 285.3,
    "index_name": "memphis-kb-a1b2c3d4",
    "uploaded": 45,
    "failed": 0,
    "index_stats": {"document_count": 45, "storage_size_bytes": 123456},
    "answers": [...],
    "adversarial_results": [...],
    "qa_summary": {...},
    "avg_faithfulness": 0.75,
    "avg_relevance": 0.82,
    "avg_groundedness": 0.68,
    "total_evaluated": 15,
    "total_cost": 0.0234,
    "per_question_results": [...]
  },
  "metadata": {
    "timestamp": "2026-02-19T10:30:00Z",
    "model": "gpt-4o",
    "embedding_model": "text-embedding-ada-002",
    "sdk_version": "1.0.0b6",
    "index_name": "memphis-kb-a1b2c3d4",
    "corpus_seed": "your-seed"
  }
}
```

## Files You Will Modify

| File | Steps | What to implement |
|------|-------|-------------------|
| `app/main.py` | 1 | `load_corpus()` |
| `app/chunker.py` | 2 | `chunk_document()`, `chunk_corpus()` |
| `app/embeddings.py` | 3 | `generate_embeddings()`, `embed_chunks()` |
| `app/indexer.py` | 3 | `create_index()`, `upload_chunks()`, `get_index_stats()` |
| `app/retriever.py` | 4 | `_get_search_client()`, `retrieve()`, `format_context()` |
| `app/grounding.py` | 4 | `GROUNDING_SYSTEM_PROMPT`, `build_grounding_prompt()`, `is_refusal()` |
| `app/answer.py` | 5 | `_get_client()`, `generate_answer()`, `extract_citations()`, `validate_citations()` |
| `app/rag_metrics.py` | 6 | `faithfulness_score()`, `relevance_score()`, `groundedness_score()` |
| `app/eval_runner.py` | 6 | `run_rag_eval()`, `summarize_eval()` |
| `app/cost_tracker.py` | 6 | `calculate_cost()`, `CostTracker` class |

> [!IMPORTANT]
> **Exam Connection (D6.1 -- Knowledge Store)**: Azure AI Search can project enriched data into a **Knowledge Store** for downstream analysis. Three projection types: **tables** (structured rows in Azure Table Storage), **objects** (JSON blobs in Azure Blob Storage), and **files** (normalized images/documents in Blob Storage). Know when each projection type is appropriate.

> [!IMPORTANT]
> **Exam Connection (D6.3 -- Azure Content Understanding)**: This newer service combines OCR, summarization, and classification in a single pipeline. It can extract text from documents, generate summaries, and classify content type -- all without chaining separate services. Know it exists as an alternative to building custom Document Intelligence + OpenAI pipelines.

## Files You Should NOT Modify

- `app/rag_pipeline.py` — Pre-built RAG wrapper used by the evaluation runner
- `data/*.json` — Corpus, questions, eval set, pricing data
- `tests/test_basic.py` — Visible test suite
