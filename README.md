# RAG System — Hybrid Retrieval over Financial Regulations

A Retrieval-Augmented Generation (RAG) pipeline built from first principles, with no vector database and no framework. Every stage (ingestion, indexing, lexical search, dense search, rank fusion, reranking) is plain Python, so every number can be inspected.

**v2** moves the system from a single hand-written document to a public benchmark: the **ObliQA** dataset, a collection of financial-regulation rulebooks from Abu Dhabi Global Market (ADGM), with 2,786 test questions whose correct passages are labeled. That makes the retrieval results measurable and comparable.

> **Status:** v2 freezes the **retrieval** baseline. Answer generation (`src/model.py`) has not yet been ported to the ObliQA corpus. See [Roadmap](#roadmap).

---

## Results — baseline v2 (retrieval)

Evaluated on all **2,786** ObliQA test questions. Each metric is computed per question and averaged.

| Stage | Hit | Recall | MRR |
|---|---|---|---|
| RRF top 5 (BM25 + embeddings) | **0.775** | **0.694** | **0.637** |
| Reranker top 3 (cross-encoder) | 0.730 | 0.652 | 0.645 |

- **Hit@k:** at least one correct passage in the top k.
- **Recall@k:** fraction of a question's correct passages found in the top k.
- **MRR:** mean of 1 / rank of the first correct passage (0 if none in the top k).

### What the numbers show

1. **The first correct passage is usually at rank 1.** 55% of questions (1,521) have a correct passage at rank 1. 22.5% (628) have none in the top 5.
2. **The reranker barely helps.** It improves MRR by +0.008, but 124 questions that were hits in the RRF top 5 become misses after it cuts to 3. The model (`ms-marco-MiniLM`) was trained on web search queries, not regulatory text.
3. **Multi-passage questions are much harder.**

   | Correct passages per question | Questions | Recall@5 |
   |---|---|---|
   | 1 | 2,126 | 0.779 |
   | 2 | 506 | 0.460 |
   | 3 | 105 | 0.305 |
   | 4+ | 49 | 0.217 |

   Five results leave too little room when 3–4 passages are needed.
4. **Most misses are near misses.** In 440 of the 628 misses, the retriever returned passages from the *right rulebook* but the wrong rule: neighbouring rules and near-duplicates (e.g. the same premium formula stated for Captive Insurers and for Captive Cells).

### Comparison with published results

The ObliQA paper ([RIRAG, Gokhan et al.](https://arxiv.org/abs/2409.05677)) reports **Recall@10 / MAP@10** on the same test set: BM25 76.1 / 62.4, and the best retriever reported (BGE-EN-ICL, 5-shot) 79.3 / 64.4.

These figures are not yet directly comparable to the table above, which uses k = 5 and k = 3. A run at k = 10 is next on the roadmap. The paper does not specify its MAP@10 implementation, so any comparison will be approximate.

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingest ["Ingestion (offline)"]
        O[(original_datasets/*.json<br/>ObliQA rulebooks)] --> A[src.data_adapter<br/>clean text · attach ancestor titles]
        A --> U[(updated_datasets/*.json)]
        U --> I[src.data_indexing<br/>drop heading-only passages<br/>build ChunkID + Embed_text]
        I --> R[(index_records.jsonl)]
        R --> G[src.generator<br/>embed Embed_text]
        G --> N[(embeddings.npz<br/>vectors · ids · model name)]
    end

    subgraph Query ["Query time — src.retrieval.Retrieve"]
        Q[Question] --> B[BM25<br/>over Embed_text]
        Q --> V[Embedding<br/>dot product]
        R --> B
        N --> V
        B --> F[Reciprocal Rank Fusion<br/>k = 60]
        V --> F
        F --> T5[Top 5]
        T5 --> X[Cross-encoder reranker]
        X --> T3[Top 3 → labeled context blocks]
    end
```

### Passage records

Each indexed passage is one rule from a rulebook:

```json
{
  "ChunkID": "2:2.3.9.(2)",
  "DocumentID": "2",
  "PassageID": "2.3.9.(2)",
  "Titles": ["GENERAL PRUDENTIAL RULES",
             "Prudential Requirements – reporting obligations",
             "General provisions relating to the completion of forms"],
  "Text": "Returns must be presented in English.",
  "Embed_text": "GENERAL PRUDENTIAL RULES > Prudential Requirements – reporting obligations > General provisions relating to the completion of forms\n\nReturns must be presented in English."
}
```

- **`ChunkID` = `DocumentID:PassageID`.** PassageIDs repeat across rulebooks (`1.1` exists in most of them), so the document prefix keeps IDs unique and lets evaluation match ObliQA's labels exactly.
- **`Embed_text`** puts the passage's heading path in front of its text. A rule like "Returns must be presented in English." is unretrievable on its own. The headings supply *which* returns and *which* rulebook. BM25, the embedding model and the reranker all score `Embed_text`.
- **`Text`** is what the LLM sees and what gets cited.

---

## Design decisions

| Decision | Why |
|---|---|
| **One passage = one chunk, no re-chunking** | ObliQA passages are already single rules, numbered by the regulator. Re-chunking would blur those boundaries and break the one-to-one match with the benchmark's labels. |
| **Heading path as a contextual header** | Short rules lack their subject. The IDs encode the hierarchy (`2.3.9.(2)` → `2.3.9` → `2.3` → `2`), so each passage gets its headings at no extra cost. |
| **Heading-only passages are not indexed** | Lines like `Minimum capital` carry no content and would match many queries. A passage is heading-only if it is one line, does not end in `.` `:` `;`, and has at most 15 words. Passages that are a heading *and* a rule (e.g. `8.1`) are kept. |
| **Text cleaning** | Removes invisible left-to-right marks (U+200E) inside rule references, which otherwise break BM25 matching of "Rule 2.2.2". Collapses tabs and spaces, and keeps line breaks, which separate `(a)`, `(b)` items. |
| **Dotted rule numbers are single BM25 tokens** | `2.3.9` stays one token instead of `2`, `3`, `9`, which would match nearly every passage. |
| **Vectors + IDs in one `.npz`, with the model name** | Row *i* belongs to `ids[i]`, and both are written together so they cannot drift apart. The retriever refuses to load an index built with a different embedding model. |
| **No vector database** | About 10k passages fit in memory, and a matrix multiply scores all of them in milliseconds. |

---

## Setup

**Requirements:** Python 3.11+

```bash
git clone https://github.com/sreekar-meruva/RAG-System.git
cd RAG-System
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                 # then fill in values
```

The embedding and reranker models run locally on CPU and download on first use (about 100 MB each).

### Data

ObliQA is published by RegNLP under the Apache-2.0 license: [github.com/RegNLP/ObliQADataset](https://github.com/RegNLP/ObliQADataset).

- Rulebooks (one JSON file per document) → `original_datasets/`
- Test questions → `test_cases/ObliQA_test.json`

---

## Usage

All commands run from the **repo root**.

```bash
python -m src.data_adapter                 # 1. clean + attach titles → updated_datasets/
python -m src.data_indexing                # 2. build index_records.jsonl
python -m src.generator                    # 3. embed → embeddings.npz
python -m test_cases.retrieval_evaluation  # 4. evaluate → evaluation_scores.jsonl
```

Step 4 writes one line per question and skips questions already in `evaluation_scores.jsonl`, so an interrupted run resumes where it stopped. Delete the file to start fresh after changing the retriever.

Retrieve for a single question:

```python
from src.retrieval import Retrieve
r = Retrieve()
out = r.get_relevant_context("In what language must returns be presented?")
print(out["final@k"])
print(out["context"])
```

---

## Limitations

- **Embedding model length:** `all-MiniLM-L6-v2` reads at most 256 tokens. Longer `Embed_text`s are truncated from the end, so the last items of long rules are not embedded. <!-- TODO: add the count of affected passages -->
- **Synthetic questions:** ObliQA questions were generated by an LLM and filtered automatically. Some are awkward or easier than real user questions.
- **Jurisdiction:** the corpus is ADGM (Abu Dhabi) regulation, not US banking law. The methods carry over; the specific rules don't.
- **Duplicate PassageIDs in the source data:** a few rulebooks reuse the same PassageID for different list items (e.g. `11:1.` appears three times). These collapse to one `ChunkID` in the index.
- **No answer-level evaluation yet** on the ObliQA corpus.

---

## Project history

| Version | Corpus | Evaluation | Result |
|---|---|---|---|
| v1 | One document (an article on RAG), semantic chunking | 20 hand-written questions in 5 categories | 18 pass, 2 partial, 0 hallucinated facts, 0 failed refusals |
| **v2** | ObliQA: ADGM financial-regulation rulebooks, passage-level index | 2,786 benchmark questions with labeled passages | RRF@5 MRR 0.637 · Recall 0.694 |

v1 is preserved at tag `v1.0-baseline`, including its prompt iterations and retry experiments.

**Why the corpus changed:** v1's hand-written test set could not show whether retrieval improvements were real. A labeled public benchmark gives thousands of questions that can't have been tuned to the system, plus published results to compare against. Earlier work on raw US regulation XML (eCFR Title 12) was set aside in favour of this labeled benchmark.

---

## Roadmap

**Evaluation**
- [ ] Run at k = 10 and report Recall@10 / MAP@10 next to the published results
- [ ] Ablation: BM25 only vs embeddings only vs hybrid
- [ ] Failure analysis: categorize a sample of the "right rulebook, wrong rule" misses

**Retrieval**
- [ ] Reranker: test a stronger or domain-suited cross-encoder, or feed reranker ranks into RRF so it cannot single-handedly drop a hit
- [ ] Embedding model comparison: `BAAI/bge-small-en-v1.5`, `intfloat/e5-base-v2` (with their query/passage prefixes)
- [ ] Split passages longer than the embedding limit on their `(a)`, `(b)` items, keeping one PassageID
- [ ] Small-to-big context: send sibling rules to the LLM alongside each retrieved passage

**Generation**
- [ ] Port `src/model.py` to the `Retrieve` class and the labeled context blocks
- [ ] Answer correctness, refusal accuracy and citation correctness on a hand-checked subset

**Serving**
- [ ] FastAPI `POST /ask` endpoint returning the answer with cited passage IDs
- [ ] Optional cloud storage for processed data, deployed API

---

## Tech stack

Python · sentence-transformers · rank-bm25 · NumPy · OpenAI SDK (OpenAI-compatible endpoint) · Groq · python-dotenv

## Acknowledgements

ObliQA dataset: Gokhan et al., *RIRAG: Regulatory Information Retrieval and Answer Generation* (2024), released by [RegNLP](https://github.com/RegNLP/ObliQADataset) under Apache-2.0.
