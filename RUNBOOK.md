# Runbook — RAG System (v2, ObliQA)

How to set up, rebuild, evaluate and troubleshoot the pipeline. All commands run from the **repo root**.

---

## 1. Quick reference

| Task | Command |
|---|---|
| Clean + add titles to new rulebooks | `python -m src.data_adapter` |
| Rebuild passage index | `python -m src.data_indexing` |
| Rebuild embeddings | `python -m src.generator` |
| Run retrieval evaluation | `python -m test_cases.retrieval_evaluation` |
| Write the baseline manifest | `python scripts/write_manifest.py --tag v2.0-baseline` |

---

## 2. First-time setup

1. Create a virtual environment (Python 3.11+) and run `pip install -r requirements.txt`.
2. `cp .env.example .env`, then fill in the values.
3. Check `.env` is ignored by git: `git check-ignore .env` should print `.env`.
4. Put the ObliQA rulebooks in `original_datasets/` and the test file at `test_cases/ObliQA_test.json`.
5. Run the four pipeline steps in order (see section 3).

The embedding and reranker models download on first use (about 100 MB each).

---

## 3. Rebuilding the index

```mermaid
flowchart LR
    A[original_datasets/] --> B[src.data_adapter]
    B --> C[src.data_indexing]
    C --> D[src.generator]
    D --> E[Sanity check]
    E --> F[retrieval_evaluation]
```

**Rebuild rules**

| You changed | Re-run from |
|---|---|
| Rulebook files, or cleaning / title logic | `src.data_adapter`. It skips files already in `updated_datasets/`, so delete the ones to redo. |
| Heading rule, ChunkID format, `Embed_text` format | `src.data_indexing` |
| `EMBEDDING_MODEL` | `src.generator`. Vectors from different models are not comparable, and the retriever refuses to load a mismatched index. |
| Retriever settings (k, tokenizer, RRF) | Only the evaluation. Delete `evaluation_scores.jsonl` first. |

**Checks after rebuilding**

- `file_logger.txt` has no new `[ERROR]` lines, and `updated_datasets/` has the same number of files as `original_datasets/`.
- `ChunkID`s in `index_records.jsonl` are unique.
- The number of rows in `embeddings.npz` equals the number of lines in `index_records.jsonl`.
- Sanity question: `"In what language must returns be presented?"` returns `2:2.3.9.(2)`.

---

## 4. Running the evaluation

```bash
python -m test_cases.retrieval_evaluation
```

- **Coverage check first:** the script checks that every correct passage in the test set exists in the index, and stops if more than 5% are missing. That almost always means an ID format mismatch.
- **Resumable:** results are appended one question at a time, and finished questions are skipped on the next run.
- **Start fresh** (after any retriever change): delete `evaluation_scores.jsonl`.
- **Runtime:** roughly 5–15 minutes on a laptop CPU for 2,786 questions. To reduce heat, set `torch.set_num_threads(4)` in `src/retrieval.py`.
- **Averages** go to a separate summary file, never into `evaluation_scores.jsonl`, because the resume logic expects every line there to be a question.

---

## 5. Freezing a baseline

1. Rebuild and evaluate from a clean state (see sections 3–4).
2. `python scripts/write_manifest.py --tag v2.0-baseline` writes `results/v2.0-baseline/manifest.json` (settings, file fingerprints, record counts, metrics).
3. Copy `evaluation_scores.jsonl` and the summary into `results/v2.0-baseline/`.
4. Commit, merge to `main` through a pull request, then tag it: `git tag v2.0-baseline` and `git push origin v2.0-baseline`.
5. **Never overwrite frozen numbers.** If a bug changes them, fix it and freeze `v2.1-baseline`, with a note explaining the fix.

---

## 6. Making a change safely

1. Branch from `main`: `git switch -c experiments/<name>`.
2. Change **one thing** (k, model, tokenizer, heading rule, reranker).
3. Rebuild only from the step that change affects (section 3 table).
4. Delete `evaluation_scores.jsonl`, run the evaluation, and compare with `results/v2.0-baseline/`.
5. Record the change and its effect in the README.

---

## 7. Troubleshooting

### Find the failing stage first

```mermaid
flowchart TD
    A[Question scored as a miss] --> B{Correct ChunkID<br/>in the index?}
    B -- No --> C[Index issue:<br/>heading rule dropped it,<br/>or an ID format mismatch]
    B -- Yes --> D{In RRF top 5?}
    D -- No --> E[First-stage miss:<br/>BM25 + embeddings]
    D -- Yes --> F{In final top 3?}
    F -- No --> G[Reranker dropped it]
    F -- Yes --> H[Hit]
```

### Known issues

| Symptom | Likely cause | Fix |
|---|---|---|
| Coverage far below 100% | Index IDs and test IDs formatted differently (trailing `.`, spaces) | Build IDs with the same helper in `data_indexing` and `retrieval_evaluation` |
| A correct passage looks retrieved but scores 0 | Same as above | Compare the raw strings with `repr()` |
| `KeyError: 'QuestionID'` on resume | A summary line was appended to `evaluation_scores.jsonl` | Write summaries to a separate file and remove the stray line |
| `AssertionError: index built with …` | `EMBEDDING_MODEL` changed since the index was built | Re-run `src.generator` |
| `[ERROR] … Expecting value: line 1 column 1` in `file_logger.txt` | Empty or corrupt rulebook file | Re-download that file into `original_datasets/` |
| `FileNotFoundError` for `test_cases\ObliQA_test.json` on Mac/Linux | Windows-style path in the script | Use `Path("test_cases") / "ObliQA_test.json"` |
| `ModuleNotFoundError: src` | Running a file directly | Use `python -m src.<module>` from the repo root |
| Laptop very hot during evaluation | PyTorch using every CPU core | `torch.set_num_threads(4)`, or run on Colab |
