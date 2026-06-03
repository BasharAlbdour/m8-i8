# Module 8 Integration — Retrieval-Augmented Service

Build a complete retrieval-augmented mini-service: retrieve top-k context from
Weaviate, construct a context-injected prompt, call `flan-t5-base`, return the
answer with the retrieved context, and evaluate end-to-end on a 30-question set.

Full assignment instructions are on the **Integration Task page** in
TalentLMS → Module 8 → Integration Task.

# Module 8 Integration — Retrieval-Augmented Service

## Overview

This service implements a complete Retrieval-Augmented Generation (RAG) pipeline. Given a user query, it retrieves the top-5 most relevant posts from a Stack Exchange corpus stored in Weaviate using hybrid search (BM25 + dense vectors), builds a context-injected prompt, and generates an answer using `flan-t5-base` with greedy decoding. The pipeline is evaluated end-to-end on a 30-question set using two metric paradigms: answer keyword recall on answerable questions and abstention rate on borderline ones. Groundedness is measured as content-word overlap between the generated answer and the retrieved context.

## Setup

1. Bring up Weaviate locally:
```bash
   docker run -d --name weaviate-int \
     -p 8080:8080 \
     -e DEFAULT_VECTORIZER_MODULE=none \
     -e ENABLE_MODULES= \
     -e PERSISTENCE_DATA_PATH=/var/lib/weaviate \
     semitechnologies/weaviate:1.24.10
```

2. Install dependencies (cached from the lab — should be fast):
```bash
   pip install -r requirements.txt
```

3. Ingest the corpus once (idempotent — safe to re-run):
```bash
   python ingest.py
```

## How to Run

```python
from rag_service import rag_pipeline

result = rag_pipeline("What is the fastboot command parameter used for when unlocking an HTC bootloader?")
print(result["answer"])
```

Response shape:
```python
{
    "query": str,      # original question
    "answer": str,     # generated answer from flan-t5-base
    "contexts": list,  # list of up to 5 dicts with doc_id, title, answer_text
    "prompt": str,     # full prompt sent to the generator
}
```

To run the full evaluation:
```python
from rag_service import evaluate_rag
out = evaluate_rag("data/rag_eval.jsonl")
```

## Eval Output

Results under the canonical methodology (flan-t5-base, greedy decoding, alpha=0.5, k=5):

- `answer_keyword_recall_main`: 0.0
- `borderline_abstain_rate`: 0.6
- `mean_groundedness_main`: 0.5666666666666665
- `mean_groundedness_borderline`: 0.8666666666666666

**Example — low groundedness (answerable row):**
- Question: "What is the fastboot command parameter '-i 0x0fce' used for when unlocking an HTC bootloader?"
- Answer: "I don't know."
- Groundedness: 0.0

**Example — high groundedness (answerable row):**
- Question: "Which Mach exception name on iOS signals a memory access violation often surfaced during PhoneGap testing?"
- Answer: "I don't know."
- Groundedness: 0.8

**Interpretation:** `answer_keyword_recall_main` of 0.0 confirms the known structural over-abstention of `flan-t5-base` under the canonical abstention prompt — the model refuses to answer even when retrieved context contains the answer. `borderline_abstain_rate` of 0.6 shows the model correctly abstained on 3 of 5 borderline rows. `mean_groundedness_main` of 0.567 indicates that when the model does generate text, it draws reasonably from the context. `mean_groundedness_borderline` of 0.867 is high, meaning the model sometimes generates context-like text on borderline rows instead of abstaining, which explains why abstain rate is 0.6 rather than 1.0.

## Known Limitations

1. **Over-abstention**: `flan-t5-base` abstains on the majority of answerable rows under the canonical abstention prompt, making `answer_keyword_recall_main` land near 0.0. This is a structural property of this model family under this prompt — not a pipeline bug.
2. **512-token input ceiling**: `flan-t5-base`'s tokenizer truncates prompts at 512 tokens, so longer retrieved contexts may be cut off before the generator sees all content.
3. **Groundedness is paraphrase-blind**: `groundedness_score` measures exact content-word overlap after stopword removal. A correct answer that paraphrases the context using synonyms will score low even if semantically grounded.
4. **English-only STOPWORDS**: The stopword list covers only English, so non-English tokens are never filtered, which can distort groundedness scores on mixed-language content.

## What to Expect from the Canonical Baseline

See the guide's framing block for the expected ranges of the four headline metrics under the canonical methodology. The low `answer_keyword_recall_main` is **expected** and is a measured property of the generator under the abstention prompt — not a bug in your pipeline.

## Files

- `rag_service.py` — implementation (6 functions; `STOPWORDS` and `ABSTAIN_PHRASES` constants are pre-populated).
- `index_helpers.py` — provided helpers: `index_corpus_if_needed`, `bm25_search`, `dense_search`, `hybrid_search`.
- `ingest.py` — runnable ingestion driver.
- `data/corpus.jsonl` — technical Q&A corpus (~1,200 posts).
- `data/rag_eval.jsonl` — 30-row eval set (`single_fact` / `single_doc_synthesis` / `borderline` mix).
- `tests/test_rag.py` — 3 learner-written tests.
- `tests/test_autograder.py` — 11 autograder tests.
- `LICENSE` + `ATTRIBUTION.md` — corpus license (CC BY-SA) and attribution.

## Resubmissions

Accepted through Saturday of the assignment week.

## License

This repository is provided for educational use only. See [LICENSE](LICENSE) for terms. Corpus content is governed separately by the CC BY-SA notices in [ATTRIBUTION.md](ATTRIBUTION.md) and `data/LICENSE`.