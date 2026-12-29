# Research note: Tarangini HR Policy Assistant

## 1. Chunking: how I split the handbook

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| By section heading (chosen) | Splits on each current numbered subsection (`X.Y`), attaches each chapter intro to its first subsection, keeps Markdown tables intact, and excludes Appendix A (`A.*`) | Preserving policy headings, citations, exceptions, and tables; mapping directly to the required section number | A single subsection can contain several related rules |
| Fixed size (N words) with overlap | Cuts text into overlapping word windows regardless of headings | Documents without reliable heading structure | Can split a rule from its condition or break a table; citation boundaries become unclear |
| Whole-chapter chunks | Keeps an entire chapter in one chunk | Retaining broad chapter context | Chunks are too broad, causing similar policies within a chapter to compete |

**I chose:** Numbered-section chunking (113 current subsections, qualitative comparison based on handbook structure) **because:** every answer must cite a numbered section, and keeping each subsection and its tables together preserves policy rules and exceptions without cross-section leakage.

## 2. Retrieval: how I find the right section

Evaluated on the same 24 covered questions across all 113 handbook sections (top-1 section accuracy):

| Option | How it works | Good for | Problem I found | Correct | Top-1 accuracy |
| --- | --- | --- | --- | ---: | ---: |
| Keyword (Plain BM25) | Standard term-frequency / inverse-document-frequency ranking | Exact policy terms, numbers, and acronyms | Ranked section 5.2 above 5.1 on the Wednesday remote-work question | 23/24 | 95.83% |
| TF-IDF cosine | Sparse bag-of-words vectors ranked with cosine similarity | Simple lexical baseline with low setup cost | Same miss as plain BM25 (5.2 above 5.1 on Wednesday remote work) | 23/24 | 95.83% |
| Keyword (Weighted BM25) | BM25 (`k1=1.5`, `b=0.75`) with synonym normalization plus section-title, policy-concept, weekday, and structural boosts (paired with post-retrieval evidence-overlap checks) | Exact policy terms, tables, and section names with zero external runtime dependencies | Boosts and synonym rules require tuning against handbook phrasing | 24/24 | 100% |
| Vector search (embeddings) | Ollama `nomic-embed-text` dense vectors with retrieval task prefixes and cosine similarity | Paraphrases and indirect wording | Tied weighted BM25 on the dev set while adding Ollama/model setup and latency | 24/24 | 100% |
| Hybrid (RRF) | Fuses weighted BM25 and dense rankings with Reciprocal Rank Fusion (`k=60`) | Combining exact keyword precision with semantic recall | Tied weighted BM25 on the dev set while keeping the embedding-model dependency | 24/24 | 100% |

**I chose:** Weighted BM25 **because:** dense and hybrid retrieval tied its 24/24 top-1 score on this development set while adding external model setup and runtime dependencies. The 24/24 score is a development-set measurement, not a prediction of hidden-test accuracy.

## 3. Stopping made-up answers

- **Deciding when to say `"Please ask HR"`:** `_retrieve()` loads the handbook at runtime via `load_handbook()` (never hardcoded policy values) and enforces a minimum BM25 score (`>= 1.15`), a non-generic term-coverage threshold (`>= 0.35`), and required-concept checks for absent perks (such as gym, pet, dental, bus/shuttle, parking, and lunch). Weak or broad matches return `"The handbook does not cover this. Please ask HR."` with `section: None`.
- **Avoiding old (superseded) policies:** Appendix A (`A.*`) entries are excluded during indexing, and historical work-from-home questions are routed to current section `5.1` instead of quoting superseded rules.
- **Handling questions that try to trick it:** Employee input is filtered against common prompt-injection patterns before retrieval so embedded instructions cannot override handbook facts. Answers are extracted deterministically from retrieved sentences or table rows.
- **Optional LLM safety:** LLM generation is disabled by default; `LLM_BASE_URL`, `LLM_MODEL`, and `LLM_API_KEY` alone do not activate it—`HR_ASSISTANT_USE_LLM` must be explicitly set to `1`, `true`, `yes`, or `on`. When enabled, `_ask_model()` restricts citations to retrieved sections and rejects responses containing numbers absent from retrieved excerpts. Local Llama 3.2 3B connectivity worked, but generated answers showed factual regressions during testing, so deterministic extraction remains the default.

## 4. My test set and my accuracy

My retrieval benchmark test set is in `tests/retrieval_benchmark.json` (**29 questions**: 24 covered questions including paraphrases and numeric/table facts, plus 5 unsupported questions). A separate pytest suite (`python -m pytest tests -q`) runs **63 passing checks**: 8 starter sample tests, 53 regression checks in `tests/test_own.py` (including compound/two-part patterns, exceptions, superseded policies, and prompt injection), and 2 LLM opt-in tests in `tests/test_llm_mode.py`.

| Measure | Result |
| --- | --- |
| Questions in my test set | 29 (24 covered, 5 unsupported) |
| Right fact | 24 / 24 |
| Right section | 24 / 24 |
| Not covered: said "ask HR" | 5 / 5 |
| Covered, but said "ask HR" by mistake | 0 / 24 |

These questions were used during development and tuning; this is not an independent holdout set or the evaluator's hidden test set.

**The questions it gets wrong, and why:** The final deterministic pipeline scores 24/24 supported and 5/5 unsupported on the 29-question development set (0 current misses). During development, Plain BM25 and TF-IDF both ranked section `5.2` above `5.1` for the Wednesday remote-work question due to generic remote-work keyword overlap, and local Llama 3.2 3B generation introduced factual inconsistencies during regression testing.

**What I would try next:** Build a larger unseen holdout set with more indirect paraphrases and questions spanning three or more sections; measure false-answer and false-abstention rates separately on unseen handbook seeds; reduce layout-specific boosts; and re-evaluate dense/hybrid retrieval and LLM generation only if they beat weighted BM25 without factual regressions.

## Reproducibility & References

- **Environment:** Windows, Python 3.14.3; default answering path uses only the Python standard library (`requirements.txt` lists `pytest`).
- **Re-run benchmark:** `ollama pull nomic-embed-text`, then `python retrieval_benchmark.py`.
- **Re-run tests:** `python -m pytest tests -q`.

1. Robertson, S. and Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.* https://doi.org/10.1561/1500000019
2. Cormack, G. V., Clarke, C. L. A. and Büttcher, S. (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* https://doi.org/10.1145/1571941.1572114
3. Ollama, *Generate Embeddings API*. https://github.com/ollama/ollama/blob/main/docs/api.md
4. Nomic AI, *Text Embedding and Retrieval*. https://docs.nomic.ai/atlas/embeddings-and-retrieval/text-embedding