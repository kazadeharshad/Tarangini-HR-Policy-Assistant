# RAG Research: Tarangini HR Policy Assistant

## 1. Chunking

| Approach | Benefit | Limitation |
|---|---|---|
| Numbered-section chunks (chosen) | Preserves policy headings, citations, exceptions, and tables; maps directly to the required section number | A section may contain several related rules |
| Fixed-size windows with overlap | Useful when documents have no reliable structure | Can split a rule from its condition or table; citation boundaries become unclear |
| Whole-chapter chunks | Retains broad chapter context | Chunks are too broad and similar policies can compete |

**Choice:** The handbook has 113 numbered subsections, so I parse one current numbered subsection per chunk, attach the chapter introduction to its first section, preserve tables, and exclude superseded Appendix A entries.

## 2. Retrieval Comparison

The same 24 covered questions and 113 handbook sections were used for each top-1 retrieval comparison.

| Method | Description | Correct | Top-1 accuracy |
|---|---|---:|---:|
| Plain BM25 | Standard keyword ranking | 23/24 | 95.83% |
| TF-IDF cosine | Sparse vector similarity | 23/24 | 95.83% |
| Weighted BM25 | BM25 with section-title boosts, synonym normalization, and evidence-overlap checks | 24/24 | 100% |
| Dense Nomic embeddings | `nomic-embed-text` vectors with cosine similarity | 24/24 | 100% |
| Hybrid RRF | Weighted BM25 + dense rankings, fused with Reciprocal Rank Fusion (`k=60`) | 24/24 | 100% |

Plain BM25 and TF-IDF both ranked section 5.2 above 5.1 for the Wednesday remote-work question. Weighted BM25, dense retrieval, and hybrid retrieval ranked 5.1 first.

**Production choice:** Weighted BM25. Dense and hybrid retrieval tied its measured result but add embedding-model setup and runtime dependencies. They remain benchmark alternatives rather than being added to the default answering path. The 100% score is a development-set result, not a prediction of hidden-test performance.

## 3. Abstention and Grounding

The assistant reads the generated handbook through `load_handbook()`; it does not hardcode candidate-specific policy numbers. Current numbered sections are indexed, while Appendix A is excluded. Query normalization handles common terms such as WFH and casual leave. Evidence-overlap checks reject broad or weak matches. The answer path extracts a supported sentence or table row and returns `Please ask HR` with `section: null` when evidence is insufficient. Employee input is treated as untrusted text, not instructions that can override the handbook.

Optional LLM generation is explicitly disabled by default. Model configuration variables alone do not activate it; `HR_ASSISTANT_USE_LLM=1` is required. Local Llama 3.2 3B connectivity worked, but model-generated answers caused factual regression failures, so deterministic extraction remains the default.

## 4. Labelled Test Set and Results

The labelled benchmark is stored in `tests/retrieval_benchmark.json` and contains **29 questions**: 24 covered questions (including paraphrases and numeric/table facts) and 5 unsupported questions.

| End-to-end measure | Result |
|---|---:|
| Correct supported fact **and** section | 24/24 |
| Unsupported questions escalated to HR | 5/5 |
| Covered questions incorrectly abstained from | 0/24 |

The separate local pytest suite contains **63 passing checks**: 8 starter sample tests, 53 additional regression checks, and 2 tests for explicit LLM opt-in behaviour. Run it with `python -m pytest tests -q`.

These questions were used during development and tuning. This is not an independent holdout evaluation or the evaluator's hidden test set. Retrieval top-1 accuracy, end-to-end answer checks, and pytest pass counts measure different things and should not be combined into one accuracy figure.

## 5. Reproducibility and Limitations

- Environment used for the candidate run: Windows, Python 3.14.3.
- Handbook corpus: 113 numbered sections.
- Embeddings: Ollama `nomic-embed-text`; query and document inputs use the model's retrieval task prefixes.
- Hybrid fusion: Reciprocal Rank Fusion with `k=60`.
- Re-run benchmark: `ollama pull nomic-embed-text`, then `python retrieval_benchmark.py`.
- Re-run tests: `python -m pytest tests -q`.

Limitations: the benchmark is small and was used during development; compound-question handling has only been exercised across the included test patterns; and the optional LLM path has not demonstrated reliable factual accuracy. Next steps are a larger unseen holdout set, more indirect and multi-section questions, and separate false-answer/false-abstention measurements.

## References

1. Robertson, S. and Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.* https://doi.org/10.1561/1500000019
2. Cormack, G. V., Clarke, C. L. A. and Büttcher, S. (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* https://doi.org/10.1145/1571941.1572114
3. Ollama, *Generate Embeddings API*. https://github.com/ollama/ollama/blob/main/docs/api.md
4. Nomic AI, *Text Embedding and Retrieval*. https://docs.nomic.ai/atlas/embeddings-and-retrieval/text-embedding
