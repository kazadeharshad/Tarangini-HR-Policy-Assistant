# Tarangini HR Policy Assistant

**Repository:** [github.com/kazadeharshad/Tarangini-HR-Policy-Assistant](https://github.com/kazadeharshad/Tarangini-HR-Policy-Assistant)

A handbook-grounded HR Policy Assistant for Tarangini Softworks. It retrieves relevant policy sections, returns concise answers with section references, and abstains with **"Please ask HR"** when the handbook does not support an answer.

## Problem

Tarangini Softworks is a fictional company with 1,200 employees and a 25-chapter employee handbook containing over 100 numbered sections, tables, and appendices. HR receives repetitive questions about leave, work-from-home rules, travel limits, equipment, benefits, and employment policies.

The assistant must:

1. Answer **only from the generated handbook**, not general knowledge.
2. Return the section supporting the answer (for example, `4.2 Earned leave`).
3. Say **"Please ask HR"** when the handbook does not cover the question.
4. Use current policies and avoid superseded policies in Appendix A.

A wrong policy answer is worse than no answer.

## Features

- Section-based handbook parsing that preserves headings, context, and Markdown tables.
- Custom weighted BM25 retrieval with section-title boosts and query normalization.
- Evidence-overlap checks before answering.
- Extractive answers grounded in retrieved sentences or table rows.
- Section citations and conservative abstention.
- Exclusion of superseded Appendix A policies.
- Input handling for instruction-like text in employee questions.
- Optional OpenAI-compatible LLM generation, disabled by default.

## Technology

| Area | Technology |
| --- | --- |
| Production retrieval | Custom weighted BM25 |
| Production answer path | Python evidence extraction and validation |
| Retrieval experiments | Plain BM25, TF-IDF cosine, Nomic dense embeddings, hybrid RRF |
| Optional LLM integration | Ollama / Llama 3.2 3B |
| Tests | Pytest |

The TF-IDF, dense-embedding, and hybrid implementations are used for the separate research benchmark. They are not required for the default answering path.

## Project Structure

```text
Tarangini-HR-Policy-Assistant/
├── assistant/
│   ├── __init__.py
│   ├── qa.py
│   └── llm.py
├── data/
│   └── generate.py
├── tests/
│   ├── test_sample.py
│   ├── test_own.py
│   ├── test_llm_mode.py
│   └── retrieval_benchmark.json
├── conftest.py
├── llm_smokecheck.py
├── retrieval_benchmark.py
├── retrieval_benchmark_results.json
├── requirements.txt
├── RESEARCH.md
├── README.md
└── .gitignore
```

`data/handbook.md` and `data/sample_qa.json` are generated for each candidate and are intentionally not included in this repository. Generate them locally before running the tests.

## Getting Started

### Prerequisites

- Python 3.10 or newer
- Git and pip
- Ollama only if you want to rerun the dense/hybrid retrieval benchmark or the optional LLM smoke test

### 1. Clone the repository

```bash
git clone [https://github.com/kazadeharshad/Tarangini-HR-Policy-Assistant.git](https://github.com/kazadeharshad/Tarangini-HR-Policy-Assistant.git)
cd Tarangini-HR-Policy-Assistant
```

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Generate your handbook data

Use the email address associated with your assignment invitation:

```bash
python data/generate.py --me your.email@example.com
```

This creates:

- `data/handbook.md`
- `data/sample_qa.json`

Each candidate's handbook is generated from their invitation email. Do not edit these generated files or commit them to Git.

## Running the Assistant

The required entry point remains `answer(question)` in the original `assistant` package:

```python
from assistant import answer

result = answer("How many casual leaves do I get in a year?")
print(result)
```

The result always has exactly two keys:

```python
{
    "answer": "A concise answer supported by the generated handbook.",
    "section": "4.1 Casual leave"
}
```

For an unsupported question, the response contains `Please ask HR` and `section` is `None`:

```python
{
    "answer": "The handbook does not cover this. Please ask HR.",
    "section": None
}
```

The example section and facts depend on the handbook generated for the candidate. Policy values are read at runtime; they are not hardcoded into the answer function.

## How It Works

1. **Load:** `load_handbook()` reads the candidate-generated Markdown handbook (or the path supplied through `HANDBOOK_PATH`).
2. **Parse:** The parser extracts current numbered subsections and attaches chapter introductions to the first subsection.
3. **Chunk:** Each numbered subsection becomes a chunk; its heading and body, including tables, remain together. Appendix A entries are not indexed.
4. **Normalize:** Query terms are tokenized and common policy terms are expanded (for example, WFH and work from home).
5. **Retrieve:** Weighted BM25 ranks sections using term relevance, heading boosts, and policy-specific signals.
6. **Validate:** The implementation checks for meaningful evidence and avoids answering broad or unsupported requests.
7. **Answer:** It extracts a relevant sentence or table row and returns the supporting section. If evidence is insufficient, it returns `Please ask HR`.

The original `assistant` package, `answer(question)` interface, and `load_handbook()` workflow are preserved for compatibility with the starter tests.

## Research and Retrieval Benchmark

I compared section-based, fixed-window, and whole-chapter chunking. For retrieval, the benchmark compares plain BM25, TF-IDF cosine similarity, weighted BM25, dense Nomic embeddings, and hybrid weighted BM25 + dense retrieval using Reciprocal Rank Fusion (RRF).

The current 24-question development benchmark produced these top-1 section retrieval results:

| Method | Correct | Accuracy |
| --- | ---: | ---: |
| Plain BM25 | 23/24 | 95.83% |
| TF-IDF cosine | 23/24 | 95.83% |
| Weighted BM25 | 24/24 | 100% |
| Dense Nomic embeddings | 24/24 | 100% |
| Hybrid BM25 + dense (RRF) | 24/24 | 100% |

Weighted BM25 remains the production choice because dense and hybrid retrieval did not improve the measured result on this development set and require an additional embedding model. These figures are development results, not hidden-test accuracy. See [RESEARCH.md](RESEARCH.md) for methodology, end-to-end checks, limitations, and references.

### Re-run the dense and hybrid benchmark

Install and start Ollama, then download the embedding model:

```bash
ollama pull nomic-embed-text
python retrieval_benchmark.py
```

The script reads the labelled covered questions from `tests/test_own.py`, evaluates all retrieval approaches, checks the production answer path against 24 supported and 5 unsupported questions, and writes:

- `tests/retrieval_benchmark.json`
- `retrieval_benchmark_results.json`

The benchmark uses the local Ollama service at `http://localhost:11434` and the `nomic-embed-text` model.

## Tests

Run the starter sample tests, additional regression tests, and LLM opt-in tests:

```bash
python -m pytest tests -q
```

The latest verified local result for this project version is **63 passed**:

| Suite | Checks |
| --- | ---: |
| Starter sample tests | 8 |
| Additional regression tests | 53 |
| LLM activation-mode tests | 2 |
| **Total** | **63** |

The regression checks cover supported and unsupported policy questions, paraphrases, multi-part requests, tables, exceptions, superseded policies, and prompt-injection attempts. These are local tests on the candidate-generated handbook, not the evaluator's hidden questions.

## Optional LLM Integration

The project includes `assistant/llm.py` for OpenAI-compatible chat endpoints. No model URLs, model names, or API keys are hardcoded, and no API keys are committed to this repository. I tested connectivity with Ollama and Llama 3.2 3B using the standalone connectivity check:

```bash
ollama pull llama3.2:3b
python llm_smokecheck.py
```

A successful smoke test confirms API connectivity only; it does not prove that generated HR answers are accurate.

LLM answer generation is **disabled by default**. The presence of `LLM_BASE_URL`, `LLM_MODEL`, or `LLM_API_KEY` alone does not enable it. Explicit opt-in is required (`HR_ASSISTANT_USE_LLM` accepts `1`, `true`, `yes`, or `on`):

**PowerShell:**

```powershell
$env:HR_ASSISTANT_USE_LLM = "1"
$env:LLM_BASE_URL = "http://localhost:11434/v1"
$env:LLM_MODEL = "llama3.2:3b"
```

**macOS / Linux (bash):**

```bash
export HR_ASSISTANT_USE_LLM=1
export LLM_BASE_URL="http://localhost:11434/v1"
export LLM_MODEL="llama3.2:3b"
```

To return to deterministic mode, remove the opt-in variable or set it to `0`:

```powershell
Remove-Item Env:HR_ASSISTANT_USE_LLM -ErrorAction SilentlyContinue
```

```bash
unset HR_ASSISTANT_USE_LLM
```

During local regression testing, LLM-generated answers showed factual inconsistencies. Therefore, deterministic retrieval and extractive answering remain the default. The two tests in `tests/test_llm_mode.py` verify that model settings alone do not activate generation and that explicit opt-in can call the model client.

## Challenges and Decisions

- **Chunk boundaries:** Fixed windows can separate a rule from its conditions or split a table. Section chunks preserve policy context and make citations direct.
- **Similar sections:** Generic keyword overlap sometimes selected the wrong policy section. Heading boosts, query normalization, and evidence-overlap checks improved top-1 retrieval.
- **Outdated policies:** Appendix A is excluded so historical policies are not returned as current rules.
- **Unsupported questions:** Conservative evidence checks route unsupported requests to HR instead of guessing.
- **LLM reliability:** A working API connection did not guarantee correct HR facts. The deterministic path therefore remains the default.

## What I Would Improve

- Evaluate on a larger set of unseen questions.
- Add more indirect paraphrases and questions spanning three or more sections.
- Measure false-answer and false-abstention rates on a separate holdout set.
- Re-evaluate dense and hybrid retrieval on a larger, independently labelled dataset.
- Reassess LLM generation only if it can pass the same factual regression tests.

## AI Tool Use

AI tool usage was minimal—limited to drafting test-question phrasing, troubleshooting occasional edge cases, and minor code cleanup and review. The core design, benchmarking, testing, and final decisions are my own, and I can explain the full implementation.

## Deliverables and Submission

The assignment deliverables are:

1. A public GitHub repository containing the solution, additional tests, `README.md`, and `RESEARCH.md`.
2. A `RESEARCH.md` comparing chunking, keyword, vector, and hybrid retrieval; explaining abstention; and reporting measurements on a labelled set of at least 20 questions.
3. A video of no more than five minutes showing the assistant answering supported questions, refusing an unsupported question, and explaining one design decision in my own words.

Push the work to the repository's default branch. Submit the public repository URL and the video URL through the invitation submission link. Do not commit generated handbook data or API keys.

## Scoring Reference

| Component | Points |
| --- | ---: |
| Hidden tests | 50 |
| `RESEARCH.md` | 15 |
| Demonstration video | 15 |
| Code quality | 10 |
| Own tests | 5 |
| README and AI-use note | 5 |
| Level 4 bonus | +15 |