"""Compare weighted BM25, dense Nomic embeddings, and hybrid RRF retrieval.

Run from the project root after generating data/handbook.md:
    python retrieval_benchmark.py

Uses the existing labelled cases in tests/test_own.py and the Ollama
nomic-embed-text model. It does not modify assistant/qa.py.
"""
from __future__ import annotations

import ast
import json
import math
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from assistant import qa

ROOT = Path(__file__).resolve().parent
TEST_FILE = ROOT / "tests" / "test_own.py"
EMBED_MODEL = "nomic-embed-text"
OLLAMA_HOST = "http://localhost:11434"
BATCH_SIZE = 24
RRF_K = 60

UNSUPPORTED_CASES = [
    "Does the company provide a free bus from the railway station?",
    "Can the company reimburse my gym membership?",
    "Does Tarangini provide a pet insurance benefit?",
    "Does the company provide lunch vouchers?",
    "Can employees get a salary increment after six months?",
]


def load_labelled_cases() -> list[tuple[str, str, str]]:
    """Read CASES from test_own.py so the benchmark uses the existing labels."""
    if not TEST_FILE.exists():
        raise FileNotFoundError(f"Cannot find {TEST_FILE}")

    tree = ast.parse(TEST_FILE.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = [target.id for target in node.targets if isinstance(target, ast.Name)]
            if "CASES" in names:
                cases = ast.literal_eval(node.value)
                if not isinstance(cases, list) or len(cases) < 20:
                    raise ValueError("CASES must contain at least 20 labelled questions")
                return cases
    raise ValueError("Could not find the CASES list in tests/test_own.py")


def ollama_embed(texts: list[str]) -> list[list[float]]:
    """Call Ollama's local /api/embed endpoint in small batches."""
    all_vectors: list[list[float]] = []
    url = f"{OLLAMA_HOST.rstrip('/')}/api/embed"

    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        payload = json.dumps({"model": EMBED_MODEL, "input": batch}).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            details = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Ollama returned HTTP {exc.code}: {details}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(
                "Could not reach Ollama. Make sure Ollama is running and "
                "nomic-embed-text is installed with `ollama list`."
            ) from exc

        vectors = data.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(batch):
            raise RuntimeError(f"Unexpected /api/embed response: {data}")
        all_vectors.extend(vectors)

    return all_vectors


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity with protection against zero-length vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if not norm_a or not norm_b:
        return 0.0
    return dot / (norm_a * norm_b)


def plain_tokens(text: str) -> list[str]:
    """Basic tokenization for the unweighted BM25 and TF-IDF baselines."""
    return [token for token in re.findall(r"[a-z]+|\d+(?:\.\d+)?", text.lower())
            if token not in qa._STOPWORDS]


def plain_bm25_scores(question: str, sections: tuple[qa.Section, ...]) -> list[float]:
    """Standard BM25 without synonym expansion, heading boosts, or custom rules."""
    query_terms = plain_tokens(question)
    documents = [plain_tokens(section.searchable_text) for section in sections]
    count = len(documents)
    if not count or not query_terms:
        return [0.0] * count
    average_length = sum(len(doc) for doc in documents) / count or 1.0
    document_frequency: dict[str, int] = {}
    for document in documents:
        for term in set(document):
            document_frequency[term] = document_frequency.get(term, 0) + 1
    scores: list[float] = []
    k1, b = 1.5, 0.75
    for document in documents:
        frequencies: dict[str, int] = {}
        for term in document:
            frequencies[term] = frequencies.get(term, 0) + 1
        score = 0.0
        for term in query_terms:
            frequency = frequencies.get(term, 0)
            if not frequency:
                continue
            df = document_frequency.get(term, 0)
            inverse_frequency = math.log(1 + (count - df + 0.5) / (df + 0.5))
            denominator = frequency + k1 * (1 - b + b * len(document) / average_length)
            score += inverse_frequency * (frequency * (k1 + 1)) / denominator
        scores.append(score)
    return scores


def tfidf_scores(question: str, sections: tuple[qa.Section, ...]) -> list[float]:
    """Sparse TF-IDF cosine baseline, included to compare sparse vector search."""
    query_terms = plain_tokens(question)
    documents = [plain_tokens(section.searchable_text) for section in sections]
    count = len(documents)
    if not count or not query_terms:
        return [0.0] * count
    document_frequency: dict[str, int] = {}
    for document in documents:
        for term in set(document):
            document_frequency[term] = document_frequency.get(term, 0) + 1
    idf = {term: math.log((count + 1) / (frequency + 1)) + 1.0
           for term, frequency in document_frequency.items()}

    def vectorize(tokens: list[str]) -> dict[str, float]:
        frequencies: dict[str, int] = {}
        for term in tokens:
            frequencies[term] = frequencies.get(term, 0) + 1
        return {term: frequency * idf.get(term, 0.0)
                for term, frequency in frequencies.items() if term in idf}

    query_vector = vectorize(query_terms)
    query_norm = math.sqrt(sum(value * value for value in query_vector.values())) or 1.0
    scores: list[float] = []
    for document in documents:
        document_vector = vectorize(document)
        document_norm = math.sqrt(sum(value * value for value in document_vector.values())) or 1.0
        dot = sum(value * document_vector.get(term, 0.0)
                  for term, value in query_vector.items())
        scores.append(dot / (query_norm * document_norm))
    return scores


def ranked_indices(scores: list[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)


def reciprocal_rank_fusion(
    keyword_order: list[int], dense_order: list[int], count: int
) -> list[int]:
    """Combine keyword and dense rankings with standard RRF (k=60)."""
    fused: dict[int, float] = {i: 0.0 for i in range(count)}
    for order in (keyword_order, dense_order):
        for rank, index in enumerate(order, start=1):
            fused[index] += 1.0 / (RRF_K + rank)
    return sorted(fused, key=lambda i: fused[i], reverse=True)


def section_number(label: str | None) -> str | None:
    if not label:
        return None
    match = re.match(r"\s*(\d+\.\d+)", label)
    return match.group(1) if match else None


def accuracy(rows: list[dict[str, Any]], key: str) -> tuple[int, int, float]:
    correct = sum(row[key] == row["expected_section"] for row in rows)
    total = len(rows)
    return correct, total, (100.0 * correct / total if total else 0.0)


def main() -> int:
    sections = qa._sections()
    cases = load_labelled_cases()
    if not sections:
        raise RuntimeError("No handbook sections loaded. Generate data/handbook.md first.")

    questions = [case[0] for case in cases]
    document_texts = [f"search_document: {section.searchable_text}" for section in sections]
    query_texts = [f"search_query: {question}" for question in questions]

    print(f"Loaded {len(sections)} handbook sections and {len(cases)} labelled questions.")
    print(f"Creating Nomic embeddings with Ollama model: {EMBED_MODEL}")
    document_vectors = ollama_embed(document_texts)
    query_vectors = ollama_embed(query_texts)

    results: list[dict[str, Any]] = []
    for question, expected_section, expected_fact in cases:
        query_tokens = list(dict.fromkeys(qa._tokens(question)))
        plain_bm25_order = ranked_indices(plain_bm25_scores(question, sections))
        tfidf_order = ranked_indices(tfidf_scores(question, sections))
        weighted_scores = qa._bm25_scores(query_tokens, sections)
        weighted_order = ranked_indices(weighted_scores)

        query_index = len(results)
        dense_scores = [
            cosine_similarity(query_vectors[query_index], document_vector)
            for document_vector in document_vectors
        ]
        dense_order = ranked_indices(dense_scores)
        hybrid_order = reciprocal_rank_fusion(weighted_order, dense_order, len(sections))

        results.append(
            {
                "question": question,
                "expected_section": expected_section,
                "expected_fact": expected_fact,
                "plain_bm25_top1": sections[plain_bm25_order[0]].number if plain_bm25_order else None,
                "tfidf_cosine_top1": sections[tfidf_order[0]].number if tfidf_order else None,
                "weighted_bm25_top1": sections[weighted_order[0]].number if weighted_order else None,
                "dense_top1": sections[dense_order[0]].number if dense_order else None,
                "hybrid_rrf_top1": sections[hybrid_order[0]].number if hybrid_order else None,
            }
        )

    print("\nTOP-1 SECTION RETRIEVAL")
    summary: dict[str, dict[str, Any]] = {}
    method_keys = (
        ("Plain BM25", "plain_bm25_top1"),
        ("TF-IDF cosine (sparse vectors)", "tfidf_cosine_top1"),
        ("Weighted BM25", "weighted_bm25_top1"),
        ("Dense Nomic embeddings", "dense_top1"),
        ("Hybrid weighted BM25 + dense (RRF)", "hybrid_rrf_top1"),
    )
    for label, key in method_keys:
        correct, total, percent = accuracy(results, key)
        summary[label] = {"correct": correct, "total": total, "top1_accuracy_percent": round(percent, 2)}
        print(f"{label:30s} {correct:2d}/{total}  ({percent:.2f}%)")

    print("\nMISRETRIEVED QUESTIONS")
    for label, key in method_keys:
        failures = [row for row in results if row[key] != row["expected_section"]]
        print(f"\n{label}:")
        if not failures:
            print("  None")
        for row in failures:
            print(
                f"  Expected {row['expected_section']}, got {row[key]}: "
                f"{row['question']}"
            )

    # Evaluate the end-to-end production assistant separately, including facts
    # and unsupported questions. This does not alter the retrieval-only scores.
    print("\nPRODUCTION ANSWER CHECK (current assistant.answer)")
    supported_correct = 0
    for question, expected_section, expected_fact in cases:
        actual = qa.answer(question)
        answer_text = re.sub(r"(?<=\d),(?=\d)", "", actual["answer"].lower())
        fact_ok = expected_fact.lower() in answer_text
        section_ok = section_number(actual.get("section")) == expected_section
        supported_correct += bool(fact_ok and section_ok)
    print(f"Supported fact + section: {supported_correct}/{len(cases)}")

    unsupported_results = []
    for question in UNSUPPORTED_CASES:
        actual = qa.answer(question)
        is_correct = actual.get("section") is None and "ask hr" in actual.get("answer", "").lower()
        unsupported_results.append(
            {
                "question": question,
                "expected_section": None,
                "expected_answer": "Please ask HR",
                "actual_section": actual.get("section"),
                "actual_answer": actual.get("answer"),
                "correct_abstention": is_correct,
            }
        )
    abstentions = sum(row["correct_abstention"] for row in unsupported_results)
    print(f"Unsupported questions correctly escalated: {abstentions}/{len(unsupported_results)}")

    # Persist a labelled set plus transparent raw results for RESEARCH.md.
    dataset = [
        {
            "question": question,
            "expected_section": expected_section,
            "expected_fact": expected_fact,
            "covered": True,
        }
        for question, expected_section, expected_fact in cases
    ] + [
        {
            "question": question,
            "expected_section": None,
            "expected_answer": "Please ask HR",
            "covered": False,
        }
        for question in UNSUPPORTED_CASES
    ]

    dataset_path = ROOT / "tests" / "retrieval_benchmark.json"
    dataset_path.write_text(json.dumps(dataset, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    output = {
        "embedding_model": EMBED_MODEL,
        "ollama_host": OLLAMA_HOST,
        "rrf_k": RRF_K,
        "covered_question_count": len(cases),
        "unsupported_question_count": len(UNSUPPORTED_CASES),
        "retrieval_top1": summary,
        "production_supported_fact_and_section": {
            "correct": supported_correct,
            "total": len(cases),
        },
        "production_unsupported_abstention": {
            "correct": abstentions,
            "total": len(unsupported_results),
        },
        "retrieval_details": results,
        "unsupported_details": unsupported_results,
    }
    results_path = ROOT / "retrieval_benchmark_results.json"
    results_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\nSaved labelled questions to: {dataset_path.relative_to(ROOT)}")
    print(f"Saved benchmark results to: {results_path.relative_to(ROOT)}")
    print("\nDo not copy any accuracy numbers into RESEARCH.md until you review these results.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
