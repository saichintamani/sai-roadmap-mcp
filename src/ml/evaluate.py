"""
evaluate.py — Quantitative evaluation of the semantic search model using
precision@k against a hand-labeled relevance test set.

This is the part most small ML side-projects skip: instead of showing a
handful of queries that "look like they work," this defines an explicit
ground truth (which documents *should* match which queries) and reports
a real metric.

Metric: Precision@k = (# relevant docs in top-k results) / k

A document is labeled "relevant" to a query if it is judged on-topic by
hand below -- this is a small, manually curated gold set (not auto-
generated), which is the honest approach for a corpus this size; an
automatically generated eval set would just be testing the model against
itself.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from corpus import build_tokenized_corpus, tokenize, apply_bigram_merges  # noqa: E402
from lsa import LSAEmbedder  # noqa: E402

MODEL_PATH = Path(__file__).parent / "lsa_model.npz"


# Each entry: (query, set of substrings that identify a "relevant"
# document). A retrieved document counts as relevant if ANY of its
# substrings appears in the document text. Substrings are deliberately
# distinctive phrases, not generic words, to avoid false positives.
EVAL_SET = [
    (
        "python certifications",
        {"Python 3.4.3", "Python for Machine Learning"},
    ),
    (
        "cloud computing certifications",
        {"Google Cloud", "Oracle Cloud"},
    ),
    (
        "multi agent healthcare assistant",
        {"MediReach AI"},
    ),
    (
        "edtech platform for students",
        {"PrepMind AI"},
    ),
    (
        "frontend animation and design",
        {"OREO landing page", "scroll reveal", "cursor"},
    ),
    (
        "hackathon and competition experience",
        {"Cygnus 2025 Hackathon"},
    ),
    (
        "SQL and database skills",
        {"SQL Course Certification", "Database Management"},
    ),
    (
        "generative AI and large language models",
        {"Generative AI for Business", "Large Language Models"},
    ),
    (
        "deep learning quarter in the roadmap",
        {"Deep Learning & NLP Foundations"},
    ),
    (
        "agentic IDE development tools",
        {"Antigravity", "Agentic IDEs"},
    ),
]


def precision_at_k(retrieved_texts, relevant_substrings, k):
    top_k = retrieved_texts[:k]
    hits = sum(
        1 for text in top_k
        if any(sub.lower() in text.lower() for sub in relevant_substrings)
    )
    return hits / k


def main():
    if not MODEL_PATH.exists():
        print("Model not trained yet. Run train.py first.")
        sys.exit(1)

    model = LSAEmbedder.load(str(MODEL_PATH))
    _, raw_sentences, _ = build_tokenized_corpus()

    k_values = [1, 3, 5]
    scores = {k: [] for k in k_values}

    print(f"{'Query':<45} " + "  ".join(f"P@{k}" for k in k_values))
    print("-" * 70)

    for query, relevant in EVAL_SET:
        q_tokens = apply_bigram_merges(tokenize(query), model.merges)
        max_k = max(k_values)
        results = model.most_similar_documents(q_tokens, top_n=max_k)
        retrieved_texts = [raw_sentences[idx] for idx, _ in results]

        row = [f"{query:<45}"]
        for k in k_values:
            p_at_k = precision_at_k(retrieved_texts, relevant, k)
            scores[k].append(p_at_k)
            row.append(f"{p_at_k:.2f}")
        print("  ".join(row))

    print("-" * 70)
    summary = ["MEAN".ljust(45)]
    for k in k_values:
        mean_p = sum(scores[k]) / len(scores[k])
        summary.append(f"{mean_p:.2f}")
    print("  ".join(summary))

    print(
        f"\nEvaluated on {len(EVAL_SET)} hand-labeled queries against "
        f"{len(raw_sentences)} documents."
    )
    print(
        "Note: P@1 and P@3 matter more than P@5 here -- with only "
        f"{len(raw_sentences)} documents, several queries have fewer than "
        "5 truly relevant documents to retrieve, so P@5 is expected to be "
        "lower by construction, not because retrieval quality drops."
    )


if __name__ == "__main__":
    main()
