"""
query.py — CLI interface to the trained LSA semantic search model.

Used by the Node.js MCP server (src/index.js) as a subprocess: it passes
a query string as argv[1], this script loads the pre-trained model,
embeds the query, ranks all documents by cosine similarity, and prints
the results as JSON to stdout.

Usage:
    python3 query.py "multi agent healthcare system" [top_n]
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from corpus import build_tokenized_corpus, tokenize, apply_bigram_merges  # noqa: E402
from lsa import LSAEmbedder  # noqa: E402

MODEL_PATH = Path(__file__).parent / "lsa_model.npz"


def main():
    if len(sys.argv) < 2:
        print(json.dumps({"error": "Usage: query.py <query string> [top_n]"}))
        sys.exit(1)

    query = sys.argv[1]
    top_n = int(sys.argv[2]) if len(sys.argv) > 2 else 5

    if not MODEL_PATH.exists():
        print(json.dumps({"error": "Model not trained yet. Run train.py first."}))
        sys.exit(1)

    model = LSAEmbedder.load(str(MODEL_PATH))
    _, raw_sentences, _ = build_tokenized_corpus()

    # Apply the SAME bigram merges learned at training time, so a query
    # like "machine learning" correctly matches the trained vocabulary
    # entry "machine_learning" instead of staying as two separate,
    # unmatched tokens.
    q_tokens = apply_bigram_merges(tokenize(query), model.merges)
    results = model.most_similar_documents(q_tokens, top_n=top_n)

    output = {
        "query": query,
        "method": "TF-IDF weighted Latent Semantic Analysis (truncated SVD)",
        "n_components": int(model.k),
        "query_tokens_after_bigram_merge": q_tokens,
        "results": [
            {
                "rank": rank + 1,
                "similarity": round(score, 4),
                "text": raw_sentences[idx],
            }
            for rank, (idx, score) in enumerate(results)
        ],
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
