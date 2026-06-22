"""
corpus.py — Builds the training corpus from the portfolio's structured data.

Converts certifications, projects, and roadmap entries into natural-language
sentences used to train the skip-gram embedding model.
"""
import json
import re
from pathlib import Path
from collections import Counter

DATA_PATH = Path(__file__).parent.parent / "data.json"


def build_sentences():
    with open(DATA_PATH, "r") as f:
        data = json.load(f)

    sentences = []

    for c in data["certifications"]:
        skills = ", ".join(c["skills"])
        sentences.append(
            f"{c['name']} issued by {c['issuer']} covers skills including {skills}"
        )
        # second sentence per cert: issuer + date framing, gives the
        # corpus more surface area for terms like "cloud", "associate",
        # "training" to co-occur meaningfully across documents
        extra = f"This credential, {c['name']}, was issued in {c['issued']} by {c['issuer']}"
        if c.get("score"):
            extra += f" with a score of {c['score']}"
        sentences.append(extra)

    # Detailed, real project descriptions (matching the actual project
    # write-ups in projects/*.md) rather than single summary lines.
    project_details = {
        "MediReach AI": [
            "MediReach AI is a multi-agent rural healthcare assistant built for an Agents for Good track",
            "MediReach AI coordinates four specialized agents named Locator First Aid Medicine and Scheme",
            "The Locator agent in MediReach AI finds nearby healthcare facilities for rural users",
            "The First Aid agent in MediReach AI provides immediate response guidance during emergencies",
            "The Medicine agent in MediReach AI helps identify and explain medicines to patients",
            "The Scheme agent in MediReach AI surfaces relevant government health schemes for rural healthcare access",
            "MediReach AI was built using React and Next js for the frontend with Gemini powering agent intelligence",
            "MediReach AI was developed using Google's Antigravity agentic IDE as the development environment",
        ],
        "PrepMind AI": [
            "PrepMind AI is an EdTech SaaS platform for Indian engineering students preparing for campus placements",
            "PrepMind AI combines structured placement preparation content with AI assisted practice exercises",
            "PrepMind AI uses React with Vite for the frontend and FastAPI for the backend",
            "PrepMind AI uses Supabase for database and Clerk for authentication of student accounts",
            "PrepMind AI uses Razorpay for payment processing and n8n for workflow automation",
            "PrepMind AI uses OpenAI GPT 4o to power AI assisted practice and feedback for students",
            "PrepMind AI brand identity uses orange as the core brand color for its interface",
        ],
        "OREO Landing Page": [
            "The OREO landing page is a premium single page brand site built from scratch in vanilla HTML CSS and JavaScript",
            "The OREO landing page features a custom dual layer cursor replacing the system mouse pointer",
            "The OREO landing page uses scroll reveal animations powered by the IntersectionObserver browser API",
            "The OREO landing page includes hand built SVG cookie illustrations with rotation and floating motion",
            "The OREO landing page showcases a twelve flavor product catalog with live category filtering",
            "The OREO landing page includes an add to cart micro interaction with a sliding cart indicator",
            "The OREO landing page has an infinite CSS marquee strip cycling through flavor names",
            "The OREO landing page is fully responsive with breakpoints collapsing the grid on mobile devices",
        ],
    }

    for p in data["projects"]:
        if p["name"] in project_details:
            sentences.extend(project_details[p["name"]])
        else:
            stack = ", ".join(p["stack"])
            sentences.append(
                f"{p['name']} is described as {p['description']} built using {stack}"
            )

    for q in data["roadmap"]["quarters"]:
        focus = ", ".join(q["focus"])
        sentences.append(
            f"In {q['period']} of the roadmap the focus areas are {focus}"
        )
        # second sentence per quarter to give roadmap terms more
        # co-occurrence context across the corpus
        sentences.append(
            f"During {q['period']} the learning plan emphasizes {focus} as core topics"
        )

    return sentences


def tokenize(sentence):
    """Lowercase + strip punctuation, split on whitespace."""
    sentence = sentence.lower()
    sentence = re.sub(r"[^a-z0-9\s]", " ", sentence)
    return [tok for tok in sentence.split() if tok]


STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "by", "to", "for", "is", "was",
    "and", "with", "this", "as", "are",
}


def detect_bigrams(tokenized_sentences, min_count=3, threshold=15.0):
    """
    Phrase detection via pointwise mutual information (PMI), following
    the same idea used in the original word2vec paper's `word2phrase`
    tool (Mikolov et al., 2013) -- frequent, tightly-bound bigrams like
    "machine learning" or "first aid" get merged into a single token
    "machine_learning" / "first_aid" so the model treats them as one
    semantic unit instead of two independent words.

    score(w1, w2) = count(w1, w2) / (count(w1) * count(w2)) * total_tokens

    NOTE ON TUNING: with a small corpus (51 sentences here), raw PMI is
    noisy -- low absolute counts produce inflated scores for bigrams
    that are really just grammatical glue ("of the", "is a") rather
    than meaningful phrases. Two fixes applied: (1) stopwords are
    excluded from forming bigrams entirely, since a phrase merge should
    combine two *content* words, and (2) min_count and threshold are
    set conservatively (count >= 3, PMI > 15) so only bigrams that
    repeat across multiple distinct documents -- not once-off noise --
    get merged. This was tuned by inspecting actual output: an earlier,
    looser threshold (min_count=2, threshold=3.0) merged 147 bigrams,
    most of them stopword pairs like "by google" or "of the" rather
    than real phrases -- a concrete example of why PMI thresholds need
    empirical tuning, not just textbook defaults, on small corpora.
    """
    unigram_counts = Counter()
    bigram_counts = Counter()
    total_tokens = 0

    for sent in tokenized_sentences:
        total_tokens += len(sent)
        for tok in sent:
            unigram_counts[tok] += 1
        for i in range(len(sent) - 1):
            bigram_counts[(sent[i], sent[i + 1])] += 1

    merge_set = {}
    for (w1, w2), count in bigram_counts.items():
        if count < min_count:
            continue
        if w1 in STOPWORDS or w2 in STOPWORDS:
            continue
        score = (count * total_tokens) / (unigram_counts[w1] * unigram_counts[w2])
        if score > threshold:
            merge_set[(w1, w2)] = f"{w1}_{w2}"

    merged_sentences = []
    for sent in tokenized_sentences:
        merged = []
        i = 0
        while i < len(sent):
            if i < len(sent) - 1 and (sent[i], sent[i + 1]) in merge_set:
                merged.append(merge_set[(sent[i], sent[i + 1])])
                i += 2
            else:
                merged.append(sent[i])
                i += 1
        merged_sentences.append(merged)

    return merged_sentences, merge_set


def apply_bigram_merges(tokens, merge_set):
    """
    Applies a previously-learned bigram merge set to a fresh token list
    (e.g. a query at inference time). This MUST use the same merge_set
    learned during training -- otherwise a query like "machine learning"
    stays as two separate tokens while the trained vocabulary only has
    the merged "machine_learning", causing a silent vocabulary mismatch.
    """
    merged = []
    i = 0
    while i < len(tokens):
        if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) in merge_set:
            merged.append(merge_set[(tokens[i], tokens[i + 1])])
            i += 2
        else:
            merged.append(tokens[i])
            i += 1
    return merged


def build_tokenized_corpus(use_bigrams=True):
    sentences = build_sentences()
    tokenized = [tokenize(s) for s in sentences]
    if use_bigrams:
        tokenized, merges = detect_bigrams(tokenized)
        return tokenized, sentences, merges
    return tokenized, sentences, {}


if __name__ == "__main__":
    tokenized, raw, merges = build_tokenized_corpus()
    print(f"Built corpus: {len(raw)} sentences, "
          f"{sum(len(s) for s in tokenized)} tokens total (post-bigram-merge)")
    vocab = set(tok for sent in tokenized for tok in sent)
    print(f"Vocabulary size: {len(vocab)}")
    print(f"Detected {len(merges)} bigram phrases:")
    for (w1, w2), merged in sorted(merges.items()):
        print(f"  {w1} + {w2} -> {merged}")
