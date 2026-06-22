"""
lsa.py — TF-IDF weighted document embeddings via truncated SVD
(Latent Semantic Analysis / Deerwester et al., 1990), implemented from
scratch in NumPy.

WHY THIS APPROACH (and not word-level word2vec):
Word2vec needs a large corpus (typically tens of thousands of sentences
minimum) to produce semantically meaningful word vectors — with this
portfolio's ~17 short documents, word-level skip-gram training converges
but its nearest-neighbor results are dominated by co-occurrence noise,
not real semantics. That's a fundamental data-size limitation, not a bug.

LSA operates at the *document* level instead of the word level, which is
the right granularity for a small, structured corpus like this one: each
certification, project, or roadmap quarter is treated as one document.
TF-IDF captures term importance per document; truncated SVD finds the
latent semantic axes that best explain variance across the term-document
matrix, exactly as in the original Deerwester et al. paper.

Pipeline:
  1. Tokenize each document
  2. Build term-document matrix of raw counts
  3. Apply TF-IDF weighting
  4. Mean-center and compute truncated SVD (via NumPy's full SVD, then
     truncate to k singular values/vectors — implemented explicitly,
     not via a black-box "fit_transform")
  5. Project documents into the k-dimensional latent semantic space
  6. Cosine similarity in that space = semantic similarity
"""
import numpy as np


class LSAEmbedder:
    def __init__(self, n_components=8):
        self.k = n_components
        self.vocab = []
        self.word2idx = {}
        self.idf = None
        self.U_k = None       # term-to-latent-space matrix (V x k)
        self.S_k = None       # singular values (k,)
        self.Vt_k = None      # latent-to-document matrix (k x N)
        self.doc_vectors = None  # final document embeddings (N x k)
        self.merges = {}  # bigram merge set learned at training time

    # ---------- vocabulary + term-document matrix ----------
    def _build_vocab(self, tokenized_docs):
        vocab = sorted(set(tok for doc in tokenized_docs for tok in doc))
        self.vocab = vocab
        self.word2idx = {w: i for i, w in enumerate(vocab)}

    def _term_doc_counts(self, tokenized_docs):
        V, N = len(self.vocab), len(tokenized_docs)
        M = np.zeros((V, N), dtype=np.float64)
        for doc_idx, doc in enumerate(tokenized_docs):
            for tok in doc:
                M[self.word2idx[tok], doc_idx] += 1.0
        return M

    def _tfidf(self, counts):
        """
        TF: raw term frequency within a document.
        IDF: log(N / (1 + document frequency)) -- standard smoothed IDF.
        """
        V, N = counts.shape
        doc_freq = np.sum(counts > 0, axis=1)  # how many docs contain term i
        idf = np.log(N / (1.0 + doc_freq)) + 1.0  # +1 smoothing, never zero
        self.idf = idf
        tf = counts  # using raw counts as TF (documents are short, so
                      # raw counts already behave like reasonable weights)
        return tf * idf[:, None]

    def _truncated_svd(self, X, k):
        """
        Explicit truncated SVD via NumPy's full SVD, keeping only the
        top-k singular values/vectors. This *is* the real SVD computation
        (LAPACK under the hood via numpy.linalg.svd) -- truncation to k
        components is done manually here rather than calling a library's
        TruncatedSVD class, to keep the linear-algebra step transparent.
        """
        U, S, Vt = np.linalg.svd(X, full_matrices=False)
        k = min(k, S.shape[0])
        return U[:, :k], S[:k], Vt[:k, :]

    # ---------- fit ----------
    def fit(self, tokenized_docs):
        self._build_vocab(tokenized_docs)
        counts = self._term_doc_counts(tokenized_docs)
        X = self._tfidf(counts)

        # mean-center each term row (classic LSA preprocessing step)
        X_centered = X - X.mean(axis=1, keepdims=True)

        self.U_k, self.S_k, self.Vt_k = self._truncated_svd(X_centered, self.k)

        # document embeddings = S_k * Vt_k, transposed to (N x k)
        self.doc_vectors = (np.diag(self.S_k) @ self.Vt_k).T
        return self

    # ---------- inference: embed a new (unseen) document ----------
    def embed_document(self, tokens):
        """
        Project a new document into the existing latent space:
            tfidf_vector (V,) -> U_k.T @ tfidf_vector -> (k,)
        This is the standard LSA "fold-in" formula for out-of-sample docs.
        """
        vec = np.zeros(len(self.vocab))
        for tok in tokens:
            if tok in self.word2idx:
                vec[self.word2idx[tok]] += 1.0
        vec = vec * self.idf  # apply the same IDF weights learned at fit time
        # fold into latent space, scaled by inverse singular values
        projected = self.U_k.T @ vec
        with np.errstate(divide="ignore", invalid="ignore"):
            scaled = np.where(self.S_k > 1e-10, projected, 0.0)
        return scaled

    @staticmethod
    def cosine_similarity(a, b):
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-10 or nb < 1e-10:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    def most_similar_documents(self, query_tokens, top_n=5):
        q_vec = self.embed_document(query_tokens)
        sims = [
            self.cosine_similarity(q_vec, self.doc_vectors[i])
            for i in range(self.doc_vectors.shape[0])
        ]
        order = np.argsort(sims)[::-1]
        return [(int(i), float(sims[i])) for i in order[:top_n]]

    # ---------- persistence ----------
    def save(self, path, merges=None):
        merge_keys = np.array(
            [f"{w1}\t{w2}" for (w1, w2) in (merges or {}).keys()], dtype=object
        )
        merge_vals = np.array(list((merges or {}).values()), dtype=object)
        np.savez(
            path,
            vocab=np.array(self.vocab, dtype=object),
            idf=self.idf,
            U_k=self.U_k,
            S_k=self.S_k,
            Vt_k=self.Vt_k,
            doc_vectors=self.doc_vectors,
            k=self.k,
            merge_keys=merge_keys,
            merge_vals=merge_vals,
        )

    @classmethod
    def load(cls, path):
        npz = np.load(path, allow_pickle=True)
        model = cls(n_components=int(npz["k"]))
        model.vocab = list(npz["vocab"])
        model.word2idx = {w: i for i, w in enumerate(model.vocab)}
        model.idf = npz["idf"]
        model.U_k = npz["U_k"]
        model.S_k = npz["S_k"]
        model.Vt_k = npz["Vt_k"]
        model.doc_vectors = npz["doc_vectors"]

        merges = {}
        if "merge_keys" in npz:
            for key, val in zip(npz["merge_keys"], npz["merge_vals"]):
                w1, w2 = key.split("\t")
                merges[(w1, w2)] = val
        model.merges = merges
        return model


if __name__ == "__main__":
    from corpus import build_tokenized_corpus, tokenize, apply_bigram_merges

    tokenized, raw, merges = build_tokenized_corpus()
    print(f"Fitting LSA on {len(raw)} documents ({len(merges)} bigram phrases detected)\n")

    model = LSAEmbedder(n_components=8)
    model.fit(tokenized)

    print(f"Vocabulary size: {len(model.vocab)}")
    print(f"Singular values (top 8): {np.round(model.S_k, 3)}\n")

    test_queries = [
        "python machine learning skills",
        "multi agent system healthcare",
        "cloud certification",
        "deep learning roadmap",
        "artificial intelligence foundations",
    ]

    for q in test_queries:
        q_tokens = apply_bigram_merges(tokenize(q), merges)
        results = model.most_similar_documents(q_tokens, top_n=3)
        print(f"Query: '{q}'  (tokens after bigram merge: {q_tokens})")
        for idx, score in results:
            print(f"   [{score:.3f}] {raw[idx][:90]}")
        print()
