"""
word2vec.py — Skip-gram word2vec with negative sampling, implemented from
scratch in NumPy (Mikolov et al., 2013: "Distributed Representations of
Words and Phrases and their Compositionality").

No pretrained weights, no external ML framework. Every gradient update
below is computed explicitly.

Architecture:
  - Input word  -> "center" embedding matrix  W_in  (V x D)
  - Context word -> "context" embedding matrix W_out (V x D)
  - Training objective: skip-gram with negative sampling (SGNS)
        L = -log(sigmoid(v_center . v_context_pos))
            - sum_k log(sigmoid(-v_center . v_context_neg_k))
  - Final word vector = W_in (the center-word embedding matrix)
"""
import numpy as np
from collections import Counter


class Word2Vec:
    def __init__(self, embedding_dim=32, window_size=3, negative_samples=5,
                 learning_rate=0.05, epochs=300, seed=42):
        self.dim = embedding_dim
        self.window = window_size
        self.k = negative_samples
        self.lr = learning_rate
        self.epochs = epochs
        self.rng = np.random.default_rng(seed)

        self.word2idx = {}
        self.idx2word = []
        self.vocab_size = 0
        self.W_in = None   # center-word embeddings (V x D)
        self.W_out = None  # context-word embeddings (V x D)
        self.unigram_dist = None  # for negative sampling

    # ---------- vocabulary ----------
    def build_vocab(self, tokenized_sentences, min_count=1):
        counts = Counter(tok for sent in tokenized_sentences for tok in sent)
        counts = {w: c for w, c in counts.items() if c >= min_count}

        self.idx2word = sorted(counts.keys())
        self.word2idx = {w: i for i, w in enumerate(self.idx2word)}
        self.vocab_size = len(self.idx2word)

        freqs = np.array([counts[w] for w in self.idx2word], dtype=np.float64)
        # subsampling-friendly unigram distribution, raised to 3/4 power
        # (standard word2vec trick: smooths frequency distribution for
        # negative sampling so rare words aren't drowned out)
        unigram = freqs ** 0.75
        self.unigram_dist = unigram / unigram.sum()

        return self

    def init_weights(self):
        # small random init, standard for embedding layers
        self.W_in = (self.rng.random((self.vocab_size, self.dim)) - 0.5) / self.dim
        self.W_out = (self.rng.random((self.vocab_size, self.dim)) - 0.5) / self.dim
        return self

    # ---------- training pair generation ----------
    def generate_pairs(self, tokenized_sentences):
        pairs = []
        for sent in tokenized_sentences:
            idxs = [self.word2idx[w] for w in sent if w in self.word2idx]
            n = len(idxs)
            for center_pos in range(n):
                window = self.rng.integers(1, self.window + 1)
                start = max(0, center_pos - window)
                end = min(n, center_pos + window + 1)
                for ctx_pos in range(start, end):
                    if ctx_pos != center_pos:
                        pairs.append((idxs[center_pos], idxs[ctx_pos]))
        return pairs

    def sample_negatives(self, k, exclude_idx):
        negs = self.rng.choice(self.vocab_size, size=k, p=self.unigram_dist)
        # resample any accidental collision with the true context word
        for i in range(len(negs)):
            while negs[i] == exclude_idx:
                negs[i] = self.rng.choice(self.vocab_size, p=self.unigram_dist)
        return negs

    @staticmethod
    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

    # ---------- training loop (explicit SGD, no autodiff) ----------
    def train(self, tokenized_sentences, verbose=True):
        self.build_vocab(tokenized_sentences)
        self.init_weights()
        pairs = self.generate_pairs(tokenized_sentences)

        history = []
        for epoch in range(self.epochs):
            self.rng.shuffle(pairs)
            total_loss = 0.0

            for center_idx, context_idx in pairs:
                v_center = self.W_in[center_idx]          # (D,)
                v_context = self.W_out[context_idx]        # (D,)

                # ---- positive sample ----
                score_pos = np.dot(v_center, v_context)
                pred_pos = self.sigmoid(score_pos)
                grad_pos = pred_pos - 1.0   # d(loss)/d(score) for positive pair
                total_loss += -np.log(pred_pos + 1e-10)

                grad_center = grad_pos * v_context
                grad_context_pos = grad_pos * v_center
                self.W_out[context_idx] -= self.lr * grad_context_pos

                # ---- negative samples ----
                neg_idxs = self.sample_negatives(self.k, context_idx)
                for neg_idx in neg_idxs:
                    v_neg = self.W_out[neg_idx]
                    score_neg = np.dot(v_center, v_neg)
                    pred_neg = self.sigmoid(score_neg)
                    grad_neg = pred_neg  # d(loss)/d(score) for negative pair
                    total_loss += -np.log(1 - pred_neg + 1e-10)

                    grad_center += grad_neg * v_neg
                    self.W_out[neg_idx] -= self.lr * grad_neg * v_center

                self.W_in[center_idx] -= self.lr * grad_center

            avg_loss = total_loss / max(len(pairs), 1)
            history.append(avg_loss)
            if verbose and (epoch % 50 == 0 or epoch == self.epochs - 1):
                print(f"epoch {epoch:4d}  avg_loss = {avg_loss:.4f}")

        return history

    # ---------- inference ----------
    def get_vector(self, word):
        if word not in self.word2idx:
            return None
        return self.W_in[self.word2idx[word]]

    def sentence_vector(self, tokens):
        """Average pooling of in-vocab word vectors -> sentence embedding."""
        vecs = [self.get_vector(t) for t in tokens if t in self.word2idx]
        vecs = [v for v in vecs if v is not None]
        if not vecs:
            return np.zeros(self.dim)
        return np.mean(vecs, axis=0)

    def most_similar(self, word, top_n=5):
        v = self.get_vector(word)
        if v is None:
            return []
        sims = self._cosine_sim_all(v)
        order = np.argsort(-sims)
        results = []
        for i in order:
            w = self.idx2word[i]
            if w == word:
                continue
            results.append((w, float(sims[i])))
            if len(results) >= top_n:
                break
        return results

    def _cosine_sim_all(self, v):
        norms = np.linalg.norm(self.W_in, axis=1) + 1e-10
        v_norm = np.linalg.norm(v) + 1e-10
        return (self.W_in @ v) / (norms * v_norm)

    # ---------- persistence ----------
    def save(self, path):
        np.savez(
            path,
            W_in=self.W_in,
            W_out=self.W_out,
            idx2word=np.array(self.idx2word, dtype=object),
            dim=self.dim,
        )

    @classmethod
    def load(cls, path):
        npz = np.load(path, allow_pickle=True)
        model = cls(embedding_dim=int(npz["dim"]))
        model.idx2word = list(npz["idx2word"])
        model.word2idx = {w: i for i, w in enumerate(model.idx2word)}
        model.vocab_size = len(model.idx2word)
        model.W_in = npz["W_in"]
        model.W_out = npz["W_out"]
        return model


if __name__ == "__main__":
    from corpus import build_tokenized_corpus

    tokenized, raw, merges = build_tokenized_corpus()
    print(f"Training on {len(raw)} sentences, vocab from {sum(len(s) for s in tokenized)} tokens "
          f"({len(merges)} bigram phrases detected)\n")

    model = Word2Vec(embedding_dim=32, window_size=3, negative_samples=5,
                      learning_rate=0.05, epochs=300)
    model.train(tokenized)

    print("\n--- Nearest neighbors after training ---")
    for w in ["python", "ai", "agents", "cloud", "machine"]:
        if w in model.word2idx:
            print(f"\n'{w}' ->", model.most_similar(w, top_n=5))
        else:
            print(f"\n'{w}' not in vocabulary")
