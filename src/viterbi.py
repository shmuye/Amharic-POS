"""Task 3: Viterbi decoding in log space, written from scratch (NumPy arrays only)."""
import numpy as np

from tokenizer import fold_variants
from train import UNK, load_model


def viterbi(obs, log_pi, log_A, log_B):
    """Return (best tag ids, best log score, V matrix, backpointer matrix).

    obs      : word ids w_1 ... w_n
    log_pi   : (T,)   log initial probabilities
    log_A    : (T, T) log transitions, log_A[previous, current]
    log_B    : (T, W) log emissions
    V[i, t]  : best log score of any tag path for w_1..w_i that ends in tag t
    bp[i, t] : the previous tag on that best path (row 0 is unused)
    Time O(n |T|^2), memory O(n |T|).
    """
    n, num_tags = len(obs), len(log_pi)
    V = np.full((n, num_tags), -np.inf)
    bp = np.zeros((n, num_tags), dtype=int)

    # 1. Initialisation: V_1(t) = log pi(t) + log B(t, w_1)
    V[0] = log_pi + log_B[:, obs[0]]

    # 2. Recursion: V_i(t) = max_t' [V_{i-1}(t') + log A(t' -> t)] + log B(t, w_i)
    for i in range(1, n):
        scores = V[i - 1][:, None] + log_A       # scores[t', t]
        bp[i] = scores.argmax(axis=0)            # ties: lowest tag index wins
        V[i] = scores.max(axis=0) + log_B[:, obs[i]]

    # 3. Termination: t_n* = argmax_t V_n(t)
    last = int(V[n - 1].argmax())
    best_score = float(V[n - 1, last])

    # 4. Backtracking: t_{i-1}* = bp_i(t_i*)
    path = [last]
    for i in range(n - 1, 0, -1):
        path.append(int(bp[i, path[-1]]))
    path.reverse()

    return path, best_score, V, bp


class Tagger:
    """Loads a saved model and tags tokenised sentences.

    fold=False (default) is the model exactly as trained on WIC. With fold=True, a word
    that is missing from the vocabulary is looked up again with traditional letter
    variants folded to WIC's spelling (used for GPAC and the command-line tool only).
    """

    def __init__(self, model=None, fold=False):
        model = model or load_model()
        self.tags = model["tags"]
        self.word_id = {w: i for i, w in enumerate(model["words"])}
        self.log_pi = np.log(model["pi"])
        self.log_A = np.log(model["A"])
        self.log_B = np.log(model["B"])
        self.fold = fold

    def word_index(self, word):
        """Vocabulary id of a word, or None if it is not in the vocabulary."""
        index = self.word_id.get(word)
        if index is None and self.fold:
            index = self.word_id.get(fold_variants(word))
        return index

    def encode(self, words):
        """Map each word to its id; words outside the vocabulary become <UNK>."""
        unk = self.word_id[UNK]
        ids = [self.word_index(w) for w in words]
        return [unk if i is None else i for i in ids]

    def is_unknown(self, word):
        return self.word_index(word) is None or word == UNK

    def tag(self, words):
        """Return a list of (word, predicted tag, is_unknown)."""
        if not words:
            return []
        path, _, _, _ = viterbi(self.encode(words), self.log_pi, self.log_A, self.log_B)
        return [(w, self.tags[t], self.is_unknown(w)) for w, t in zip(words, path)]


if __name__ == "__main__":
    from preprocess import read_split
    from train import ROOT

    tagger = Tagger()
    sentence = read_split(ROOT / "data" / "processed" / "val.tsv")[0]
    words = [w for w, _ in sentence]
    for (word, gold), (_, pred, unk) in zip(sentence, tagger.tag(words)):
        mark = "" if gold == pred else "  <-- wrong"
        print(f"{word:15s} gold={gold:6s} pred={pred:6s}{'  [UNK]' if unk else ''}{mark}")