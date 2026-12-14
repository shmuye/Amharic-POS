"""Optional extension (Task 2E): unknown-word classes chosen from surface features.

The required model maps every unknown word to one <UNK> token. In Amharic this throws away a lot:
prepositions and conjunctions are attached to the word (የ-, በ-, ለ-, ...), and the WIC tagset encodes
that attachment (N vs NP, V vs VP). So the first and last letters of a word are good clues to its tag.

Here a rare training word (frequency <= k) is replaced by a class token such as <UNK:የ-> built from

    first letter  : one of PREFIX_LETTERS, otherwise "-"
    last letter   : one of SUFFIX_LETTERS, otherwise "-"
    digit flag    : "D" if the word contains a Latin or Ethiopic digit

At test time a word that is not in the vocabulary gets the class token of its own features if that
class was seen in training, otherwise plain <UNK>. The HMM, Viterbi code and all formulas are the same.

k and alpha are chosen on the VALIDATION set; the test set is scored once, at the end. The required
model in models/ is not touched: the extension is saved separately in models/ext/ and reported as an
extra row next to it.

    python3 src/extension.py
"""
import csv
from collections import Counter

import numpy as np
from sklearn.metrics import confusion_matrix

from evaluate import build_baseline, summarise
from preprocess import read_split
from train import ROOT, TRAIN_FILE, UNK, load_model, save_model, train
from tune import ALPHAS, KS, evaluate
from viterbi import Tagger

VAL_FILE = ROOT / "data" / "processed" / "val.tsv"
TEST_FILE = ROOT / "data" / "processed" / "test.tsv"
EXT_DIR = ROOT / "models" / "ext"
OUT_DIR = ROOT / "outputs" / "extension"

# Letters that start the common attached prepositions, conjunctions and verb prefixes (chosen from
# the training data: they are the most frequent word-initial letters of NP / VP words), and letters
# that end common suffixes (definiteness, object, plural, 'and', 'also', person endings).
PREFIX_LETTERS = "የበለከእአተመስ"
SUFFIX_LETTERS = "ውንችምናልዋቸኝ"


def _has_digit(word):
    return any(c.isdigit() or "፩" <= c <= "፼" for c in word)


def unk_class(word):
    """Class token of a word, from its first letter, last letter and a digit flag."""
    first = word[0] if word and word[0] in PREFIX_LETTERS else "-"
    last = word[-1] if word and word[-1] in SUFFIX_LETTERS else "-"
    return f"<UNK:{first}{last}{'D' if _has_digit(word) else ''}>"


def train_ext(sentences, k, alpha):
    """Same as train.train, but rare words become class tokens instead of one <UNK>."""
    freq = Counter(w for s in sentences for w, _ in s)
    mapped = [[(w if freq[w] > k else unk_class(w), t) for w, t in s] for s in sentences]
    model = train(mapped, k, alpha)
    model["unk_classes"] = True
    return model


class ExtTagger(Tagger):
    """Tagger whose unknown words use their surface class. The unknown flag keeps its meaning:
    True for every word that is not in the training vocabulary."""

    def encode(self, words):
        ids = []
        for w in words:
            index = self.word_index(w)
            if index is None:
                index = self.word_id.get(unk_class(w), self.word_id[UNK])
            ids.append(index)
        return ids


def tune_ext(train_sentences, val_sentences):
    results = []
    for k in KS:
        for alpha in ALPHAS:
            scores = evaluate(ExtTagger(train_ext(train_sentences, k, alpha)), val_sentences)
            results.append({"k": k, "alpha": alpha, **scores})
            print(f"k={k} alpha={alpha:<5} val accuracy={scores['accuracy']:.4f}  "
                  f"known={scores['known_accuracy']:.4f}  unknown={scores['unknown_accuracy']:.4f}")
    return max(results, key=lambda r: r["accuracy"]), results


def predict(tagger, sentences, baseline_tags, baseline_default):
    rows = []
    for sent_id, sentence in enumerate(sentences, 1):
        words = [w for w, _ in sentence]
        for (word, gold), (_, pred, unknown) in zip(sentence, tagger.tag(words)):
            base = baseline_default if unknown else baseline_tags[word]
            rows.append((sent_id, word, gold, pred, base, int(unknown)))
    return rows


def score(rows, index):
    """Accuracy, known and unknown accuracy, macro and weighted F1 of column `index`."""
    gold = [r[2] for r in rows]
    pred = [r[index] for r in rows]
    unknown = np.array([r[5] for r in rows], dtype=bool)
    labels = sorted(set(gold) | set(pred))
    s = summarise(gold, pred, labels)
    hit = np.array([g == p for g, p in zip(gold, pred)])
    return {"accuracy": s["accuracy"], "known": hit[~unknown].mean(), "unknown": hit[unknown].mean(),
            "macro_f1": s["macro_f1"], "weighted_f1": s["weighted_f1"], "labels": labels,
            "per_tag": s["per_tag"], "gold": gold, "pred": pred}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_sentences = read_split(TRAIN_FILE)
    val_sentences = read_split(VAL_FILE)

    best, grid = tune_ext(train_sentences, val_sentences)
    print(f"\nBest on validation: k={best['k']}, alpha={best['alpha']} (accuracy {best['accuracy']:.4f})")
    with open(OUT_DIR / "validation_grid.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(grid[0]))
        writer.writeheader()
        writer.writerows(grid)

    final = train_ext(train_sentences, best["k"], best["alpha"])
    save_model(final, EXT_DIR)
    n_classes = sum(w.startswith("<UNK:") for w in final["words"])
    print(f"Saved extension model to {EXT_DIR} ({n_classes} unknown-word classes in the vocabulary)")

    # ---- test set, scored once, next to the required model and the baseline ----
    plain = load_model()
    base_tags, base_default = build_baseline(train_sentences, {w for w in plain["words"] if w != UNK})
    test = read_split(TEST_FILE)
    rows_ext = predict(ExtTagger(final), test, base_tags, base_default)
    rows_plain = predict(Tagger(plain), test, base_tags, base_default)

    systems = (("HMM + Viterbi (required model)", score(rows_plain, 3)),
               ("HMM + Viterbi + unknown-word classes (extension)", score(rows_ext, 3)),
               ("Most-frequent-tag baseline", score(rows_plain, 4)))
    with open(OUT_DIR / "results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["system", "accuracy", "known_accuracy", "unknown_accuracy", "macro_f1", "weighted_f1"])
        for name, s in systems:
            writer.writerow([name, f"{s['accuracy']:.4f}", f"{s['known']:.4f}", f"{s['unknown']:.4f}",
                             f"{s['macro_f1']:.4f}", f"{s['weighted_f1']:.4f}"])

    with open(OUT_DIR / "test_predictions.tsv", "w", encoding="utf-8") as f:
        f.write("sentence_id\tword\tgold\thmm_ext\tunknown\n")
        for r in rows_ext:
            f.write(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]}\t{r[5]}\n")

    ext = systems[1][1]
    p, r, f1, support = ext["per_tag"]
    with open(OUT_DIR / "per_tag_metrics.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tag", "precision", "recall", "f1", "support"])
        for i, tag in enumerate(ext["labels"]):
            writer.writerow([tag, f"{p[i]:.4f}", f"{r[i]:.4f}", f"{f1[i]:.4f}", int(support[i])])

    counts = confusion_matrix(ext["gold"], ext["pred"], labels=ext["labels"])
    pairs = Counter({(ext["labels"][i], ext["labels"][j]): int(counts[i, j])
                     for i in range(len(ext["labels"])) for j in range(len(ext["labels"]))
                     if i != j and counts[i, j] > 0})
    with open(OUT_DIR / "top_confusions.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["gold", "predicted", "count"])
        for (g, q), c in pairs.most_common(15):
            writer.writerow([g, q, c])

    print(f"\nTest set ({len(test)} sentences), settings fixed on validation")
    print(f"{'System':52s} {'Acc':>7s} {'Known':>7s} {'Unk':>7s} {'MacroF1':>8s} {'WtdF1':>7s}")
    for name, s in systems:
        print(f"{name:52s} {s['accuracy']:7.4f} {s['known']:7.4f} {s['unknown']:7.4f} "
              f"{s['macro_f1']:8.4f} {s['weighted_f1']:7.4f}")
    print("Five most frequent confusions of the extension (gold -> predicted):")
    for (g, q), c in pairs.most_common(5):
        print(f"  {g:6s} -> {q:6s} {c}")
    print(f"Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
