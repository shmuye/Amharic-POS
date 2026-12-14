"""Task 5: evaluate the saved HMM tagger and the baseline on the WIC TEST set.

Run this once, after all settings (alpha, k) have been fixed on validation data.
"""
import csv
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from preprocess import read_split
from train import ROOT, TRAIN_FILE, load_model
from viterbi import Tagger

TEST_FILE = ROOT / "data" / "processed" / "test.tsv"
OUT_DIR = ROOT / "outputs" / "evaluation"


def build_baseline(train_sentences, vocabulary):
    """Most frequent training tag for each known word; overall most frequent tag otherwise."""
    per_word, overall = defaultdict(Counter), Counter()
    for sentence in train_sentences:
        for word, tag in sentence:
            overall[tag] += 1
            if word in vocabulary:
                per_word[word][tag] += 1
    best = lambda counts: sorted(counts.items(), key=lambda x: (-x[1], x[0]))[0][0]
    return {w: best(c) for w, c in per_word.items()}, best(overall)


def summarise(gold, pred, labels):
    p, r, f1, support = precision_recall_fscore_support(
        gold, pred, labels=labels, average=None, zero_division=0)
    macro = precision_recall_fscore_support(
        gold, pred, labels=labels, average="macro", zero_division=0)[2]
    weighted = precision_recall_fscore_support(
        gold, pred, labels=labels, average="weighted", zero_division=0)[2]
    accuracy = float(np.mean([g == q for g, q in zip(gold, pred)]))
    return {"accuracy": accuracy, "macro_f1": macro, "weighted_f1": weighted,
            "per_tag": (p, r, f1, support)}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = load_model()
    tagger = Tagger(model)
    test = read_split(TEST_FILE)
    train = read_split(TRAIN_FILE)
    baseline_tags, baseline_default = build_baseline(
        train, {w for w in model["words"] if w != "<UNK>"})

    rows = []   # sentence id, word, gold, hmm, baseline, unknown flag
    for sent_id, sentence in enumerate(test, 1):
        words = [w for w, _ in sentence]
        for (word, gold), (_, pred, unknown) in zip(sentence, tagger.tag(words)):
            base = baseline_default if unknown else baseline_tags[word]
            rows.append((sent_id, word, gold, pred, base, int(unknown)))

    with open(OUT_DIR / "test_predictions.tsv", "w", encoding="utf-8") as f:
        f.write("sentence_id\tword\tgold\thmm\tbaseline\tunknown\n")
        for row in rows:
            f.write("\t".join(map(str, row)) + "\n")

    gold = [r[2] for r in rows]
    hmm = [r[3] for r in rows]
    base = [r[4] for r in rows]
    unknown = np.array([r[5] for r in rows], dtype=bool)
    labels = sorted(set(gold) | set(hmm))   # tags that occur in the test data or predictions

    hmm_scores = summarise(gold, hmm, labels)
    base_scores = summarise(gold, base, labels)
    hit = np.array([g == p for g, p in zip(gold, hmm)])
    base_hit = np.array([g == p for g, p in zip(gold, base)])

    def split_accuracy(hits):
        return hits[~unknown].mean(), hits[unknown].mean()

    known_h, unk_h = split_accuracy(hit)
    known_b, unk_b = split_accuracy(base_hit)

    # ---- results table ----
    with open(OUT_DIR / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "accuracy", "known_accuracy", "unknown_accuracy",
                    "macro_f1", "weighted_f1"])
        w.writerow(["HMM + Viterbi", f"{hmm_scores['accuracy']:.4f}", f"{known_h:.4f}",
                    f"{unk_h:.4f}", f"{hmm_scores['macro_f1']:.4f}",
                    f"{hmm_scores['weighted_f1']:.4f}"])
        w.writerow(["Most-frequent-tag baseline", f"{base_scores['accuracy']:.4f}",
                    f"{known_b:.4f}", f"{unk_b:.4f}", f"{base_scores['macro_f1']:.4f}",
                    f"{base_scores['weighted_f1']:.4f}"])

    # ---- per-tag table ----
    p, r, f1, support = hmm_scores["per_tag"]
    with open(OUT_DIR / "per_tag_metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", "precision", "recall", "f1", "support"])
        for i, tag in enumerate(labels):
            w.writerow([tag, f"{p[i]:.4f}", f"{r[i]:.4f}", f"{f1[i]:.4f}", int(support[i])])

    # ---- confusion matrix (rows = gold, normalised per row) ----
    counts = confusion_matrix(gold, hmm, labels=labels)
    normalised = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    with open(OUT_DIR / "confusion_matrix.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gold\\predicted"] + labels)
        for tag, row in zip(labels, normalised):
            w.writerow([tag] + [f"{v:.4f}" for v in row])

    fig, ax = plt.subplots(figsize=(12, 10))
    image = ax.imshow(normalised, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=90)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted tag")
    ax.set_ylabel("Gold tag")
    ax.set_title("Row-normalised confusion matrix (WIC test set)")
    for i in range(len(labels)):
        for j in range(len(labels)):
            if normalised[i, j] >= 0.10:
                ax.text(j, i, f"{normalised[i, j]:.2f}", ha="center", va="center",
                        fontsize=6, color="white" if normalised[i, j] > 0.5 else "black")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "confusion_matrix.png", dpi=200)
    plt.close(fig)

    confusions = Counter({(labels[i], labels[j]): int(counts[i, j])
                          for i in range(len(labels)) for j in range(len(labels))
                          if i != j and counts[i, j] > 0})
    with open(OUT_DIR / "top_confusions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gold", "predicted", "count"])
        for (g, q), c in confusions.most_common(15):
            w.writerow([g, q, c])

    # ---- printed summary ----
    n = len(rows)
    print(f"Test set: {len(test)} sentences, {n} tokens, "
          f"{int(unknown.sum())} unknown ({100 * unknown.mean():.1f}%)")
    print(f"Model settings: k={model['k']}, alpha={model['alpha']}\n")
    print(f"{'System':30s} {'Acc':>7s} {'Known':>7s} {'Unk':>7s} {'MacroF1':>8s} {'WtdF1':>7s}")
    for name, s, k_, u_ in (("HMM + Viterbi", hmm_scores, known_h, unk_h),
                            ("Most-frequent-tag baseline", base_scores, known_b, unk_b)):
        print(f"{name:30s} {s['accuracy']:7.4f} {k_:7.4f} {u_:7.4f} "
              f"{s['macro_f1']:8.4f} {s['weighted_f1']:7.4f}")

    order = np.argsort(-f1, kind="stable")
    print("\nPer-tag F1 (support in brackets)")
    print("  Best :", ", ".join(f"{labels[i]} {f1[i]:.2f} ({int(support[i])})" for i in order[:5]))
    print("  Worst:", ", ".join(f"{labels[i]} {f1[i]:.2f} ({int(support[i])})" for i in order[-5:]))
    print("\nFive most frequent confusions (gold -> predicted):")
    for (g, q), c in confusions.most_common(5):
        print(f"  {g:6s} -> {q:6s} {c}")
    print(f"\nSaved tables and plots to {OUT_DIR}")


if __name__ == "__main__":
    main()