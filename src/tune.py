"""Choose alpha and k on the VALIDATION set only, then train the final model.

The test set is never read here.
"""
import csv
import json
from pathlib import Path

from preprocess import read_split
from train import (ROOT, TRAIN_FILE, export_tables, save_model, train)
from viterbi import Tagger

VAL_FILE = ROOT / "data" / "processed" / "val.tsv"
OUT_DIR = ROOT / "outputs" / "tuning"
ALPHAS = [1, 0.1, 0.01]
KS = [1, 2]


def evaluate(tagger, sentences):
    """Token accuracy overall, on known words and on unknown words."""
    total = correct = known = known_correct = 0
    for sentence in sentences:
        words = [w for w, _ in sentence]
        for (_, gold), (word, pred, unknown) in zip(sentence, tagger.tag(words)):
            total += 1
            correct += pred == gold
            if not unknown:
                known += 1
                known_correct += pred == gold
    unknown_n, unknown_correct = total - known, correct - known_correct
    return {
        "accuracy": correct / total,
        "known_accuracy": known_correct / known if known else float("nan"),
        "unknown_accuracy": unknown_correct / unknown_n if unknown_n else float("nan"),
        "unknown_share": unknown_n / total,
    }


def main():
    train_sentences = read_split(TRAIN_FILE)
    val_sentences = read_split(VAL_FILE)

    results = []
    for k in KS:
        for alpha in ALPHAS:
            model = train(train_sentences, k, alpha)
            scores = evaluate(Tagger(model), val_sentences)
            results.append({"k": k, "alpha": alpha, **scores})
            print(f"k={k} alpha={alpha:<5} val accuracy={scores['accuracy']:.4f}  "
                  f"known={scores['known_accuracy']:.4f}  "
                  f"unknown={scores['unknown_accuracy']:.4f}  "
                  f"unknown share={scores['unknown_share']:.4f}")

    best = max(results, key=lambda r: r["accuracy"])   # first best wins a tie
    print(f"\nBest on validation: k={best['k']}, alpha={best['alpha']} "
          f"(accuracy {best['accuracy']:.4f})")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "validation_grid.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    with open(OUT_DIR / "best_params.json", "w") as f:
        json.dump({"k": best["k"], "alpha": best["alpha"]}, f)

    # Final model: training data only, with the settings chosen above.
    final = train(train_sentences, best["k"], best["alpha"])
    save_model(final)
    export_tables(final)
    print("Saved final model to models/ and tables to outputs/parameters/")


if __name__ == "__main__":
    main()