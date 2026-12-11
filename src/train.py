"""Task 2: estimate pi, A and B from the training set with add-alpha smoothing."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from preprocess import read_split

ROOT = Path(__file__).resolve().parent.parent
TRAIN_FILE = ROOT / "data" / "processed" / "train.tsv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "outputs" / "parameters"
UNK = "<UNK>"


def count(sentences, k):
    """Count sentence starts, tag transitions and emissions.

    Words seen k times or fewer are counted as <UNK>.
    """
    freq = Counter(w for s in sentences for w, _ in s)
    words = sorted(w for w, c in freq.items() if c > k) + [UNK]
    tags = sorted({t for s in sentences for _, t in s})
    word_id = {w: i for i, w in enumerate(words)}
    tag_id = {t: i for i, t in enumerate(tags)}

    start = np.zeros(len(tags))
    trans = np.zeros((len(tags), len(tags)))   # trans[previous, current]
    emit = np.zeros((len(tags), len(words)))   # emit[tag, word]

    for sentence in sentences:
        start[tag_id[sentence[0][1]]] += 1
        previous = None                        # reset at every sentence
        for word, tag in sentence:
            t = tag_id[tag]
            emit[t, word_id.get(word, word_id[UNK])] += 1
            if previous is not None:
                trans[previous, t] += 1
            previous = t
    return tags, words, start, trans, emit


def smooth(counts, alpha):
    """Add-alpha smoothing along the last axis.

    For emissions the number of columns is |V| + 1, because <UNK> is a column.
    """
    total = counts.sum(axis=-1, keepdims=True)
    return (counts + alpha) / (total + alpha * counts.shape[-1])


def train(sentences, k, alpha):
    tags, words, start, trans, emit = count(sentences, k)
    return {
        "tags": tags, "words": words, "k": k, "alpha": alpha,
        "pi": smooth(start, alpha),
        "A": smooth(trans, alpha),
        "B": smooth(emit, alpha),
    }


def save_model(model, directory=MODEL_DIR):
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / "hmm.npz",
                        pi=model["pi"], A=model["A"], B=model["B"])
    meta = {key: model[key] for key in ("tags", "words", "k", "alpha")}
    with open(directory / "vocab.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)


def load_model(directory=MODEL_DIR):
    with open(directory / "vocab.json", encoding="utf-8") as f:
        model = json.load(f)
    with np.load(directory / "hmm.npz") as arrays:
        model.update({name: arrays[name] for name in ("pi", "A", "B")})
    return model


def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def export_tables(model, top_n=10):
    """Write the report tables and the transition heatmap."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    tags, words = model["tags"], model["words"]
    pi, A, B = model["pi"], model["A"], model["B"]

    write_csv(REPORT_DIR / "pi.csv", ["tag", "probability"],
              [[t, f"{p:.6f}"] for t, p in sorted(zip(tags, pi), key=lambda x: -x[1])])
    write_csv(REPORT_DIR / "A.csv", ["previous\\current"] + tags,
              [[t] + [f"{p:.6f}" for p in row] for t, row in zip(tags, A)])
    write_csv(REPORT_DIR / "B_top_words.csv", ["tag", "rank", "word", "probability"],
              [[t, rank, words[j], f"{B[i, j]:.6f}"]
               for i, t in enumerate(tags)
               for rank, j in enumerate(np.argsort(-B[i], kind="stable")[:top_n], 1)])

    fig, ax = plt.subplots(figsize=(11, 9))
    image = ax.imshow(A, cmap="Blues")
    ax.set_xticks(range(len(tags)), tags, rotation=90)
    ax.set_yticks(range(len(tags)), tags)
    ax.set_xlabel("Current tag")
    ax.set_ylabel("Previous tag")
    ax.set_title(f"Transition probabilities (alpha={model['alpha']}, k={model['k']})")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "A_heatmap.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train the HMM POS tagger.")
    parser.add_argument("--k", type=int, default=1, help="rare-word threshold")
    parser.add_argument("--alpha", type=float, default=0.1, help="smoothing value")
    args = parser.parse_args()

    sentences = read_split(TRAIN_FILE)
    model = train(sentences, args.k, args.alpha)
    save_model(model)
    export_tables(model)

    tags = model["tags"]
    print(f"Sentences: {len(sentences)}  Tags: {len(tags)}  "
          f"Vocabulary |V|: {len(model['words']) - 1} (+ {UNK})  "
          f"k={args.k}  alpha={args.alpha}")
    print(f"B shape: {model['B'].shape}")
    print(f"pi sum: {model['pi'].sum():.6f}")
    for name in ("A", "B"):
        sums = model[name].sum(axis=1)
        print(f"{name} row sums: min {sums.min():.6f}, max {sums.max():.6f}")
    print("Most likely first tags:")
    for i in np.argsort(-model["pi"])[:5]:
        print(f"  {tags[i]:6s} {model['pi'][i]:.4f}")


if __name__ == "__main__":
    main()