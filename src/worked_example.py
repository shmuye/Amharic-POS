"""Task 3 deliverables: worked Viterbi example, underflow demo, tagged sentences.

Run:  python3 src/worked_example.py
      python3 src/worked_example.py --sentence "w1 w2 w3 w4"   (your own 3-4 words)
Everything printed is also saved in outputs/viterbi/.
"""
import argparse
import csv
import math

import numpy as np

from preprocess import read_split
from tokenizer import EDGE_PUNCT
from train import ROOT, UNK, load_model
from viterbi import Tagger, viterbi

OUT_DIR = ROOT / "outputs" / "viterbi"
VAL_FILE = ROOT / "data" / "processed" / "val.tsv"
TOP = 4          # tags shown per position in the printed tables
lines = []


def emit(text=""):
    print(text)
    lines.append(text)


def viterbi_plain(obs, pi, A, B):
    """Independent check: plain Python loops and math.log, no NumPy tricks."""
    T = len(pi)
    V = [math.log(pi[t]) + math.log(B[t][obs[0]]) for t in range(T)]
    back = []
    for o in obs[1:]:
        new_V, pointers = [], []
        for t in range(T):
            best_prev, best = 0, -math.inf
            for prev in range(T):
                score = V[prev] + math.log(A[prev][t])
                if score > best:                  # strict: lowest index wins ties
                    best_prev, best = prev, score
            new_V.append(best + math.log(B[t][o]))
            pointers.append(best_prev)
        V = new_V
        back.append(pointers)
    last = max(range(T), key=lambda t: (V[t], -t))
    path = [last]
    for pointers in reversed(back):
        path.append(pointers[path[-1]])
    return path[::-1], V[last]


def row(*cells, widths):
    return "  ".join(str(c).rjust(w) for c, w in zip(cells, widths))


def worked_example(model, tagger, words):
    tags, T = tagger.tags, len(tagger.tags)
    obs = tagger.encode(words)
    n = len(words)
    path, best, V, bp = viterbi(obs, tagger.log_pi, tagger.log_A, tagger.log_B)

    plain_path, plain_best = viterbi_plain(obs, model["pi"], model["A"], model["B"])
    assert plain_path == path and abs(plain_best - best) < 1e-9, "implementations disagree"

    # Tags shown per position: the top TOP at each position, plus every
    # predecessor those tags point back to, so each table is self-contained.
    shown = [None] * n
    shown[n - 1] = set(np.argsort(-V[n - 1], kind="stable")[:TOP]) | {path[n - 1]}
    for i in range(n - 1, 0, -1):
        needed = {int(bp[i, t]) for t in shown[i]}
        shown[i - 1] = set(np.argsort(-V[i - 1], kind="stable")[:TOP]) | needed | {path[i - 1]}
    shown = [sorted(int(t) for t in s) for s in shown]

    emit("=" * 72)
    emit("WORKED EXAMPLE")
    emit("=" * 72)
    emit("Sentence: " + " ".join(words))
    for i, w in enumerate(words, 1):
        emit(f"  w{i} = {w}   ({'<UNK>' if tagger.is_unknown(w) else 'known'})")
    emit("Only the best tags at each position are printed. The max in every step")
    emit(f"is taken over all {T} tags; all candidates are saved in recursion_candidates.csv.")

    emit("\n1. Initial probabilities used: V_1(t) = log pi(t) + log B(t, w_1)")
    widths = (6, 10, 10, 10, 10)
    emit(row("tag", "pi(t)", "log pi", "log B", "V_1(t)", widths=widths))
    for t in shown[0]:
        emit(row(tags[t], f"{model['pi'][t]:.6f}", f"{tagger.log_pi[t]:.3f}",
                 f"{tagger.log_B[t, obs[0]]:.3f}", f"{V[0, t]:.3f}", widths=widths))

    emit("\n2. Emission values B(t, w_i) used")
    widths = (4, 6, 12, 10)
    emit(row("pos", "tag", "B(t,w_i)", "log B", widths=widths))
    for i in range(n):
        for t in shown[i]:
            emit(row(i + 1, tags[t], f"{model['B'][t, obs[i]]:.3e}",
                     f"{tagger.log_B[t, obs[i]]:.3f}", widths=widths))

    emit("\n3. Recursion: V_i(t) = V_{i-1}(t') + log A(t'->t) + log B(t, w_i), t' = best predecessor")
    widths = (4, 6, 6, 12, 10, 10, 10, 10)
    emit(row("pos", "tag", "t'", "A(t'->t)", "V_{i-1}(t')", "log A", "log B", "V_i(t)",
             widths=widths))
    for i in range(1, n):
        for t in shown[i]:
            prev = int(bp[i, t])
            emit(row(i + 1, tags[t], tags[prev], f"{model['A'][prev, t]:.3e}",
                     f"{V[i - 1, prev]:.3f}", f"{tagger.log_A[prev, t]:.3f}",
                     f"{tagger.log_B[t, obs[i]]:.3f}", f"{V[i, t]:.3f}", widths=widths))

    emit("\n4. V matrix (best scores shown; '.' = not among the best at that position)")
    union = sorted({t for s in shown for t in s})
    widths = (6,) + (10,) * n
    emit(row("tag", *[f"V_{i + 1}" for i in range(n)], widths=widths))
    for t in union:
        emit(row(tags[t], *[f"{V[i, t]:.3f}" if t in shown[i] else "." for i in range(n)],
                 widths=widths))

    emit("\n5. Backpointer matrix bp_i(t)  (position 1 has none)")
    emit(row("tag", *[f"bp_{i + 1}" for i in range(1, n)], widths=(6,) + (8,) * (n - 1)))
    for t in union:
        emit(row(tags[t], *[tags[int(bp[i, t])] for i in range(1, n)],
                 widths=(6,) + (8,) * (n - 1)))

    emit(f"\n6. Termination: t_n* = argmax_t V_n(t) = {tags[path[-1]]}  (V_n = {best:.3f})")
    emit("\n7. Backtracking: t_{i-1}* = bp_i(t_i*)")
    emit(f"  t_{n}* = {tags[path[-1]]}")
    for i in range(n - 1, 0, -1):
        emit(f"  t_{i}* = bp_{i + 1}({tags[path[i]]}) = {tags[path[i - 1]]}")

    emit("\n8. Output tag sequence")
    emit("  " + "  ".join(f"{w}/{tags[t]}" for w, t in zip(words, path)))
    emit(f"\nCheck: the plain-Python implementation gives the same path and score "
         f"({plain_best:.6f}).")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "V.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag"] + [f"V_{i + 1}" for i in range(n)])
        for t in range(T):
            w.writerow([tags[t]] + [f"{V[i, t]:.6f}" for i in range(n)])
    with open(OUT_DIR / "backpointers.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag"] + [f"bp_{i + 1}" for i in range(1, n)])
        for t in range(T):
            w.writerow([tags[t]] + [tags[int(bp[i, t])] for i in range(1, n)])
    with open(OUT_DIR / "recursion_candidates.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pos", "tag", "previous_tag", "V_prev_plus_logA"])
        for i in range(1, n):
            for t in range(T):
                for prev in range(T):
                    w.writerow([i + 1, tags[t], tags[prev],
                                f"{V[i - 1, prev] + tagger.log_A[prev, t]:.6f}"])


def underflow_demo(model, tagger, tokens, lengths=(10, 20, 40, 80, 160, 320)):
    emit("\n" + "=" * 72)
    emit("UNDERFLOW DEMONSTRATION (first n tokens of consecutive validation sentences)")
    emit("=" * 72)
    widths = (6, 16, 14, 14)
    emit(row("n", "raw product", "log score", "exp(log score)", widths=widths))
    for n in lengths:
        if n > len(tokens):
            break
        obs = tagger.encode(tokens[:n])
        path, best, _, _ = viterbi(obs, tagger.log_pi, tagger.log_A, tagger.log_B)
        raw = float(model["pi"][path[0]]) * float(model["B"][path[0], obs[0]])
        for i in range(1, n):
            raw *= float(model["A"][path[i - 1], path[i]]) * float(model["B"][path[i], obs[i]])
        emit(row(n, f"{raw:.3e}", f"{best:.2f}", f"{math.exp(best):.3e}", widths=widths))
    emit("Where the raw product shows 0.0 it has underflowed: every path would look equally")
    emit("impossible. The log score stays finite and usable at any length.")


def tagging_demo(tagger, sentences):
    emit("\n" + "=" * 72)
    emit("TAGGED SENTENCES (validation set; one contains an unknown word)")
    emit("=" * 72)
    first_unknown = next((s for s in sentences
                          if len(s) <= 15 and any(tagger.is_unknown(w) for w, _ in s)), None)
    chosen = [s for s in sentences[1:3]] + ([first_unknown] if first_unknown else [])
    for number, sentence in enumerate(chosen, 1):
        emit(f"\nSentence {number}:")
        words = [w for w, _ in sentence]
        for (word, gold), (_, pred, unk) in zip(sentence, tagger.tag(words)):
            flag = "  [UNK]" if unk else ""
            wrong = "" if gold == pred else "  <-- differs from gold"
            emit(f"  {word:16s} pred={pred:6s} gold={gold:6s}{flag}{wrong}")


def pick_sentence(tagger, sentences):
    """A 4-word (else 3-word) run of known, non-punctuation words from the validation set.

    Validation sentences are long, so no whole sentence has only 3-4 words. A run that starts a
    sentence is preferred, because pi is then the right start distribution.
    """
    for length in (4, 3):
        for start_only in (True, False):
            for s in sentences:
                words = [w for w, _ in s]
                for i in ([0] if start_only else range(len(words) - length + 1)):
                    window = words[i:i + length]
                    if len(window) == length and all(
                            w not in EDGE_PUNCT and not tagger.is_unknown(w) for w in window):
                        return window
    raise SystemExit("No suitable sentence found; pass one with --sentence")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sentence", help="3-4 space-separated words")
    args = parser.parse_args()

    model = load_model()
    tagger = Tagger(model)
    sentences = read_split(VAL_FILE)
    words = args.sentence.split() if args.sentence else pick_sentence(tagger, sentences)

    worked_example(model, tagger, words)
    tokens = [w for s in sentences for w, _ in s]
    underflow_demo(model, tagger, tokens)
    tagging_demo(tagger, sentences)

    with open(OUT_DIR / "worked_example.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()