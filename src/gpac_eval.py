"""Task 6 (evaluation): annotator agreement, gold sample, and tagger accuracy on it.

Two-stage workflow:
  1. python3 src/gpac_eval.py   compares annotator_A.tsv and annotator_B.tsv, reports
     agreement and, if they differ, writes disagreements.tsv. Fill its final_tag column
     together, then run the script again.
  2. python3 src/gpac_eval.py   builds the gold sample (agreed tags + final_tag for the
     disagreements), tags the same sentences with the model and scores it.
"""
import csv
import argparse
import re
from collections import OrderedDict
from pathlib import Path

from sklearn.metrics import (accuracy_score, cohen_kappa_score,
                             precision_recall_fscore_support)

from tokenizer import EDGE_PUNCT
from train import ROOT, load_model
from viterbi import Tagger

MANUAL_DIR = ROOT / "outputs" / "gpac" / "manual"


def read_annotation(path):
    """Rows of (sentence_id, word, tag), tolerant of mixed TSV/space formatting."""
    rows = []
    tag_suffix = re.compile(r"^(.*?)\s+([A-Z][A-Z0-9]*)\s*$")
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        next(reader)
        for raw in reader:
            if not raw:
                continue

            row = raw + [""] * (3 - len(raw))
            sid = row[0].strip()
            word = row[1].strip()
            tag = row[2].strip()

            # Handle malformed rows such as "35  በፍቅሩ             NP".
            if len(raw) < 3 and " " in sid:
                parts = sid.split(None, 1)
                sid = parts[0]
                if len(parts) > 1:
                    word = (parts[1] + " " + word).strip()

            # Handle rows where tag follows the word in column 2.
            if not tag:
                match = tag_suffix.match(word)
                if match:
                    word = match.group(1).strip()
                    tag = match.group(2).strip()

            rows.append((sid, word, tag))
    return rows


def validate(rows, name, tags):
    blank = [i + 2 for i, r in enumerate(rows) if not r[2]]
    invalid = [(i + 2, r[2]) for i, r in enumerate(rows) if r[2] and r[2] not in tags]
    if blank:
        raise SystemExit(f"{name}: {len(blank)} rows have no tag (file lines {blank[:10]} ...)")
    if invalid:
        raise SystemExit(f"{name}: tags not in the WIC tagset: {invalid[:10]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--single", action="store_true",
                        help="use annotator_A.tsv as the gold annotation without annotator B")
    args = parser.parse_args()

    model = load_model()
    tagset = set(model["tags"])
    a = read_annotation(MANUAL_DIR / "annotator_A.tsv")
    validate(a, "annotator_A.tsv", tagset)

    if args.single:
        print(f"Annotated tokens: {len(a)} in {len({r[0] for r in a})} sentences")
        gold = [r[2] for r in a]
    else:
        b = read_annotation(MANUAL_DIR / "annotator_B.tsv")
        validate(b, "annotator_B.tsv", tagset)
        if [r[:2] for r in a] != [r[:2] for r in b]:
            raise SystemExit("The two files do not contain the same sentence ids and words.")

        tags_a, tags_b = [r[2] for r in a], [r[2] for r in b]
        content = [i for i, r in enumerate(a) if r[1] not in EDGE_PUNCT]
        agree_all = sum(x == y for x, y in zip(tags_a, tags_b)) / len(a)
        agree_words = sum(tags_a[i] == tags_b[i] for i in content) / len(content)
        kappa = cohen_kappa_score([tags_a[i] for i in content],
                                  [tags_b[i] for i in content])
        print(f"Annotated tokens: {len(a)} in {len({r[0] for r in a})} sentences "
              f"({len(content)} non-punctuation)")
        print(f"Annotator agreement: {100 * agree_all:.1f}% of all tokens, "
              f"{100 * agree_words:.1f}% of non-punctuation tokens, "
              f"Cohen's kappa (non-punctuation) = {kappa:.3f}")

        # ---- adjudication ----
        different = [i for i in range(len(a)) if tags_a[i] != tags_b[i]]
        path = MANUAL_DIR / "disagreements.tsv"
        final = {}
        if different and not path.exists():
            with open(path, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\")
                w.writerow(["row", "sentence_id", "word", "tag_A", "tag_B", "final_tag"])
                for i in different:
                    w.writerow([i, a[i][0], a[i][1], tags_a[i], tags_b[i], ""])
            raise SystemExit(f"\n{len(different)} disagreements written to {path}.\n"
                             "Discuss them, fill the final_tag column, then run this script again.")
        if different:
            with open(path, encoding="utf-8", newline="") as f:
                reader = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
                next(reader)
                for row in reader:
                    if row:
                        final[int(row[0])] = row[5].strip() if len(row) > 5 else ""
            missing = [i for i in different if final.get(i, "") not in tagset]
            if missing:
                raise SystemExit(f"{len(missing)} disagreements still have no valid final_tag "
                                 f"(rows {missing[:10]} ...). Fill them and run again.")
            gold = [tags_a[i] if tags_a[i] == tags_b[i] else final[i]
                    for i in range(len(a))]
            print(f"Disagreements resolved by discussion: {len(different)}")

        if 'gold' not in locals():
            gold = [tags_a[i] if tags_a[i] == tags_b[i] else final[i]
                    for i in range(len(a))]
            print(f"Disagreements resolved by discussion: {len(different)}")

    with open(MANUAL_DIR / "gold.tsv", "w", encoding="utf-8") as f:
        f.write("sentence_id\tword\tgold_tag\n")
        for (sid, word, _), tag in zip(a, gold):
            f.write(f"{sid}\t{word}\t{tag}\n")

    # ---- score the tagger on the gold sample ----
    sentences = OrderedDict()
    for (sid, word, _), tag in zip(a, gold):
        sentences.setdefault(sid, []).append((word, tag))
    tagger = Tagger(model, fold=True)
    words, gold_tags, pred_tags, unknown = [], [], [], []
    with open(MANUAL_DIR / "manual_eval_predictions.tsv", "w", encoding="utf-8") as f:
        f.write("sentence_id\tword\tgold\tpredicted\tunknown\tcorrect\n")
        for sid, pairs in sentences.items():
            for (word, g), (_, p, u) in zip(pairs, tagger.tag([w for w, _ in pairs])):
                f.write(f"{sid}\t{word}\t{g}\t{p}\t{int(u)}\t{int(g == p)}\n")
                words.append(word)
                gold_tags.append(g)
                pred_tags.append(p)
                unknown.append(u)

    keep = [i for i, w in enumerate(words) if w not in EDGE_PUNCT]
    labels = sorted(set(gold_tags) | set(pred_tags))
    macro = precision_recall_fscore_support(gold_tags, pred_tags, labels=labels,
                                            average="macro", zero_division=0)[2]
    known_idx = [i for i in range(len(words)) if not unknown[i]]
    unk_idx = [i for i in range(len(words)) if unknown[i]]

    def acc(indices):
        return accuracy_score([gold_tags[i] for i in indices],
                              [pred_tags[i] for i in indices]) if indices else float("nan")

    results = {
        "sentences": len(sentences), "tokens": len(words),
        "accuracy": accuracy_score(gold_tags, pred_tags),
        "accuracy_without_punctuation": acc(keep),
        "known_word_accuracy": acc(known_idx), "unknown_word_accuracy": acc(unk_idx),
        "unknown_tokens": len(unk_idx), "macro_f1": macro,
    }
    with open(MANUAL_DIR / "manual_eval_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for key, value in results.items():
            w.writerow([key, f"{value:.4f}" if isinstance(value, float) else value])

    print(f"\nTagger on the manual GPAC sample ({len(sentences)} sentences, {len(words)} tokens)")
    print(f"  Accuracy: {results['accuracy']:.4f}   without punctuation: "
          f"{results['accuracy_without_punctuation']:.4f}")
    print(f"  Known words: {results['known_word_accuracy']:.4f}   "
          f"unknown words ({len(unk_idx)} tokens): {results['unknown_word_accuracy']:.4f}")
    print(f"  Macro F1 over {len(labels)} tags: {macro:.4f}")
    print(f"  Wrong tokens: {sum(g != p for g, p in zip(gold_tags, pred_tags))} "
          f"(listed in manual_eval_predictions.tsv)")
    print(f"Saved to {MANUAL_DIR}")


if __name__ == "__main__":
    main()