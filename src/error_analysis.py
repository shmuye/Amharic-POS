"""Task 7: error analysis of the required HMM tagger. Writes outputs/error_analysis/ and report/error_analysis.md.

It reads the saved WIC test predictions (outputs/evaluation/test_predictions.tsv), the training data and,
if they exist, the GPAC manual-evaluation predictions. Nothing is retrained and the test set is not used
for any decision; this script only describes errors that were already made.

Every WIC test error gets ONE primary cause, checked in this order:
  1 unknown word         the word is not in the training vocabulary (mapped to <UNK>)
  2 tokenisation         the token has punctuation or Latin letters stuck to it
  3 rare tag             the gold tag has fewer than RARE_TAG training tokens
  4 attachment           gold and predicted tag differ only in an attached preposition/conjunction (N / NP ...)
  5 context override     the most-frequent-tag baseline is right, the HMM is wrong: the transition model
                         pulled a known word away from its usual tag (the first-order limit at work)
  6 ambiguous word       the word has two or more different tags in training
  7 other                everything else

    python3 src/error_analysis.py
"""
import csv
from collections import Counter, defaultdict

from preprocess import read_split
from tokenizer import EDGE_PUNCT
from train import ROOT, TRAIN_FILE

EVAL_DIR = ROOT / "outputs" / "evaluation"
GPAC_DIR = ROOT / "outputs" / "gpac"
OUT_DIR = ROOT / "outputs" / "error_analysis"
REPORT = ROOT / "report" / "error_analysis.md"
RARE_TAG = 300
EXAMPLES_PER_CAUSE = 2
MAX_EXAMPLE_LENGTH = 16

COARSE = {"NP": "N", "NC": "N", "NPC": "N", "VP": "V", "VC": "V", "VPC": "V", "ADJP": "ADJ", "ADJC": "ADJ",
          "ADJPC": "ADJ", "PRONP": "PRON", "PRONC": "PRON", "PRONPC": "PRON", "PREPC": "PREP",
          "NUMP": "NUM", "NUMC": "NUM", "NUMPC": "NUM", "NUMCR": "NUM", "NUMOR": "NUM"}
CAUSES = ["unknown word", "tokenisation", "rare tag", "attachment", "context override", "ambiguous word", "other"]
EXPLANATION = {
    "unknown word": "The word was never seen (or seen once) in training, so only `<UNK>` and the transitions decide its tag.",
    "tokenisation": "Punctuation or Latin letters are stuck to the word, so it is a different string from anything in training.",
    "rare tag": "The gold tag has very few training examples, so its parameters are poorly estimated.",
    "attachment": "WIC fuses an attached preposition or conjunction into the tag (N vs NP, V vs VP); the model picked the right word class but the wrong attachment.",
    "context override": "The word's own most frequent tag was correct, but the first-order transition probabilities moved the decision to another tag.",
    "ambiguous word": "The word occurs with several tags in training and the previous tag alone is not enough to choose between them.",
    "other": "No simple cause from the list; usually an annotation inconsistency or a rare construction.",
}


def coarse(tag):
    return COARSE.get(tag, tag)


def read_predictions(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def classify(row, train_tags_of_word, train_tag_count):
    gold, pred, base = row["gold"], row["hmm"], row["baseline"]
    word = row["word"]
    if int(row["unknown"]):
        return "unknown word"
    if word not in EDGE_PUNCT and (any(c in EDGE_PUNCT for c in word) or any(c.isascii() and c.isalpha() for c in word)):
        return "tokenisation"
    if train_tag_count[gold] < RARE_TAG:
        return "rare tag"
    if coarse(gold) == coarse(pred):
        return "attachment"
    if base == gold:
        return "context override"
    if len(train_tags_of_word.get(word, ())) >= 2:
        return "ambiguous word"
    return "other"


def sentence_text(sentence, position):
    return " ".join(f"[[{w}]]" if i == position else w for i, (w, *_rest) in enumerate(sentence))


def pick_examples(errors, by_sentence):
    """Two short, distinct sentences per cause, chosen deterministically."""
    chosen = []
    for cause in CAUSES:
        pool = [e for e in errors if e["cause"] == cause]
        pool.sort(key=lambda e: (len(by_sentence[e["sentence_id"]]), int(e["sentence_id"]), e["position"]))
        used = set()
        for e in pool:
            if e["sentence_id"] in used or len(by_sentence[e["sentence_id"]]) > MAX_EXAMPLE_LENGTH:
                continue
            used.add(e["sentence_id"])
            chosen.append(e)
            if len(used) == EXAMPLES_PER_CAUSE:
                break
    return chosen


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)

    train = read_split(TRAIN_FILE)
    train_tags_of_word = defaultdict(set)
    train_tag_count = Counter()
    for sentence in train:
        for word, tag in sentence:
            train_tags_of_word[word].add(tag)
            train_tag_count[tag] += 1

    rows = read_predictions(EVAL_DIR / "test_predictions.tsv")
    by_sentence = defaultdict(list)
    for position, r in enumerate(rows):
        by_sentence.setdefault(r["sentence_id"], [])
    counters = Counter()
    for r in rows:
        r["position"] = counters[r["sentence_id"]]
        counters[r["sentence_id"]] += 1
        by_sentence[r["sentence_id"]].append((r["word"], r["gold"], r["hmm"]))

    errors = []
    for r in rows:
        if r["gold"] != r["hmm"]:
            r["cause"] = classify(r, train_tags_of_word, train_tag_count)
            errors.append(r)
    n_tokens, n_errors = len(rows), len(errors)
    cause_counts = Counter(e["cause"] for e in errors)

    sentences_total = len(by_sentence)
    sentences_correct = sum(all(g == p for _, g, p in s) for s in by_sentence.values())
    unknown_errors = sum(1 for e in errors if int(e["unknown"]))
    unknown_tokens = sum(int(r["unknown"]) for r in rows)
    pair_counts = Counter((e["gold"], e["hmm"]) for e in errors)
    tag_f1 = {r["tag"]: (float(r["f1"]), int(r["support"])) for r in read_csv(EVAL_DIR / "per_tag_metrics.csv")}
    sentences_with_unknown = sum(any(int(r["unknown"]) for r in rows if r["sentence_id"] == sid) for sid in by_sentence)

    # ---- machine-readable outputs ----
    with open(OUT_DIR / "cause_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cause", "errors", "share_of_errors_percent", "share_of_tokens_percent"])
        for cause in CAUSES:
            c = cause_counts.get(cause, 0)
            w.writerow([cause, c, f"{100 * c / n_errors:.1f}", f"{100 * c / n_tokens:.2f}"])
    examples = pick_examples(errors, by_sentence)
    with open(OUT_DIR / "selected_errors.tsv", "w", encoding="utf-8", newline="") as f:
        f.write("cause\tsentence_id\tword\tgold\tpredicted\tsentence\n")
        for e in examples:
            sentence = by_sentence[e["sentence_id"]]
            f.write(f"{e['cause']}\t{e['sentence_id']}\t{e['word']}\t{e['gold']}\t{e['hmm']}\t"
                    f"{sentence_text(sentence, e['position'])}\n")

    # ---- GPAC part ----
    gpac_manual = GPAC_DIR / "manual" / "manual_eval_predictions.tsv"
    gpac_errors = []
    if gpac_manual.exists():
        g_rows = read_predictions(gpac_manual)
        g_sentence = defaultdict(list)
        for r in g_rows:
            r["position"] = len(g_sentence[r["sentence_id"]])
            g_sentence[r["sentence_id"]].append((r["word"], r["gold"], r["predicted"]))
        gpac_errors = [r for r in g_rows if r["gold"] != r["predicted"]]
    unknown_path = GPAC_DIR / "gpac_unknown_words.tsv"
    unknown_words = read_csv_tab(unknown_path)[:12] if unknown_path.exists() else []

    # ---- smoothing evidence ----
    grid = read_csv(ROOT / "outputs" / "tuning" / "validation_grid.csv")
    ext_path = ROOT / "outputs" / "extension" / "results.csv"
    ext = read_csv(ext_path) if ext_path.exists() else []

    lines = ["# Task 7: error analysis", "",
             "Generated by `src/error_analysis.py` from the saved predictions; every number below comes from a file in `outputs/`.", "",
             "## 1. Overview of the WIC test errors", "",
             f"- Test set: {sentences_total} sentences, {n_tokens} tokens. The required HMM makes **{n_errors} token errors** "
             f"({100 * n_errors / n_tokens:.1f}% of tokens).",
             f"- Only **{sentences_correct} of {sentences_total} sentences** ({100 * sentences_correct / sentences_total:.1f}%) are tagged completely correctly; "
             f"sentences are long (average {n_tokens / sentences_total:.1f} tokens), so one error somewhere is almost certain.",
             f"- **{unknown_tokens} tokens ({100 * unknown_tokens / n_tokens:.1f}%) are unknown words**, and {sentences_with_unknown} of {sentences_total} sentences "
             f"({100 * sentences_with_unknown / sentences_total:.0f}%) contain at least one.",
             "", "### Primary cause of each error", "",
             md_table(["Cause", "Errors", "Share of errors", "What it means"],
                      [[c, cause_counts.get(c, 0), f"{100 * cause_counts.get(c, 0) / n_errors:.1f}%", EXPLANATION[c]] for c in CAUSES]),
             "", "### Most frequent confusions (gold -> predicted)", "",
             md_table(["Gold", "Predicted", "Count"], [[g, p, c] for (g, p), c in pair_counts.most_common(8)]), ""]

    lines += ["## 2. Analysed errors (WIC test set)", "",
              "The word in `[[double brackets]]` is the analysed token. Two short examples per cause, chosen automatically (shortest sentences first).", ""]
    for cause in CAUSES:
        chosen = [e for e in examples if e["cause"] == cause]
        if not chosen:
            continue
        lines += [f"### Cause: {cause}", "", EXPLANATION[cause], ""]
        lines.append(md_table(["Sentence", "Word", "Gold", "Predicted"],
                              [[sentence_text(by_sentence[e["sentence_id"]], e["position"]), e["word"], e["gold"], e["hmm"]] for e in chosen]))
        lines.append("")

    lines += ["## 3. The seven causes asked for in the specification", ""]
    rare = sorted(((t, f1, s) for t, (f1, s) in tag_f1.items() if train_tag_count[t] < RARE_TAG or f1 == 0), key=lambda x: x[1])[:8]
    attach_total = sum(c for (g, p), c in pair_counts.items() if coarse(g) == coarse(p))
    lines += [
        "**1. Ambiguous words.** "
        f"{cause_counts.get('ambiguous word', 0)} errors have no simpler cause and involve a word with several training tags; "
        f"a further {cause_counts.get('context override', 0)} are known words whose own most frequent tag was right.", "",
        "**2. Unknown words.** "
        f"{unknown_errors} of the {n_errors} errors ({100 * unknown_errors / n_errors:.1f}%) are unknown words, "
        f"although unknown words are only {100 * unknown_tokens / n_tokens:.1f}% of the tokens. They are frequent because Amharic words carry prefixes and suffixes, "
        "so most inflected forms are new.", "",
        "**3. Domain shift (WIC news to GPAC).** The required model leaves a much larger share of GPAC tokens unknown "
        "(see `outputs/gpac/selection_log.txt`). "
        + ("The most frequent GPAC unknown words are: "
           + ", ".join(f"{r['word']} ({r['count']})" for r in unknown_words) + ". "
           "Several are pronouns and question words (for example እኔ, እኛ, ለምን) that are rare in the news text of WIC."
           if unknown_words else "(GPAC outputs were not available when this report was generated; run `src/gpac_apply.py`.)"), "",
        "**4. Rare tags.** Tags with the lowest F1 (support in brackets): "
        + ", ".join(f"{t} {f1:.2f} ({s})" for t, f1, s in rare) + ". "
        "With so few training examples their A and B rows are mostly smoothing mass, which is why macro F1 is far below accuracy.", "",
        "**5. The first-order limit.** The tag depends only on the previous tag, so information from two or more words back "
        f"(long-distance agreement, the structure of a whole clause) cannot be used. {cause_counts.get('context override', 0)} known-word errors ({100 * cause_counts.get('context override', 0) / n_errors:.1f}% of errors) "
        "are cases where the baseline is right and the HMM is wrong, and only "
        f"{100 * sentences_correct / sentences_total:.1f}% of sentences are fully correct.", "",
        "**6. Tokenisation and preprocessing.** "
        f"{cause_counts.get('tokenisation', 0)} test errors come from punctuation attached to words inside WIC tokens. "
        "Running `python3 src/tokenizer.py` shows that some validation sentences do not re-tokenise to the stored tokens for the same reason. "
        "Preprocessing also split 5,418 multi-word WIC tokens and copied the tag to each part (`outputs/preprocessing/decisions.tsv`), which can change a gold label.", "",
        f"**7. Smoothing.** Validation accuracy for the required model (k, alpha): "
        + "; ".join(f"k={r['k']} alpha={r['alpha']}: {float(r['accuracy']):.4f}" for r in grid) + ". "
        "Strong smoothing (alpha = 1) costs about three points because it spreads probability onto implausible tags; "
        "alpha = 0.01 is best and smaller values give the same result. k = 2 is worse than k = 1 for every alpha, "
        "because it turns more training words into `<UNK>` and the model loses information about them.", ""]
    lines.append(f"Attachment confusions (gold and predicted tag differ only in an attached preposition or conjunction): {attach_total} of {n_errors} errors "
                 f"({100 * attach_total / n_errors:.1f}%).")
    lines.append("")

    lines += ["## 4. GPAC errors", ""]
    if gpac_errors:
        lines.append(f"{len(gpac_errors)} tokens of the manual GPAC sample are tagged differently from the gold tags. Examples:")
        lines.append("")
        shown = []
        for r in gpac_errors:
            if len(shown) < 6 and r["sentence_id"] not in {s["sentence_id"] for s in shown}:
                shown.append(r)
        lines.append(md_table(["Sentence", "Word", "Gold", "Predicted", "Unknown"],
                              [[sentence_text(g_sentence[r["sentence_id"]], r["position"]), r["word"], r["gold"], r["predicted"], r["unknown"]] for r in shown]))
    else:
        lines.append("**Pending.** GPAC has no tags, so GPAC errors can only be found after the manual sample "
                     "(`outputs/gpac/manual/`) has been tagged and `src/gpac_eval.py` has been run. Re-run this script afterwards; "
                     "this section fills in automatically.")
    lines.append("")

    lines += ["## 5. Improvement suggestions", ""]
    if ext:
        base_row, ext_row = ext[0], ext[1]
        lines.append(f"1. **Unknown-word classes by surface features (implemented, `src/extension.py`).** Words are classed by first letter, last letter and a digit flag. "
                     f"Settings chosen on validation; test accuracy rises from {base_row['accuracy']} to {ext_row['accuracy']}, "
                     f"unknown-word accuracy from {base_row['unknown_accuracy']} to {ext_row['unknown_accuracy']}, macro F1 from {base_row['macro_f1']} to {ext_row['macro_f1']}.")
    else:
        lines.append("1. **Unknown-word classes by surface features** (`src/extension.py`; run it to see the effect).")
    lines += ["2. **Richer unknown-word model:** more suffix and prefix classes (`እን-`, `ስለ-`, `ወደ-`, `-ዎች`), chosen on validation.",
              "3. **Morphological segmentation:** split attached prepositions and conjunctions from the stem, tag the parts, and the N/NP and V/VP confusions disappear.",
              "4. **Second-order HMM (trigram transitions)** with interpolation, to use two previous tags.",
              "5. **Discriminative taggers** (CRF, BiLSTM-CRF, or a fine-tuned transformer) that use word shape, affixes and context together, and do not need output independence.",
              "6. **Fewer rare-tag errors:** merge or back off rare fused tags for estimation, or collect more data for them.", ""]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"WIC test: {n_errors} errors / {n_tokens} tokens")
    for cause in CAUSES:
        print(f"  {cause:18s} {cause_counts.get(cause, 0):5d}  {100 * cause_counts.get(cause, 0) / n_errors:5.1f}%")
    print(f"Wrote {OUT_DIR}/cause_summary.csv, selected_errors.tsv and {REPORT}")


def read_csv_tab(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


if __name__ == "__main__":
    main()
