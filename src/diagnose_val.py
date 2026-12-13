"""Validation-only diagnostic (the test set is not read).

Question: on KNOWN words, does the HMM beat the baseline when the sentence has no
unknown words, and lose to it when unknown words sit nearby?
"""
from evaluate import build_baseline
from preprocess import read_split
from train import ROOT, TRAIN_FILE, load_model
from viterbi import Tagger

VAL_FILE = ROOT / "data" / "processed" / "val.tsv"


def main():
    model = load_model()
    tagger = Tagger(model)
    baseline, _ = build_baseline(read_split(TRAIN_FILE),
                                 {w for w in model["words"] if w != "<UNK>"})

    stats = {False: [0, 0, 0, 0], True: [0, 0, 0, 0]}   # tokens, HMM hits, baseline hits, sentences
    for sentence in read_split(VAL_FILE):
        words = [w for w, _ in sentence]
        tagged = tagger.tag(words)
        has_unknown = any(unk for _, _, unk in tagged)
        stats[has_unknown][3] += 1
        for (word, gold), (_, pred, unk) in zip(sentence, tagged):
            if unk:
                continue
            stats[has_unknown][0] += 1
            stats[has_unknown][1] += pred == gold
            stats[has_unknown][2] += baseline[word] == gold

    print("Known-word accuracy on the validation set")
    print(f"{'Sentences':28s} {'#sent':>6s} {'#known tokens':>14s} {'HMM':>8s} {'Baseline':>9s}")
    for has_unknown, name in ((False, "no unknown words"), (True, "at least one unknown word")):
        n, hmm, base, sentences = stats[has_unknown]
        if n:
            print(f"{name:28s} {sentences:6d} {n:14d} {hmm / n:8.4f} {base / n:9.4f}")


if __name__ == "__main__":
    main()