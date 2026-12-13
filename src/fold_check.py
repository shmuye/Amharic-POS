"""Validation-only check: does folding traditional letters change WIC accuracy?"""
from preprocess import read_split
from train import ROOT, load_model
from tune import evaluate
from viterbi import Tagger

VAL_FILE = ROOT / "data" / "processed" / "val.tsv"


def main():
    model = load_model()
    sentences = read_split(VAL_FILE)
    for fold in (False, True):
        scores = evaluate(Tagger(model, fold=fold), sentences)
        print(f"fold={fold!s:5}  val accuracy={scores['accuracy']:.4f}  "
              f"known={scores['known_accuracy']:.4f}  unknown={scores['unknown_accuracy']:.4f}  "
              f"unknown share={scores['unknown_share']:.4f}")


if __name__ == "__main__":
    main()