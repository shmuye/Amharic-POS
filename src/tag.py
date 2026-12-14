"""Task 4: command-line POS tagger. Loads saved parameters; no retraining.

Usage:
  python3 src/tag.py "ዞኑ ልዩ ነው።"            tag one sentence
  python3 src/tag.py --file sentences.txt      tag a file, one sentence per line
  python3 src/tag.py                           interactive: type a sentence, Enter to tag,
                                               empty line or Ctrl-D to quit
  python3 src/tag.py --ext "..."               use the optional unknown-word-class model
                                               (models/ext/, built by src/extension.py)
Words not in the training vocabulary are mapped to <UNK> and marked.
(Traditional spellings such as ሥራ are first tried in WIC's spelling, ስራ.)
"""
import argparse
import sys

from tokenizer import split_sentences
from viterbi import Tagger


def show(tagger, text):
    """Tag every sentence in the text; each sentence is decoded separately."""
    for words in split_sentences(text):
        width = max(len(w) for w in words)
        for word, tag, unknown in tagger.tag(words):
            mark = "   <UNK>" if unknown else ""
            print(f"  {word.ljust(width)}  {tag}{mark}")
        print()


def main():
    parser = argparse.ArgumentParser(description="Amharic HMM POS tagger")
    parser.add_argument("sentence", nargs="*", help="sentence(s) to tag")
    parser.add_argument("--file", help="text file with one sentence per line")
    parser.add_argument("--ext", action="store_true",
                        help="use the extension model with unknown-word classes (models/ext/)")
    args = parser.parse_args()

    if args.ext:
        from extension import EXT_DIR, ExtTagger
        from train import load_model
        tagger = ExtTagger(load_model(EXT_DIR), fold=True)
    else:
        tagger = Tagger(fold=True)

    if args.file:
        with open(args.file, encoding="utf-8") as f:
            for line in f:
                print(line.strip())
                show(tagger, line)
    elif args.sentence:
        for text in args.sentence:
            print(text)
            show(tagger, text)
    else:
        print("Amharic POS tagger. Type a sentence and press Enter (empty line to quit).")
        while True:
            try:
                text = input("> ")
            except EOFError:
                break
            if not text.strip():
                break
            show(tagger, text)


if __name__ == "__main__":
    sys.exit(main())