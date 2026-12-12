"""Tokenisation for raw Amharic text.

WIC is already tokenised: words are separated by spaces and punctuation marks are
separate PUNC tokens. This tokenizer reproduces that convention for new text:
split on whitespace, then split punctuation off the edges of each chunk.
Punctuation inside a chunk (for example the dot in 8.5625) stays in place.

Check against validation data:  python3 src/tokenizer.py
"""
from preprocess import clean_word

EDGE_PUNCT = set("።፣፤፧፡፥፦፨!?,;:\"'()[]{}«»“”‘’<>/-.…*")


def tokenize(text):
    tokens = []
    for chunk in text.split():
        chunk = clean_word(chunk)
        leading, trailing = [], []
        while chunk and chunk[0] in EDGE_PUNCT:
            leading.append(chunk[0])
            chunk = chunk[1:]
        while chunk and chunk[-1] in EDGE_PUNCT:
            trailing.append(chunk[-1])
            chunk = chunk[:-1]
        tokens.extend(leading)
        if chunk:
            tokens.append(chunk)
        tokens.extend(reversed(trailing))
    return tokens


def split_sentences(text):
    """Split running text into sentences after ። ፧ ! or ? (used for GPAC)."""
    sentences, current = [], []
    for token in tokenize(text):
        current.append(token)
        if token in {"።", "፧", "!", "?"}:
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)
    return sentences


if __name__ == "__main__":
    from preprocess import read_split
    from train import ROOT

    sentences = read_split(ROOT / "data" / "processed" / "val.tsv")
    mismatches = []
    for sentence in sentences:
        words = [w for w, _ in sentence]
        if tokenize(" ".join(words)) != words:
            mismatches.append(words)
    print(f"Validation sentences re-tokenised identically: "
          f"{len(sentences) - len(mismatches)} / {len(sentences)}")
    for words in mismatches[:5]:
        print("  original :", " | ".join(words))
        print("  tokenised:", " | ".join(tokenize(" ".join(words))))