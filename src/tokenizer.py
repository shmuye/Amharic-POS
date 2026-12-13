"""Tokenisation for raw Amharic text.

WIC is already tokenised: words are separated by spaces and punctuation marks are
separate PUNC tokens. This tokenizer reproduces that convention for new text:
split on whitespace, then split punctuation off the edges of each chunk.
Punctuation inside a chunk (for example the dot in 8.5625) stays in place.

Check against validation data:  python3 src/tokenizer.py
"""
from preprocess import clean_word

EDGE_PUNCT = set("።፣፤፧፡፥፦፨!?,;:\"'()[]{}«»“”‘’<>/-.…*")
ALWAYS_SEPARATE = "።፧፣፤!?"


def _build_fold_map():
    """Map the extra letter families of traditional spelling onto the forms WIC uses.

    ሐ ኀ -> ሀ,  ሠ -> ሰ,  ዐ -> አ,  ፀ -> ጸ  (same vowel order), and ዓ -> አ because
    WIC writes ዓመት as አመት and ዓ.ም as አ.ም.
    """
    mapping = {}
    for canonical, variants in ((0x1200, (0x1210, 0x1280)), (0x1230, (0x1220,)),
                                (0x12A0, (0x12D0,)), (0x1338, (0x1340,))):
        for variant in variants:
            for i in range(8):
                mapping[chr(variant + i)] = chr(canonical + i)
    mapping["ዓ"] = "አ"
    return str.maketrans(mapping)


_FOLD = _build_fold_map()


def fold_variants(word):
    return word.translate(_FOLD)


def normalise(text):
    """GPAC marks a sentence end with two Ethiopic colons; WIC uses the full stop ።."""
    return text.replace("፡፡", "።")


def tokenize(text):
    text = normalise(text)
    for mark in ALWAYS_SEPARATE:          # these are never part of a word
        text = text.replace(mark, f" {mark} ")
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