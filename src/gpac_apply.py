"""Task 6 (application): sample GPAC sentences, tag them, save the predictions, and
prepare the blank files for the manual evaluation sample.

GPAC.txt is one 1 GB line, so it is never loaded whole. We read fixed-size chunks at
seeded random byte offsets, split them into sentences, and sample from those.

Run:  python3 src/gpac_apply.py
"""
import csv
import random
import re
from collections import Counter

from tokenizer import EDGE_PUNCT, split_sentences
from train import ROOT, load_model
from viterbi import Tagger

GPAC_FILE = ROOT / "data" / "raw" / "GPAC.txt"
OUT_DIR = ROOT / "outputs" / "gpac"
MANUAL_DIR = OUT_DIR / "manual"

SEED = 42
N_CHUNKS = 200            # random places in the file
CHUNK_BYTES = 200_000     # bytes read at each place
PER_CHUNK = 5             # sentences sampled from each chunk -> about 1000 in total
MIN_TOKENS, MAX_TOKENS = 6, 40
N_MANUAL = 25             # sentences for manual annotation
MANUAL_LENGTH = (8, 20)   # tokens, to keep annotation manageable
SENTENCE_END = {"።", "፧", "!", "?"}

ETHIOPIC = re.compile("[\u1200-\u137f]")
LATIN = re.compile("[A-Za-z]")

TAG_DESCRIPTIONS = {   # check against the WIC annotation guidelines before annotating
    "N": "noun", "NP": "noun with attached preposition", "NC": "noun with attached conjunction",
    "NPC": "noun with preposition and conjunction", "V": "verb", "VP": "verb with preposition",
    "VC": "verb with conjunction", "VPC": "verb with preposition and conjunction",
    "VREL": "relative verb", "VN": "verbal noun", "AUX": "auxiliary verb", "ADJ": "adjective",
    "ADJP": "adjective with preposition", "ADJC": "adjective with conjunction",
    "ADJPC": "adjective with preposition and conjunction", "ADV": "adverb",
    "PREP": "preposition", "CONJ": "conjunction", "PRON": "pronoun",
    "PRONP": "pronoun with preposition", "PRONC": "pronoun with conjunction",
    "PRONPC": "pronoun with preposition and conjunction", "NUMCR": "cardinal number",
    "NUMOR": "ordinal number", "NUMP": "number with preposition",
    "NUMC": "number with conjunction", "NUMPC": "number with preposition and conjunction",
    "PREPC": "preposition with conjunction", "INT": "interjection", "UNC": "unclassified",
    "PUNC": "punctuation",
}

log_lines = []


def log(text):
    print(text)
    log_lines.append(text)


def usable(tokens, rejected):
    words = [t for t in tokens if t not in EDGE_PUNCT]
    if tokens[-1] not in SENTENCE_END:
        rejected["does not end with a sentence mark"] += 1
    elif not MIN_TOKENS <= len(tokens) <= MAX_TOKENS:
        rejected["length outside 6-40 tokens"] += 1
    elif any(LATIN.search(t) for t in tokens):
        rejected["contains Latin letters"] += 1
    elif not words or sum(bool(ETHIOPIC.search(t)) for t in words) < 0.9 * len(words):
        rejected["fewer than 90% Ethiopic words"] += 1
    else:
        return True
    return False


def sample_sentences():
    size = GPAC_FILE.stat().st_size
    rng = random.Random(SEED)
    offsets = sorted(rng.randrange(0, size - CHUNK_BYTES) for _ in range(N_CHUNKS))
    rejected, seen, chosen = Counter(), set(), []
    old_style_marks = 0
    with open(GPAC_FILE, "rb") as f:
        for offset in offsets:
            f.seek(offset)
            text = f.read(CHUNK_BYTES).decode("utf-8", errors="ignore")
            old_style_marks += text.count("፡፡")
            sentences = split_sentences(text)[1:-1]     # first and last may be cut off
            candidates = []
            for tokens in sentences:
                if tuple(tokens) in seen:
                    rejected["duplicate"] += 1
                elif usable(tokens, rejected):
                    candidates.append(tokens)
            for tokens in rng.sample(candidates, min(PER_CHUNK, len(candidates))):
                seen.add(tuple(tokens))
                chosen.append(tokens)
    log(f"GPAC file: {size:,} bytes, read {N_CHUNKS} chunks of {CHUNK_BYTES:,} bytes "
        f"at seeded random offsets (seed {SEED})")
    log(f"Sentence marks written as two Ethiopic colons, converted to ።: {old_style_marks:,}")
    log("Sentences rejected while scanning:")
    for reason, count in rejected.most_common():
        log(f"  {count:7d}  {reason}")
    log(f"Sentences sampled ({PER_CHUNK} per chunk at most): {len(chosen)}")
    return chosen


def annotation_started():
    """True if an annotator file already contains a hand-written tag (anything except PUNC)."""
    for annotator in ("A", "B"):
        path = MANUAL_DIR / f"annotator_{annotator}.tsv"
        if path.exists():
            with open(path, encoding="utf-8") as f:
                next(f, None)
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 3 and parts[2].strip() not in ("", "PUNC"):
                        return True
    return False


def write_manual_files(tagger, sentences):
    """Blank annotation files. They deliberately contain no model predictions.

    Never overwrites files that annotators have already started filling in.
    """
    if annotation_started():
        log("Manual sample: annotator files already contain tags, left untouched "
            "(delete them first to draw a new sample)")
        return
    MANUAL_DIR.mkdir(parents=True, exist_ok=True)
    low, high = MANUAL_LENGTH
    ids = [i for i, s in enumerate(sentences, 1) if low <= len(s) <= high]
    rng = random.Random(SEED + 1)
    picked = sorted(rng.sample(ids, min(N_MANUAL, len(ids))))

    with open(MANUAL_DIR / "manual_sentences.txt", "w", encoding="utf-8") as f:
        for i in picked:
            f.write(f"{i}\t{' '.join(sentences[i - 1])}\n")
    for annotator in ("A", "B"):
        path = MANUAL_DIR / f"annotator_{annotator}.tsv"
        if path.exists():      # never overwrite tags a person has already entered
            log(f"Keeping the existing {path.name} (not overwritten)")
            continue
        with open(path, "w", encoding="utf-8") as f:
            f.write("sentence_id\tword\tgold_tag\n")
            for i in picked:
                for word in sentences[i - 1]:
                    prefill = "PUNC" if word in EDGE_PUNCT else ""   # punctuation is pre-filled
                    f.write(f"{i}\t{word}\t{prefill}\n")
    with open(MANUAL_DIR / "tagset.txt", "w", encoding="utf-8") as f:
        for tag in tagger.tags:
            f.write(f"{tag}\t{TAG_DESCRIPTIONS.get(tag, '')}\n")
    log(f"Manual sample: {len(picked)} sentences with {MANUAL_LENGTH[0]}-{MANUAL_LENGTH[1]} "
        f"tokens, drawn at random (seed {SEED + 1}) from the sampled sentences")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = load_model()
    tagger = Tagger(model, fold=True)      # tries WIC spelling for traditional letters
    plain = Tagger(model)                  # exactly as trained, to measure the effect
    sentences = sample_sentences()
    if len(sentences) < 500:
        raise SystemExit("Fewer than 500 sentences were sampled; raise N_CHUNKS or PER_CHUNK.")

    with open(OUT_DIR / "gpac_sentences.tsv", "w", encoding="utf-8") as f:
        f.write("sentence_id\ttext\n")
        for i, tokens in enumerate(sentences, 1):
            f.write(f"{i}\t{' '.join(tokens)}\n")

    total = unknown = words_total = words_unknown = 0
    plain_unknown = words_plain_unknown = 0
    unknown_words = Counter()
    with open(OUT_DIR / "gpac_predictions.tsv", "w", encoding="utf-8") as f:
        f.write("sentence_id\tword\tpredicted_tag\tunknown\n")
        for i, tokens in enumerate(sentences, 1):
            for word, tag, is_unknown in tagger.tag(tokens):
                f.write(f"{i}\t{word}\t{tag}\t{int(is_unknown)}\n")
                total += 1
                unknown += is_unknown
                plain_unknown += plain.is_unknown(word)
                if word not in EDGE_PUNCT:
                    words_total += 1
                    words_unknown += is_unknown
                    words_plain_unknown += plain.is_unknown(word)
                    if is_unknown:
                        unknown_words[word] += 1

    with open(OUT_DIR / "gpac_unknown_words.tsv", "w", encoding="utf-8") as f:
        f.write("word\tcount\n")
        for word, count in unknown_words.most_common(200):
            f.write(f"{word}\t{count}\n")

    log(f"\nTagged {len(sentences)} sentences, {total} tokens")
    log(f"Unknown tokens, exact WIC spelling only: {plain_unknown} "
        f"({100 * plain_unknown / total:.1f}% of all tokens; "
        f"{100 * words_plain_unknown / words_total:.1f}% of non-punctuation tokens)")
    log(f"Unknown tokens after folding traditional letters: {unknown} "
        f"({100 * unknown / total:.1f}% of all tokens)")
    log(f"Unknown among non-punctuation tokens: {words_unknown} of {words_total} "
        f"({100 * words_unknown / words_total:.1f}%)")
    log("Most frequent unknown words: " +
        ", ".join(f"{w} ({c})" for w, c in unknown_words.most_common(15)))

    write_manual_files(tagger, sentences)
    with open(OUT_DIR / "selection_log.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")
    print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()