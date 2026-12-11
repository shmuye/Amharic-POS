"""Task 1: parse WIC, clean it, split by article (80/10/10), report statistics."""
import gzip
import random
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "wic.vert.gz"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "outputs" / "preprocessing"

SEED = 42
SENTENCE_END = {"።", "፧", "!", "?"}
PUNCT_ONLY = SENTENCE_END | {"፣", "፤"}

def clean_word(word):
    """Remove control/invisible characters and collapse whitespace."""
    word = " ".join(word.split())
    return "".join(c for c in word if c != "\ufffd" and not unicodedata.category(c).startswith("C")).strip()


def split_words(word, tag, log):
    """Split a multi-word token on spaces, copying its tag to every word.

    The tagger splits new text on whitespace, so training tokens must match.
    """
    parts = word.split()
    if len(parts) > 1:
        log("multi-word token: split, tag copied to each word")
    return [(p, "PUNC" if p in PUNCT_ONLY else tag) for p in parts]


def fix_line(line, log):
    """Turn one raw token line into a list of (word, tag) pairs."""
    cols = line.split("\t")
    word = clean_word(cols[0])

    if len(cols) >= 3:
        tag = cols[1].strip()
    elif word == "።":
        tag = "PUNC"
        log("missing tag: set PUNC")
    elif word.replace(" ", "").isdigit():
        tag = "NUMCR"
        log("missing tag: set NUMCR")
    else:
        log("missing tag: dropped")
        return []

    if not word or not tag:
        log("empty token or tag: dropped")
        return []

    if tag == "PUNC" and any(c.isalnum() for c in word):
        # Words or whole phrases wrongly tagged as punctuation.
        if word[-1] in SENTENCE_END:
            log("text tagged PUNC: text dropped, end mark kept")
            return [(word[-1], "PUNC")]
        log("text tagged PUNC: dropped")
        return []

    if word in PUNCT_ONLY and tag != "PUNC":
        log(f"punctuation tagged {tag}: set PUNC")
        return [(word, "PUNC")]

    if len(word) > 1 and word[-1] in SENTENCE_END and tag != "PUNC":
        log("end mark attached to word: split off")
        return split_words(word[:-1], tag, log) + [(word[-1], "PUNC")]

    return split_words(word, tag, log)


def parse(path):
    """Return (documents, counts, anomalies). A document is a list of sentences."""
    docs, counts, anomalies = [], Counter(), []
    sentence = []

    def end_sentence():
        if sentence:
            if all(word in SENTENCE_END for word, _ in sentence):
                counts["stray end mark with no words: dropped"] += len(sentence)
            else:
                docs[-1].append(list(sentence))
            sentence.clear()

    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line_no, line in enumerate(f, 1):
            line = line.rstrip("\r\n")
            if line.startswith("<doc"):
                if docs:
                    end_sentence()
                docs.append([])
                continue
            if line.startswith(("<title", "</title", "<dateline", "</doc")):
                end_sentence()
                continue
            if not line.strip():
                counts["blank line: skipped"] += 1
                continue

            def log(rule):
                counts[rule] += 1
                anomalies.append((line_no, rule, line))

            for word, tag in fix_line(line, log):
                sentence.append((word, tag))
                if tag == "PUNC" and word in SENTENCE_END:
                    end_sentence()
    end_sentence()
    return docs, counts, anomalies


def split_documents(docs, seed=SEED):
    """Shuffle article indices and split them 80/10/10."""
    ids = list(range(len(docs)))
    random.Random(seed).shuffle(ids)
    n_train, n_val = int(0.8 * len(ids)), int(0.1 * len(ids))
    return {
        "train": sorted(ids[:n_train]),
        "val": sorted(ids[n_train:n_train + n_val]),
        "test": sorted(ids[n_train + n_val:]),
    }


def write_split(path, docs, doc_ids):
    sent_id = 0
    with open(path, "w", encoding="utf-8") as f:
        f.write("sentence_id\tdoc_id\tword\ttag\n")
        for d in doc_ids:
            for sentence in docs[d]:
                sent_id += 1
                for word, tag in sentence:
                    f.write(f"{sent_id}\t{d}\t{word}\t{tag}\n")


def read_split(path):
    """Load a processed file back as a list of [(word, tag), ...] sentences."""
    sentences, current = [], None
    with open(path, encoding="utf-8") as f:
        next(f)
        for line in f:
            sent_id, _, word, tag = line.rstrip("\n").split("\t")
            if sent_id != current:
                sentences.append([])
                current = sent_id
            sentences[-1].append((word, tag))
    return sentences


def describe(name, docs, doc_ids):
    sentences = [s for d in doc_ids for s in docs[d]]
    tokens = [pair for s in sentences for pair in s]
    return [name, len(doc_ids), len(sentences), len(tokens),
            len({w for w, _ in tokens}), len({t for _, t in tokens})]


def write_table(path, header, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in [header] + rows:
            f.write("\t".join(map(str, row)) + "\n")


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    docs, counts, anomalies = parse(RAW)
    splits = split_documents(docs)
    for name, doc_ids in splits.items():
        write_split(PROCESSED / f"{name}.tsv", docs, doc_ids)

    header = ["subset", "articles", "sentences", "tokens", "word_types", "tags"]
    rows = [describe(name, docs, ids) for name, ids in splits.items()]
    rows.append(describe("overall", docs, range(len(docs))))
    write_table(REPORTS / "summary.tsv", header, rows)

    tags = Counter(t for d in docs for s in d for _, t in s)
    total = sum(tags.values())
    write_table(REPORTS / "tag_inventory.tsv", ["tag", "count", "share_percent"],
                [[t, c, f"{100 * c / total:.3f}"] for t, c in tags.most_common()])

    write_table(REPORTS / "decisions.tsv", ["rule", "count"], sorted(counts.items()))
    write_table(REPORTS / "anomalies.tsv", ["line", "rule", "raw_line"], anomalies)

    print(f"Seed: {SEED}")
    for row in [header] + rows:
        print("".join(f"{str(x):>12}" for x in row))
    print("\nPreprocessing rules applied:")
    for rule, count in sorted(counts.items()):
        print(f"  {count:6d}  {rule}")


if __name__ == "__main__":
    main()