"""Checks on the pipeline (data, parameters, tokenizer, tagger). Run:  python3 src/test_pipeline.py

Viterbi itself is checked against brute force in src/test_viterbi.py.
"""
import numpy as np

from extension import ExtTagger, train_ext, unk_class
from preprocess import read_split
from tokenizer import tokenize
from train import ROOT, TRAIN_FILE, UNK, count, load_model, smooth, train
from viterbi import Tagger

PROCESSED = ROOT / "data" / "processed"


def read_rows(name):
    with open(PROCESSED / f"{name}.tsv", encoding="utf-8") as f:
        next(f)
        return [line.rstrip("\n").split("\t") for line in f]


def test_split_is_by_article():
    docs = {name: {row[1] for row in read_rows(name)} for name in ("train", "val", "test")}
    assert not docs["train"] & docs["val"]
    assert not docs["train"] & docs["test"]
    assert not docs["val"] & docs["test"]
    total = sum(len(d) for d in docs.values())
    assert abs(len(docs["train"]) / total - 0.8) < 0.01      # 80 / 10 / 10 by article


def test_every_token_has_exactly_one_tag():
    for name in ("train", "val", "test"):
        for row in read_rows(name):
            assert len(row) == 4, row
            assert row[2] and row[3] and " " not in row[2], row   # word and tag present, no spaces


def test_no_transition_crosses_a_sentence():
    sentences = [[("a", "X"), ("b", "Y")], [("c", "Z")], [("a", "Y"), ("b", "X")]]
    tags, words, start, trans, emit = count(sentences, 0)
    i = {t: n for n, t in enumerate(tags)}
    assert trans[i["Y"], i["Z"]] == 0 and trans[i["Z"], i["Y"]] == 0   # Y|Z span two sentences
    assert trans[i["X"], i["Y"]] == 1 and trans[i["Y"], i["X"]] == 1
    assert start[i["X"]] == 1 and start[i["Z"]] == 1 and start[i["Y"]] == 1
    assert trans.sum() == 2                                            # only within-sentence pairs


def test_smoothing_gives_distributions():
    model = train([[("a", "X"), ("b", "Y")], [("a", "Y")]], k=0, alpha=0.5)
    assert np.isclose(model["pi"].sum(), 1)
    assert np.allclose(model["A"].sum(axis=1), 1)
    assert np.allclose(model["B"].sum(axis=1), 1)
    assert (model["A"] > 0).all() and (model["B"] > 0).all()           # no log(0)


def test_saved_parameters_are_distributions():
    for directory in (ROOT / "models", ROOT / "models" / "ext"):
        if not (directory / "hmm.npz").exists():
            continue
        model = load_model(directory)
        assert np.isclose(model["pi"].sum(), 1)
        assert np.allclose(model["A"].sum(axis=1), 1)
        assert np.allclose(model["B"].sum(axis=1), 1)
        assert model["B"].shape == (len(model["tags"]), len(model["words"]))   # |V| + 1 columns


def test_rare_words_become_unk():
    sentences = read_split(TRAIN_FILE)[:200]
    for k in (1, 2):
        _, words, *_ = count(sentences, k)
        assert words[-1] == UNK
        freq = {}
        for s in sentences:
            for w, _ in s:
                freq[w] = freq.get(w, 0) + 1
        assert all(freq[w] > k for w in words[:-1])


def test_tokenizer_rules():
    assert tokenize("ሰላም ነው።") == ["ሰላም", "ነው", "።"]
    assert tokenize("አዲስ፣ ነው") == ["አዲስ", "፣", "ነው"]             # punctuation split from the word
    assert tokenize("ዋጋው 8.5625 ነው") == ["ዋጋው", "8.5625", "ነው"]   # inner dot stays
    assert tokenize("ሄደ፡፡") == ["ሄደ", "።"]                           # GPAC's two-colon sentence mark
    assert tokenize("") == []


def test_tagger_output_shape_and_unknowns():
    tagger = Tagger()
    assert tagger.tag([]) == []
    out = tagger.tag(["ዞኑ", "ልዩ", "ነው", "።"])
    assert [w for w, _, _ in out] == ["ዞኑ", "ልዩ", "ነው", "።"]
    assert all(t in tagger.tags for _, t, _ in out)
    word, tag, unknown = tagger.tag(["ሰውየውንምመሆኑን"])[0]            # a word that cannot be in WIC
    assert unknown and tag in tagger.tags


def test_extension_classes():
    assert unk_class("የሚሄደው") == "<UNK:የው>"
    assert unk_class("ሰማይ") == "<UNK:-->"
    assert unk_class("2020ን").endswith("D>")
    sentences = [[("የቤት", "NP"), ("ነው", "AUX")], [("የሰው", "NP"), ("ነው", "AUX")], [("ቤት", "N")]]
    model = train_ext(sentences, 1, 0.1)
    tagger = ExtTagger(model)
    word, tag, unknown = tagger.tag(["የጓደኛ"])[0]                    # unseen word, class <UNK:የ->
    assert unknown and tag == "NP"


def main():
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_")]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"{len(tests)} checks passed")


if __name__ == "__main__":
    main()
