<<<<<<< HEAD
# Amharic POS tagger: first-order HMM and Viterbi

NLP Assignment 2 (group), AAU School of Information Technology and Engineering.
A supervised HMM part-of-speech tagger for Amharic. It is trained on the annotated WIC corpus (Walta Information Center news,
about 207,000 tokens, 1,065 articles, 31 tags), decodes with a Viterbi algorithm written from scratch in log space, and is applied
to the unannotated GPAC corpus. Only NumPy is used for estimation and decoding; scikit-learn is used for metrics only.

## Quick start

```bash
pip install -r requirements.txt          # numpy, matplotlib, scikit-learn (tested with Python 3.13)
python run_all.py                        # rebuilds every result from data/raw/wic.vert.gz (about 1 minute for the WIC steps)
python run_all.py --skip-gpac            # WIC only
```

`run_all.py` is the single command that retrains the model from the raw corpus and reproduces every reported number. All
random choices use seed 42. On a clean copy it recreated all processed files, tables and predictions byte for byte (the saved
`models/hmm.npz` holds identical arrays).

The GPAC steps need `data/raw/GPAC.txt` (about 1 GB, not in the repository; the course corpus, see the assignment paper) and skip
themselves when it is missing.

## Use the tagger

```bash
python src/tag.py "ዞኑ ልዩ ነው።"                 # one sentence
python src/tag.py --file sentences.txt          # one sentence per line
python src/tag.py                               # interactive
python src/tag.py --ext "..."                   # with the optional unknown-word-class model
python src/gui.py                               # small window (tkinter, no extra install)
```

Output is one word per line with its predicted tag; words that are not in the training vocabulary are marked `<UNK>`.
Parameters are loaded from `models/` (no retraining).

## What is where (and which task it answers)

| Task | Script | Main outputs |
|---|---|---|
| 1 Preprocessing | `src/preprocess.py` | `data/processed/{train,val,test}.tsv`, `outputs/preprocessing/` (summary, tag inventory, every decision with its count, anomalies) |
| 2 Parameters | `src/train.py`, `src/tune.py` | `models/hmm.npz`, `models/vocab.json`, `outputs/parameters/` (pi, A matrix and heatmap, top words per tag), `outputs/tuning/` (alpha and k on validation) |
| 3 Viterbi | `src/viterbi.py`, `src/worked_example.py`, `src/test_viterbi.py` | `outputs/viterbi/` (worked example, V matrix, backpointers, underflow demo, tagged sentences) |
| 4 Tagger | `src/tag.py`, `src/gui.py`, `src/tokenizer.py` | `outputs/demo_output.txt` (5 sentences that are not in WIC) |
| 5 Evaluation | `src/evaluate.py` | `outputs/evaluation/` (results, per-tag P/R/F1, confusion matrix, top confusions, baseline) |
| 6 GPAC | `src/gpac_apply.py`, `src/gpac_eval.py` | `outputs/gpac/` (1,000 auto-tagged sentences: application) and `outputs/gpac/manual/` (hand-tagged sample: evaluation) |
| 7 Error analysis | `src/error_analysis.py` | `report/error_analysis.md`, `outputs/error_analysis/` |
| Extension (optional) | `src/extension.py` | `models/ext/`, `outputs/extension/` |
| Checks | `src/test_viterbi.py`, `src/test_pipeline.py` | printed `ok` lines |
| Report | `report/report.md` (chapters 1 to 6), `report/error_analysis.md` | |
| Presentation | `presentation/amharic_pos_tagger.pptx` (12 slides with speaker notes), built by `presentation/build_slides.py` (needs `pip install python-pptx`); `presentation/demo_script.md` | |

Other files: `src/diagnose_val.py` and `src/fold_check.py` are validation-only diagnostics; `docs/ANNOTATION_GUIDE.md` explains the
manual GPAC tagging.

## Method in short

- **Data:** WIC is parsed into sentences of (word, tag) pairs, malformed lines fixed or dropped and counted, and split by article
  80 / 10 / 10 (seed 42) so no article is in two subsets. 6,460 / 772 / 853 sentences in train / validation / test.
- **Parameters:** pi, A and B by relative frequencies with add-alpha smoothing, `P(t|t') = (C(t',t)+alpha) / (C(t',.)+alpha|T|)` and
  `P(w|t) = (C(t,w)+alpha) / (C(t)+alpha(|V|+1))`. Words seen k times or fewer become `<UNK>`. alpha in {1, 0.1, 0.01} and k in {1, 2}
  are chosen on validation (result: k = 1, alpha = 0.01). Transitions are never counted across sentences.
- **Decoding:** Viterbi in log space with backpointers, O(n |T|^2) time and O(n |T|) memory, checked against brute force on 300 random
  models and against an independent plain-Python implementation.
- **Extension (optional, reported separately):** rare and unknown words are classed by first letter, last letter and a digit flag
  instead of one `<UNK>` (task 2E).

## Results (WIC test set, used once)

| System | Accuracy | Known words | Unknown words | Macro F1 | Weighted F1 |
|---|--:|--:|--:|--:|--:|
| HMM + Viterbi (required model) | 0.7915 | 0.8849 | 0.3194 | 0.5672 | 0.7881 |
| HMM + Viterbi + unknown-word classes (extension) | 0.8465 | 0.8850 | 0.6518 | 0.6147 | 0.8434 |
| Most-frequent-tag baseline | 0.7902 | 0.8926 | 0.2728 | 0.5510 | 0.7802 |

16.5% of test tokens are unknown words. GPAC: 43.0% of tokens in the 1,000-sentence sample are unknown to the required model.
The required HMM is only marginally better than the baseline overall and is worse on known words; the report discusses why.
Manual GPAC accuracy appears after the manual sample has been tagged (see below).

## Manual GPAC evaluation (task 6, evaluation part)

`python src/gpac_apply.py` writes 25 sampled sentences to `outputs/gpac/manual/` as two blank files, `annotator_A.tsv` and
`annotator_B.tsv` (punctuation pre-filled, no model predictions). Two people tag them independently with the WIC tagset
(`tagset.txt`, see `docs/ANNOTATION_GUIDE.md`). Then:

```bash
python src/gpac_eval.py     # reports agreement and Cohen's kappa, writes disagreements.tsv
# discuss the disagreements, fill the final_tag column, then:
python src/gpac_eval.py     # builds gold.tsv and scores the tagger (accuracy, macro F1)
python src/error_analysis.py  # adds the GPAC errors to report/error_analysis.md
```

`gpac_apply.py` never overwrites annotator files that already contain tags.

## Limitations

First-order model; one `<UNK>` class in the required model; WIC is small and news-only, so GPAC is a strong domain shift;
the tagset fuses attached prepositions and conjunctions into the tag (N vs NP, V vs VP), which are the most common errors;
rare tags have few examples; WIC tokens with punctuation attached are not split in the training data, while the tokenizer splits them
on new text. Details in `report/report.md` and `report/error_analysis.md`.

## Reproducibility notes

- Fixed seeds: 42 (article split, GPAC chunk sampling), 43 (manual sample).
- `requirements.txt` pins the tested versions. Different scikit-learn versions can change PNG rendering of figures but not the tables.
- The test set is scored only by `src/evaluate.py` and `src/extension.py` (once, at the end); all settings are chosen on validation data.
=======
# Amharic POS Tagger with HMM and Viterbi

NLP Assignment 2. A supervised, first-order HMM part-of-speech tagger for Amharic.
It is trained on the annotated WIC corpus, decodes with a Viterbi algorithm written from
scratch in log space, and is applied to the unannotated GPAC corpus.

Group / authors: `[fill in]`

## Requirements

- Python 3.10 or newer (developed with Python 3.12)
- `numpy`, `matplotlib`, `scikit-learn` (see `requirements.txt`)
- No HMM or tagging library is used. Parameter estimation and Viterbi decoding are our own code.
  scikit-learn is used for metrics only.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data

Put the raw corpora in `data/raw/` (download links are in the assignment):

```
data/raw/wic.vert.gz     annotated WIC corpus (vertical format)
data/raw/GPAC.txt        unannotated GPAC corpus (one very long line, about 1 GB)
```

GPAC is optional for the WIC steps. If it is missing, `run_all.py` skips the GPAC steps.

## Reproduce everything with one command

```bash
python3 src/run_all.py
```

This retrains the model from the raw corpus and regenerates every table, figure and
prediction file in `outputs/`. All random choices use fixed seeds (below), so the numbers
are identical on every run. The log is saved to `outputs/run_log.txt`. It takes a few minutes.

## Use the tagger

The tagger loads the saved parameters from `models/` (no retraining).

```bash
python3 src/tag.py "ዞኑ ልዩ ነው።"                 # one sentence (or several)
python3 src/tag.py --file outputs/demo_sentences.txt   # one text file
python3 src/tag.py                                      # interactive; empty line quits
```

Each word is printed beside its predicted tag. Words that are not in the training vocabulary
are mapped to `<UNK>` and marked `<UNK>`. Text is split into sentences at `።` `፧` `!` `?`
and each sentence is decoded separately.

## Manual GPAC evaluation sample

`run_all.py` prepares 25 sentences in `outputs/gpac/manual/`. Tag them by hand
(never overwritten by later runs):

1. Fill the `gold_tag` column of `annotator_A.tsv` using the WIC tagset (`tagset.txt`).
2. Optional consistency check: `python3 src/gpac_eval.py --make-recheck`, tag the new
   `annotator_recheck.tsv` again later without looking at the first pass.
3. `python3 src/gpac_eval.py --single` scores the tagger against your tags.
   (With two annotators: fill `annotator_B.tsv` too and run it without `--single`.)

## Project layout

```
src/
  preprocess.py       Task 1: parse WIC, clean, article-level 80/10/10 split, statistics
  train.py            Task 2: estimate pi, A, B with add-alpha smoothing and <UNK>; save/load model
  viterbi.py          Task 3: Viterbi (initialisation, recursion, backpointers, termination,
                      backtracking) and the Tagger class
  test_viterbi.py     checks Viterbi against brute force on random HMMs
  tune.py             chooses alpha and k on the validation set, trains the final model
  worked_example.py   hand-traceable example, underflow demo, sample tagged sentences
  tokenizer.py        tokenisation shared by the tagger and GPAC (also folds spelling variants)
  tag.py              Task 4: command-line tagger
  evaluate.py         Task 5: WIC test evaluation and most-frequent-tag baseline
  gpac_apply.py       Task 6: sample and tag GPAC, prepare the manual sample
  gpac_eval.py        Task 6: score the tagger on the manually tagged sample
  error_analysis.py   Task 7: group errors by likely cause, collect examples
  diagnose_val.py, fold_check.py   validation-only checks
  run_all.py          runs everything above in order
data/raw/             raw corpora (not tracked)
data/processed/       train.tsv, val.tsv, test.tsv (sentence_id, doc_id, word, tag)
models/               hmm.npz (pi, A, B, smoothed) and vocab.json (tags, vocabulary, k, alpha)
outputs/
  preprocessing/      summary, tag inventory, preprocessing decisions with counts, anomalies
  parameters/         pi.csv, A.csv, A_heatmap.png, B_top_words.csv
  tuning/             validation_grid.csv (alpha and k results), best_params.json
  viterbi/            worked example, V and backpointer matrices, underflow demo
  evaluation/         results.csv, per_tag_metrics.csv, confusion matrix, test predictions
  gpac/               gpac_predictions.tsv, selection log, unknown words; manual/ sample
  error_analysis/     errors by cause, examples
```

## Main design decisions

- **Sentences:** WIC has no sentence markup, so sentences end at `።` `፧` `!` `?` and at
  title, dateline and article boundaries. Transitions are never counted across sentences.
- **Cleaning:** missing tags, mis-tagged punctuation, text tagged as punctuation, empty
  tokens and multi-word tokens (split into words, tag copied) are handled by logged rules.
  Counts are in `outputs/preprocessing/decisions.tsv`. The original WIC tagset is kept.
- **Split:** by article, 80/10/10, seed 42.
- **Smoothing and unknown words:** add-alpha on pi, A and B; training words seen at most
  k times become `<UNK>`. alpha in {1, 0.1, 0.01} and k in {1, 2} are chosen on the
  validation set only (`outputs/tuning/validation_grid.csv`). The test set is used only
  for the final evaluation.
- **GPAC:** about 1,000 sentences sampled from seeded random positions in the file;
  `፡፡` is converted to `።`. For GPAC and the command-line tool only, a word missing from
  the vocabulary is looked up again with traditional letters folded to WIC's spelling
  (for example ሥራ to ስራ). The WIC evaluation does not use this.

## Seeds

| Use | Seed |
|---|---|
| Article split | 42 |
| GPAC chunk offsets and sentence sample | 42 |
| Manual annotation sample | 43 |
| Re-check sample | 44 |

## Limitations

- A first-order HMM sees only the previous tag, and `<UNK>` ignores a word's spelling.
  Unknown words are about 16.5% of WIC test tokens and far more in GPAC.
- The manual GPAC sample is small (25 sentences), so its figures are rough.
>>>>>>> d93a952 (write the run_all command and README file)
