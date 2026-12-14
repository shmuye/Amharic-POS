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
