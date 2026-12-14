# Annotation guide: manual GPAC sample (task 6, evaluation part)

The specification asks for at least 20 GPAC sentences tagged by hand with the WIC tagset, scored against the tagger, with a statement of
who annotated and an agreement check. `src/gpac_apply.py` prepared 25 sentences (342 tokens) in `outputs/gpac/manual/`.

## Files

| File | Purpose |
|---|---|
| `manual_sentences.txt` | the 25 sentences (sentence id, tab, tokens) |
| `annotator_A.tsv`, `annotator_B.tsv` | one row per token: `sentence_id`, `word`, `gold_tag`. Punctuation is pre-filled with `PUNC`. **No model predictions are included**, so annotators are not biased by the tagger |
| `tagset.txt` | the 31 WIC tags with a short description |

## Procedure

1. Two group members annotate **independently** (do not discuss, do not run the tagger). Each fills only the `gold_tag` column of their own file, using a tag from `tagset.txt` exactly as written. Keep tabs; do not add rows or change words.
2. Agree **before** starting on the hard distinctions below, using the WIC annotation guidelines if you have them.
3. Run `python src/gpac_eval.py`. It checks that every row has a valid tag, prints the agreement on all tokens and on non-punctuation tokens, and Cohen's kappa, and writes `disagreements.tsv`.
4. Both annotators discuss each disagreement and write the agreed tag in the `final_tag` column.
5. Run `python src/gpac_eval.py` again. It writes `gold.tsv`, tags the same sentences with the model, and writes `manual_eval_predictions.tsv` and `manual_eval_results.csv` (accuracy, accuracy without punctuation, known and unknown accuracy, macro F1).
6. Run `python src/error_analysis.py`; the GPAC section of `report/error_analysis.md` fills in.
7. In the report, state who annotated, the agreement figures, how many disagreements were resolved, and the file locations.

## The tagset in one table

WIC tags a word together with any preposition or conjunction attached to it. A suffix letter on the tag shows what is attached:
`P` = preposition (single-letter prefixes such as የ, በ, ለ, ከ), `C` = conjunction (for example the suffix `-ም`, `-ና`), `PC` = both.

| Class | Plain | + preposition | + conjunction | + both |
|---|---|---|---|---|
| Noun | `N` | `NP` | `NC` | `NPC` |
| Verb | `V` | `VP` | `VC` | `VPC` |
| Adjective | `ADJ` | `ADJP` | `ADJC` | `ADJPC` |
| Pronoun | `PRON` | `PRONP` | `PRONC` | `PRONPC` |
| Number | `NUMCR` (cardinal), `NUMOR` (ordinal) | `NUMP` | `NUMC` | `NUMPC` |
| Preposition | `PREP` | | `PREPC` | |

Other tags: `ADV` adverb, `AUX` auxiliary verb, `CONJ` conjunction, `INT` interjection, `PUNC` punctuation, `UNC` unclassified,
`VN` verbal noun, `VREL` relative verb.

## Distinctions where annotators usually disagree

- **N vs NP, V vs VP:** is there an attached preposition? `የቤት` (of the house) is `NP`, `ቤት` is `N`. In the WIC training data, of the words tagged `N` or `NP` that start with `የ`, 97% are `NP` (92% for `በ`), so check whether the first letter really is a prefix or part of the stem (`መ-`, `አ-` words are almost always plain `N`).
- **VREL vs VP:** a relative verb (`የሚገኘው`, `የተዘጋጀው`) is `VREL`; a verb with an attached preposition only is `VP`.
- **VN vs N:** a verbal noun (`ማንበብ`, `መስጠት`) is `VN`.
- **Numbers:** a digit string such as `15` is `NUMCR`; with a prefix it becomes `NUMP`.
- **Glued words** such as `ማዕበልእሱን` or `ወሰድካትበፍቅሩ` come from the GPAC text itself. Tag the token as a whole by its most important part and note it in the comments of the report. If you replace a sentence because it is unusable, do it by a written rule and record it (re-running `gpac_apply.py` draws a new sample only if you first delete the annotator files).

These notes are a summary to help you agree; they are not a replacement for the official WIC guidelines. If the group has the WIC annotation guideline document, follow it where it differs.

## What to write in the report

> The sample consists of 25 GPAC sentences (342 tokens) drawn at random (seed 43) from the 1,000 sampled sentences. They were tagged
> independently by [names], who agreed on [x]% of tokens (Cohen's kappa [k] on non-punctuation tokens). [n] disagreements were resolved by
> discussion. The model scores accuracy [a] and macro F1 [f] on the resulting gold tags.
