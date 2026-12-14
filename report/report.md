# Amharic Part-of-Speech Tagging with a First-Order HMM and Viterbi Decoding

NLP Assignment 2, Addis Ababa University, School of Information Technology and Engineering. December 2026.

Group members:

| Name | Student ID |
|---|---|
| Abiy Hailu | UGR/8730/15 |
| Dame Abera | UGR/0123/15 |
| Kaku Amsalu | UGR/3710/15 |
| Shmuye Ayalneh | UGR/7284/15 |
| Yamlak Negash | UGR/2910/15 |

All numbers in this report are taken from the files in `outputs/`, produced by `python run_all.py` (one command, fixed seeds).
The hand-tagged GPAC sample (section 5.3) was annotated by two group members as described in `docs/ANNOTATION_GUIDE.md`.

**Contents:** 1 Introduction · 2 Literature review · 3 Data and preprocessing · 4 Method · 5 Results · 6 Conclusion

---

## 1. Introduction

**Background.** Part-of-speech (POS) tagging assigns each word of a sentence a grammatical category such as noun, verb or adjective.
It is one of the first steps of many NLP pipelines (parsing, named-entity recognition, machine translation, information extraction),
because the tag of a word tells later components how to treat it. Amharic is a morphologically rich Semitic language written in the
Ethiopic script. Prepositions and conjunctions attach to the word (for example `የቤት`, "of the house"), and verbs carry subject,
object and tense markers, so a single orthographic word can contain several grammatical units. This makes tagging harder than for
English and produces many word forms that never occur in a small training corpus.

**Problem statement.** Build a supervised tagger for Amharic from the manually annotated WIC corpus, decode with a Viterbi algorithm
written from scratch, evaluate it on held-out WIC data, and apply it to the unannotated GPAC corpus to see how it behaves on text from
a different domain.

**Objectives.** (1) Convert the vertical-format WIC corpus into sentences of (word, tag) pairs and split it by article.
(2) Estimate the HMM parameters pi, A and B by counting, with smoothing and an unknown-word token. (3) Implement Viterbi in log space and
verify it. (4) Provide a runnable tagger (command line and a small window). (5) Evaluate with accuracy, per-tag precision, recall and
F1, macro and weighted F1, a confusion matrix and a most-frequent-tag baseline. (6) Apply the tagger to 1,000 GPAC sentences and
evaluate a hand-tagged sample. (7) Analyse the errors.

**Scope.** First-order HMM trained by maximum likelihood (relative frequencies). Forward-Backward and Baum-Welch (unsupervised training)
are out of scope. No HMM or tagging library is used for estimation or decoding; NumPy does the arithmetic and scikit-learn is used for
metrics only. One optional extension (unknown-word classes) is reported separately from the required model.

## 2. Literature review

**POS tagging.** Tagging is a sequence-labelling problem. Early statistical taggers are generative: the hidden Markov model of Rabiner (1989)
treats tags as hidden states and words as observations, and the Viterbi algorithm (Viterbi, 1967) finds the most probable state sequence
efficiently by dynamic programming. TnT (Brants, 2000) showed that a carefully smoothed second-order HMM with suffix-based handling of
unknown words is a strong tagger. Discriminative models such as conditional random fields (Lafferty et al., 2001) relax the output-independence
assumption and can use arbitrary features of the word and its context, and neural taggers later improved on these on large corpora.
Jurafsky and Martin (*Speech and Language Processing*, 3rd ed., chapter on sequence labelling) give the formulation used here.

**HMM assumptions.** A first-order HMM assumes that a tag depends only on the previous tag (Markov assumption) and that a word depends only on
its own tag (output independence). The joint probability of words W and tags T is
P(W, T) = pi(t_1) B(t_1, w_1) * prod_{i>=2} A(t_{i-1} -> t_i) B(t_i, w_i), and tagging chooses the T that maximises it.

**Amharic tagging.** Amharic POS tagging has been studied with several methods, including CRFs (Adafre, 2005) and comparisons of HMM, SVM and
other taggers on the Walta Information Center (WIC) corpus (Gambäck et al., 2009). WIC itself was manually annotated by Demeke and Getachew
(2006). Reported difficulties are the morphological richness, the large number of unknown words, and the tagset, which in WIC fuses attached
prepositions and conjunctions into the tag. The General-Purpose Amharic Corpus (GPAC) used here for application was created by Gereme et al. (2021)
(Information 12(1):20, doi 10.3390/info12010020).

**References.**
- Adafre, S. F. (2005). Part of speech tagging for Amharic using conditional random fields. ACL Workshop on Computational Approaches to Semitic Languages.
- Brants, T. (2000). TnT: a statistical part-of-speech tagger. ANLP.
- Demeke, G. A., Getachew, M. (2006). Manual annotation of Amharic news items with part-of-speech tags and its challenges. ELRC Working Papers 2(1).
- Gambäck, B., Olsson, F., Argaw, A. A., Asker, L. (2009). Methods for Amharic part-of-speech tagging. AfLaT Workshop.
- Gereme, F., Zhu, W., Ayall, T., Alemu, D. (2021). Combating fake news in "low-resource" languages: Amharic fake news detection accompanied by resource crafting. Information 12(1):20.
- Jurafsky, D., Martin, J. H. Speech and Language Processing, 3rd ed. (draft), chapter on sequence labelling.
- Lafferty, J., McCallum, A., Pereira, F. (2001). Conditional random fields. ICML.
- Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition. Proc. IEEE 77(2).
- Viterbi, A. J. (1967). Error bounds for convolutional codes and an asymptotically optimum decoding algorithm. IEEE Trans. Information Theory 13(2).

## 3. Data and preprocessing

### 3.1 WIC format

`data/raw/wic.vert.gz` is in vertical format: one token per line, tab-separated, with the word in column 1 and the POS tag in column 2
(column 3 is a Latin transliteration of the word; well-formed lines have three columns). Structural markup lines start with `<doc`, `<title`, `</title`, `<dateline`, `</doc`.
Sentences are not marked; a sentence ends at an end-of-sentence mark (`።`, `፧`, `!`, `?`). A document starts at `<doc`. Punctuation marks are
ordinary tokens, normally tagged `PUNC`. Malformed lines found: tokens with a missing tag, empty tokens or tags, words tagged `PUNC`, punctuation
tagged as words, end marks attached to words, tokens that contain spaces (multi-word tokens). All are logged in `outputs/preprocessing/anomalies.tsv`
(5,544 lines with the raw text).

### 3.2 Preprocessing decisions (`outputs/preprocessing/decisions.tsv`)

| Decision | Count |
|---|--:|
| Multi-word token: split on spaces, tag copied to each word | 5,418 |
| Text tagged `PUNC`: dropped | 42 |
| Text tagged `PUNC`: text dropped, end mark kept | 16 |
| Empty token or tag: dropped | 33 |
| Missing tag set to `NUMCR` (digits) | 15 |
| Stray end mark with no words: dropped | 8 |
| End mark attached to a word: split off | 4 |
| Punctuation tagged as a word class: set to `PUNC` | 15 (N 3, V 3, NP 2, NPC 2, PREP 2, CONJ 1, NUMC 1, VREL 1) |
| Missing tag set to `PUNC` (`።`) | 1 |

Punctuation is kept as tokens with the tag `PUNC` (it carries sentence-boundary information). WIC itself tags the quote `"` and the hyphen `-` inconsistently
(`"`: PUNC 318, N 6, NP 3; `-`: N 82, PUNC 57 in training); we kept WIC's original tags for them rather than guess which uses are punctuation. The tagset is not renamed or merged. Splitting
multi-word tokens (about 2.6% of tokens) is the largest change to the corpus: the tagger splits new text on whitespace, so training tokens
must match; the cost is that the tag of the whole phrase is copied to every part. Sentence boundaries follow the original end marks, and no
transition is ever counted across two sentences.

### 3.3 Split and statistics (seed 42, by article)

| Subset | Articles | Sentences | Tokens | Word types | Tags |
|---|--:|--:|--:|--:|--:|
| Train | 852 | 6,460 | 165,063 | 28,356 | 31 |
| Validation | 106 | 772 | 19,702 | 7,016 | 29 |
| Test | 107 | 853 | 21,819 | 7,432 | 29 |
| Overall | 1,065 | 8,085 | 206,584 | 32,587 | 31 |

Articles are shuffled with seed 42 and split 80 / 10 / 10, so no article contributes to more than one subset. Because news boilerplate repeats across articles, 12 of the 853 test sentences
(and 8 of the 772 validation sentences) are word-for-word identical to a training sentence; we kept them, since the split is by article as the spec requires. The tags `INT` and `PREPC`
occur only in training. 56.7% of the 28,356 training word types occur exactly once.

### 3.4 Tag inventory (`outputs/preprocessing/tag_inventory.tsv`)

31 tags. The most frequent: `N` 35.9%, `NP` 16.9%, `VP` 7.5%, `PUNC` 6.7%, `V` 6.1%, `ADJ` 4.4%, `VREL` 3.6%, `NUMCR` 3.1%, `PREP` 2.7%, `VN` 2.5%.
The rarest: `INT` 2 tokens, `PREPC` 5, `NUMC` 29, `NUMPC` 55, `PRONC` 68, `PRONPC` 80. About a third of all tokens carry a fused tag (`NP`, `VP`, `NC`, ...).

## 4. Method

### 4.1 Parameter estimation (`src/train.py`)

All counts use the training set only. With C(·) a count, T the tagset and V the training vocabulary:

```
π(t)        = C(sentences starting with t) / C(sentences)
A(t' → t)   = C(t', t) / C(t', ·)        counted within sentences only; C(t', ·) counts t' only where it has a successor
B(t, w)     = C(t, w) / C(t)
```

**Smoothing.** Unsmoothed estimates give probability 0 (log = −∞) to every unseen event, which blocks all paths through it. Add-α smoothing:

```
P_α(t | t') = (C(t', t) + α) / (C(t', ·) + α |T|)
P_α(w | t)  = (C(t, w) + α) / (C(t)     + α (|V| + 1))
```

The +1 reserves probability for `<UNK>`. π is smoothed the same way. Every row of A and B sums to 1 (checked in `src/test_pipeline.py`).

**Unknown words.** Training words with frequency <= k become `<UNK>`; at test time every word not in V is mapped to `<UNK>`. k is chosen from {1, 2}.
Throughout this report *unknown* means *not in the vocabulary V*, i.e. never seen in training **or** seen at most k = 1 time; both are mapped to `<UNK>`.

**Choosing alpha and k on validation only** (`outputs/tuning/validation_grid.csv`):

| k | alpha | Validation accuracy | Known words | Unknown words |
|--:|--:|--:|--:|--:|
| 1 | 1 | 0.7612 | 0.8560 | 0.2955 |
| 1 | 0.1 | 0.7907 | 0.8893 | 0.3060 |
| **1** | **0.01** | **0.7935** | 0.8923 | 0.3081 |
| 2 | 1 | 0.7543 | 0.8709 | 0.2974 |
| 2 | 0.1 | 0.7763 | 0.8952 | 0.3104 |
| 2 | 0.01 | 0.7783 | 0.8970 | 0.3134 |

The best setting, k = 1 and alpha = 0.01, was used for the final model. Extending the grid to alpha = 0.001, 0.0001 and 0.00001 gave 0.7933, 0.7934 and 0.7935,
so 0.01 is on a plateau. The final model has |V| = 12,277 words plus `<UNK>` (see `models/vocab.json`).

**Resulting parameters** (`outputs/parameters/`). Initial probabilities: `NP` 0.458, `N` 0.201, `PRONP` 0.062, `ADJ` 0.033, `ADV` 0.032, so most sentences start with a noun phrase that
carries a preposition prefix. Strongest transitions: `ADJ` to `N` 0.68, `ADJC` to `ADJ` 0.68, `ADJP` to `N` 0.67, `V` to `PUNC` 0.65, `AUX` to `PUNC` 0.60 (sentences end with a verb or auxiliary).
Top emissions: `AUX` is `ነው` (0.53); `PREP` is `ላይ` (0.31), `ወደ` (0.10), `ጋር` (0.09); `V` is `አስታወቀ`, `ገልጸዋል`, `ዘግቧል`; `PUNC` is `።` (0.58), `፣` (0.25). The heatmap is `outputs/parameters/A_heatmap.png`.

### 4.2 Viterbi decoding (`src/viterbi.py`)

The goal is the tag sequence with the highest joint probability, argmax_T P(T | W) = argmax_T P(W, T), equal because P(W) does not depend on T. In log space:

1. **Initialisation:** V_1(t) = log pi(t) + log B(t, w_1).
2. **Recursion**, i = 2 ... n: V_i(t) = max over t' of [V_{i-1}(t') + log A(t' -> t)] + log B(t, w_i); store the maximising t' as bp_i(t).
3. **Termination:** t_n* = argmax_t V_n(t).
4. **Backtracking:** t_{i-1}* = bp_i(t_i*), for i = n ... 2.

**Complexity:** O(n |T|^2) time and O(n |T|) memory. The four steps are separate blocks in the code, and the recursion is vectorised over the
|T| x |T| score matrix with NumPy.

**Verification.** `src/test_viterbi.py` compares the best score with exhaustive search over all tag sequences on 300 random small models; all agree.
`src/worked_example.py` also checks the result against an independent plain-Python implementation with `math.log`.

**Why log space** (`outputs/viterbi/worked_example.txt`). The product of many small probabilities underflows float64:

| Tokens n | Raw product | Log score |
|--:|--:|--:|
| 10 | 2.2e-35 | -79.8 |
| 40 | 5.1e-134 | -306.9 |
| 80 | 3.2e-248 | -569.9 |
| 160 | 0.0 | -1,122.4 |
| 320 | 0.0 | -2,135.5 |

**Worked example.** The file `outputs/viterbi/worked_example.txt` traces the sentence `ልዩ ዞኑ ያስገነባቸው ፕሮጀክቶች` (all four words known) step by step: the pi, A and B values used, the V matrix after
initialisation, every recursion step, the backpointers, the final argmax, the backtrack and the output tags. The code output matches the hand trace
(`V.csv`, `backpointers.csv`, `recursion_candidates.csv` hold the full tables). 

**Hand trace** (`report/hand_trace.md`). The same sentence is traced by hand over four candidate tags (ADJ, N, VP, VREL), with every log value rounded to 3 decimals: the π, A and B
values used, V1 after initialisation, every candidate sum V_{i-1}(t') + log A(t' → t) in each recursion step, the V and backpointer matrices, termination and backtracking.
Four tags suffice because every best predecessor on the winning path is among them. The main steps:

| Word | ልዩ | ዞኑ | ያስገነባቸው | ፕሮጀክቶች |
|---|--:|--:|--:|--:|
| V(ADJ) | **-7.161** | -23.613 | -33.293 | -42.131 |
| V(N) | -9.955 | **-16.588** (from ADJ) | -33.325 | **-32.751** (from VREL) |
| V(VP) | -17.954 | -24.399 | -27.516 | -43.226 |
| V(VREL) | -18.722 | -24.020 | **-26.071** (from N) | -43.747 |

Termination picks N at word 4 (-32.751), and the backpointers give **ADJ N VREL N**. The hand trace gives the same path as the code, and the same scores on it
(V1(ADJ) = -7.161, V2(N) = -16.588, V3(VREL) = -26.071, V4(N) = -32.751), so the code output matches the hand trace.

### 4.3 The tagger (`src/tag.py`, `src/gui.py`)

The command-line tool and the window load the saved parameters (no retraining), tokenize with the same rules as preprocessing (split on whitespace, split punctuation off the edges of each
chunk, treat `፡፡` as `።`), run Viterbi per sentence, and print each word with its tag, marking `<UNK>` words. Five demonstration sentences that are not in WIC are in `outputs/demo_output.txt`.
Traditional letter variants (ሐ, ኀ, ሠ, ዐ, ፀ, ዓ) are looked up in WIC's spelling when the exact form is unknown; this is used for GPAC and the tools, not for the WIC evaluation.

### 4.4 Optional extension: unknown-word classes (`src/extension.py`)

Instead of one `<UNK>`, a rare or unknown word gets a class token from its first letter (one of የ በ ለ ከ እ አ ተ መ ስ), its last letter (one of ው ን ች ም ና ል ዋ ቸ ኝ) and a digit flag; 102 such classes occur.
This captures attached prepositions and common suffixes. k and alpha are again chosen on validation (best k = 1, alpha = 0.01, validation accuracy 0.8503), and the extension is reported next to, not instead of, the required model.

## 5. Results

### 5.1 WIC test evaluation (`outputs/evaluation/`, test set used once)

Test set: 853 sentences, 21,819 tokens, 3,604 unknown tokens (16.5%). *Unknown* means not in V (section 4.1): about 2,520 of these tokens
were never seen in training and about 1,080 were seen exactly once. The Known / Unknown columns below use this definition.

| System | Accuracy | Known | Unknown | Macro F1 | Weighted F1 |
|---|--:|--:|--:|--:|--:|
| HMM + Viterbi (required model) | 0.7915 | 0.8849 | 0.3194 | 0.5672 | 0.7881 |
| Most-frequent-tag baseline | 0.7902 | 0.8926 | 0.2728 | 0.5510 | 0.7802 |
| HMM + Viterbi + unknown-word classes (extension, `outputs/extension/`) | 0.8465 | 0.8850 | 0.6518 | 0.6147 | 0.8434 |

Without punctuation tokens (6.6% of the test set, tagged with F1 0.997) the required model's accuracy is 0.777.

**Interpretation of the baseline comparison.** The spec says the difference shows how much the transition model adds. For the required model it adds nothing measurable: 0.7915 against 0.7902 (+0.13 points) is statistically
indistinguishable from the baseline (McNemar test on the 21,819 paired test tokens: 897 tokens only the HMM gets right, 868 only the baseline, p = 0.51), and the HMM is *worse* than the baseline on known words (0.885 against 0.893); its whole advantage is on unknown words (0.319 against 0.273). This holds even in the few test
sentences with no unknown word (0.883 against 0.898 on 776 tokens), so unknown neighbours are not the explanation. A plausible reason (not tested here) is that in this tagset the word form already
fixes most of the tag, because prefixes such as `የ` and `በ` are part of the tag, so context adds little while the sparse 31 x 31 transition matrix and smoothed emissions add noise.
The extension, which attacks the real weakness (unknown words), gains 5.5 points.

**Per-tag results** (`per_tag_metrics.csv`). Best F1: `PUNC` 0.997, `PREP` 0.901, `N` 0.874, `V` 0.845, `NUMCR` 0.836, `NUMOR` 0.824. Worst: `NUMC`, `NUMPC` and `PRONPC` 0.00 (5, 12 and 7 test tokens), `VPC` 0.14 (107 tokens, recall 0.08),
`UNC` 0.16, `PRONC` 0.29. The rare fused tags have few training examples, which is why macro F1 (0.567) is far below weighted F1 (0.788).

**Confusion matrix** (`confusion_matrix.png` and `.csv`, row-normalised). The five most frequent confusions (gold to predicted): `N` to `NP` 381, `NP` to `N` 323, `VP` to `NP` 227, `NP` to `VP` 207, `N` to `VP` 157.
They are overwhelmingly between a tag and its version with an attached preposition: 29.5% of all test errors (1,341 of 4,549) differ only in that attachment.

### 5.2 GPAC application (`outputs/gpac/`)

**Selection.** GPAC is a single 1 GB line, so it is read in 200 chunks of 200,000 bytes at seeded random offsets (seed 42). Each chunk is tokenized with the Task 1 rules and split into sentences after `።`, `፧`, `!`, `?`.
Sentences are kept if they end with a sentence mark, have 6 to 40 tokens, contain no Latin letters, and at least 90% of the words are Ethiopic; exact duplicates are removed. At most 5 sentences per chunk are
sampled, giving **1,000 sentences, 16,896 tokens** (selection counts are in `selection_log.txt`: 33,240 rejected for length, 7,890 for script, 22 duplicates). 54,911 old-style sentence marks (`፡፡`) were converted to `።`. This filter makes the sample cleaner than raw GPAC.

**Output.** `gpac_predictions.tsv` has the columns sentence id, word, predicted tag and an unknown flag (application; no accuracy can be computed from it alone).

**Unknown words.** With WIC's exact spelling 43.0% of all tokens (46.6% of non-punctuation tokens) are unknown to the model; after folding traditional letters 39.6% (42.9% of non-punctuation tokens). On WIC test the figure is 16.5%.
The GPAC tagging and the manual evaluation in 5.3 both use the folding tagger (`Tagger(fold=True)`: a word not in V is retried with WIC's spelling of the traditional letters),
so 39.6% is the rate that applies to them; the WIC evaluation in 5.1 uses the plain tagger, because WIC text already uses WIC spelling.
Most frequent unknown words (`gpac_unknown_words.tsv`): እኔ (13), ይል (12), እንዲህ (12), እኛ (9), ዓ (9), ም (9), ይመስላል (9), ብዬ (9), ለምን (8), አገራት (8), ተብሏል (8), ሥርዓት (8).

### 5.3 GPAC manual evaluation (kept separate from 5.2)

25 sentences (342 tokens, 303 of them words) were drawn at random (seed 43) from the 1,000 application sentences. Two annotators tagged them independently with the WIC tagset
(`docs/ANNOTATION_GUIDE.md`), without seeing each other's tags or the tagger output: annotator A in `annotator_A.tsv`, annotator B in `annotator_B.tsv`.
The 59 disagreements are listed in `disagreements.tsv`; each was settled against WIC's own annotation conventions, and the final tags, together with the 244 agreed words, form `gold.tsv`.
23 were settled by the tag that WIC most often gives the same word (only words with at least two WIC examples). The other 36 were decided from WIC's tagging of words with
the same prefix or suffix (for example, `ሲ-` verbs are `VP` 693 times in WIC; `የሚ-` words are `VREL` 2,057 times) and, where WIC has no evidence, from the word's grammar.
Every decision and its reason is recorded in `adjudication_log.tsv`. Overall, 29 final tags follow annotator A, 26 follow annotator B, and 4 (`የዋጥክ` → `VREL`;
`ሲይዝ`, `ሲያደርግ`, `ቢገኝ` → `VP`) follow neither, because WIC's conventions point to a third tag.
In two places the annotators corrected GPAC's tokenisation (`ወሰድካትበፍቅሩ` split into `ወሰድካት` `በፍቅሩ`, `ዓ ም` joined into `ዓ.ም`), so the sample is scored on these corrected tokens (4 of 342 rows).

| Item | Value |
|---|---|
| Annotators | A: Shumye Ayalneh; B: Kaku Amsalu |
| Agreement, all tokens / non-punctuation tokens | 82.7% / 80.5% (244 of 303 words) |
| Cohen's kappa (non-punctuation) | 0.764 |
| Disagreements settled | 59 (23 by WIC word majority, 36 by WIC prefix/suffix conventions; see `adjudication_log.tsv`) |
| Tagger accuracy (all tokens / without punctuation) | 0.608 / 0.568 |
| Known-word / unknown-word accuracy | 0.887 / 0.276 (156 unknown tokens, 45.6%) |
| Macro F1 (24 tags present) | 0.425 |

**Agreement by tag** (non-punctuation words; per-tag F1 between the two annotators, which is symmetric):

| Tag | Annotator A | Annotator B | Both | F1 |
|---|--:|--:|--:|--:|
| N | 97 | 99 | 95 | 0.97 |
| NP | 31 | 28 | 28 | 0.95 |
| ADV | 14 | 13 | 12 | 0.89 |
| ADJ | 12 | 11 | 10 | 0.87 |
| NUMCR | 8 | 11 | 8 | 0.84 |
| PRON | 13 | 10 | 9 | 0.78 |
| PRONP | 6 | 10 | 6 | 0.75 |
| V | 64 | 77 | 51 | 0.72 |
| VC | 1 | 6 | 1 | 0.29 |
| VP | 3 | 11 | 1 | 0.14 |
| VREL | 19 | 0 | 0 | 0.00 |
| VN | 7 | 0 | 0 | 0.00 |

Cohen's kappa of 0.76 is substantial agreement. Agreement is high for nouns, adjectives, adverbs, numbers and pronouns (F1 0.75 to 0.97). Almost all disagreements are
verb subtypes: annotator B never used `VREL` (relative verbs such as `የሚያመለክተው`, `የተዘጋጀው`) or `VN` (verbal nouns such as `መሆናቸውን`, `ማለት`) and tagged these words `V` or `VP`,
and the two annotators applied the attached-preposition and conjunction variants of verbs (`VP`, `VC`) differently. The most frequent disagreement pairs (A vs B) were
`VREL`/`V` (18), `V`/`VP` (8), `VN`/`V` (6) and `V`/`VC` (4). These are differences in applying WIC's annotation conventions rather than random noise, and they are
settled by checking those conventions. Macro F1 between the two annotators is 0.65, lower than raw agreement because rare verb tags weigh as much as `N`.
With 342 tokens the sample is small, so the tagger's macro F1 on it is noisy and should be read together with the WIC test results (5.1).

**Tagger result.** On the hand-tagged GPAC sample the tagger reaches 60.8% accuracy (56.8% without punctuation), against 79.2% on WIC test. The drop comes almost entirely
from unknown words: on known words GPAC accuracy (0.887) matches WIC test (0.885), but 45.6% of GPAC tokens are unknown to the model (16.5% on WIC test), and these are
tagged correctly only 27.6% of the time. This is the domain shift from WIC news to GPAC's mixed web text (dialogue, poetry, religious writing), discussed in 5.4.


### 5.4 Error analysis

The full analysis is in `report/error_analysis.md` (generated by `src/error_analysis.py`). Summary for the WIC test errors (4,549 of 21,819 tokens):

| Primary cause | Errors | Share |
|---|--:|--:|
| Unknown word | 2,453 | 53.9% |
| Ambiguous word (several training tags) | 1,189 | 26.1% |
| Attachment (preposition or conjunction) | 460 | 10.1% |
| Context override (baseline right, HMM wrong) | 272 | 6.0% |
| Other | 128 | 2.8% |
| Rare tag | 39 | 0.9% |
| Tokenisation | 8 | 0.2% |

Only 3.6% of sentences (31 of 853) are tagged entirely correctly; 94% contain at least one unknown word. The analysis also covers each of the seven causes asked for in the specification
(ambiguity, unknown words, domain shift, rare tags, the first-order limit, tokenisation, smoothing) with analysed examples, and ends with improvement suggestions.

## 6. Conclusion

**Findings.** A first-order HMM with add-alpha smoothing reaches 79.2% token accuracy on WIC test (77.7% without punctuation), which is statistically indistinguishable from a most-frequent-tag baseline (79.0%; McNemar p = 0.51), and it is worse on known words.
Unknown words (16.5% of test tokens, 43% of GPAC tokens) are the main problem and account for 54% of the errors; a simple unknown-word model based on first and last letters raises accuracy to 84.7% and unknown-word accuracy from 32% to 65%.
The most common remaining errors are between a tag and its attached-preposition variant, and rare fused tags are almost never tagged correctly. The Viterbi implementation is verified against brute force, and the whole pipeline is reproducible with one command.

**Limitations.** First-order context only; a single `<UNK>` in the required model; WIC is small (165,000 training tokens) and from news only, so the domain shift to GPAC is large; the tagset fuses morphological information into the tag;
preprocessing split 5,418 multi-word tokens by copying tags; punctuation attached to words inside WIC tokens is not split in the training data although the tokenizer splits it on new text; the manual GPAC sample is small (25 sentences).

**Recommendations.** (1) Richer unknown-word models (more affix classes, chosen on validation). (2) Morphological segmentation of the attached prepositions and conjunctions, so the tag set shrinks and N/NP, V/VP confusions disappear.
(3) A second-order HMM with interpolation. (4) A discriminative tagger (CRF or neural) that uses word shape, affixes and context together. (5) More annotated data, in particular for the rare tags and for non-news domains.
