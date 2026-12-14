# Presentation: Amharic POS tagger (HMM + Viterbi)

The finished deck is `amharic_pos_tagger.pptx` (rebuild with `python presentation/build_slides.py`, needs `pip install python-pptx`).

Deliverable 10 of the specification: a **live demo of the tagger and the worked Viterbi example**. This file is the slide outline with speaker notes;
`demo_script.md` is the step-by-step demo. Every number comes from `outputs/`. Suggested length: 12 to 15 minutes plus questions; split the slides
between members so everyone speaks.

## Slides

**1. Title.** Amharic POS tagging with a first-order HMM and Viterbi. Team members with IDs (Abiy Hailu, Dame Abera, Kaku Amsalu, Shmuye Ayalneh, Yamlak Negash), course, date.

**2. Problem and why it matters.** Tag every word with its category. Used by parsing, NER, MT, search. Amharic is morphologically rich: prepositions and conjunctions attach to words
(`የቤት`), so many word forms are rare. Example sentence with tags (`ልዩ ዞኑ ያስገነባቸው ፕሮጀክቶች`: ADJ N VREL N).

**3. Data.** WIC: 1,065 news articles, 206,584 tokens, 31 tags (about a third are fused tags such as NP, VP). Split by article 80/10/10, seed 42: 6,460 / 772 / 853 sentences. Preprocessing
decisions are logged with counts (5,418 multi-word tokens split; 42 words wrongly tagged PUNC dropped). GPAC: 1 GB unannotated, used for application and a small manual check.

**4. The HMM.** Tags are hidden states, words are observations. pi, A, B by counting; add-alpha smoothing; `<UNK>` for rare words. Show the formulas and the A heatmap (`outputs/parameters/A_heatmap.png`).
Speaker note: first-order = a tag depends only on the previous tag; output independence = a word depends only on its tag.

**5. Choosing settings on validation.** Table of k in {1, 2} and alpha in {1, 0.1, 0.01}: best k = 1, alpha = 0.01 (0.7935). Test set not used. Note: alpha = 1 costs three points.

**6. Viterbi.** The four steps (initialise, recurse with backpointers, terminate, backtrack), complexity O(n |T|^2), log space. Show the underflow table: raw product 0.0 at 160 words, log score -1,122.
Verified against brute force on 300 random models.

**7. Worked example (live).** Open `outputs/viterbi/worked_example.txt` and walk through the 4-word sentence: V after initialisation, one recursion step, the backpointers, the backtrack. Say that the code output
matches the hand trace. The hand trace over four tags is in `report/hand_trace.md`.

**8. Live demo of the tagger.** `python src/gui.py` (or `python src/tag.py`). Tag 2 sentences that are not in WIC, one with an unknown word marked `<UNK>`. Then switch to the extension model and show the difference. See `demo_script.md`.

**9. Results on WIC test.** Table: HMM 0.7915 vs baseline 0.7902 vs extension 0.8465; known 0.885 vs 0.893; unknown 0.319 vs 0.273 (extension 0.652); macro F1 0.567 / 0.551 / 0.615. Say plainly that the transition model adds little here
and why (the word form already fixes most of the tag; see report 5.1). Best and worst tags: PUNC 0.997, PREP 0.90, N 0.87; NUMC / NUMPC / PRONPC 0.00.

**10. Confusions and error analysis.** The top confusions are N and NP (381, 323): 29.5% of errors differ only by the attached preposition. Error causes: unknown words 53.9%, ambiguous words 26.1%, attachment 10.1%, context override 6.0%.
Only 3.6% of sentences are completely correct.

**11. GPAC.** 1,000 sentences tagged (`outputs/gpac/gpac_predictions.tsv`): application. 43.0% of tokens are unknown (16.5% on WIC): domain shift. Manual sample: 25 sentences, two annotators, agreement 80.5% (kappa 0.764); tagger accuracy 0.608, macro F1 0.425 (known words 0.887, unknown 0.276). GPAC uses the letter-folding tagger (39.6% unknown).

**12. Improvements and conclusion.** Unknown-word classes (done: +5.5 points); morphological segmentation; second-order HMM; CRF or neural taggers. One command reproduces everything: `python run_all.py`. Thank you / questions.

## Questions to be ready for

- *Why is the HMM barely better than the baseline?* Known-word accuracy is lower than the baseline and all of the gain is on unknown words; the tag set fuses prefixes into the tag, so the word form mostly decides. Report section 5.1.
- *Why log space?* Underflow (slide 6).
- *Why split by article?* So no article leaks from training into test.
- *How were alpha and k chosen?* On validation only; the test set is scored once.
- *What is the Markov assumption / output independence?* Slide 4.
- *Complexity of Viterbi?* O(n |T|^2) time, O(n |T|) memory.
- *Why are rare tags at 0.00 F1?* A handful of test tokens and very few training examples.
- *What would you do next?* Slide 12.
