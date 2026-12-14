# Live demo script (about 4 minutes)

Run everything from the repository root. Open a terminal and `outputs/viterbi/worked_example.txt` in an editor before you start.
Have a screenshot of each step as a fallback in case the machine fails.

## 0. Before the talk

```bash
pip install -r requirements.txt
python run_all.py --skip-gpac      # only if outputs/ or models/ are missing; takes about a minute
python src/test_viterbi.py         # prints: OK: Viterbi found the best score on 300 random models.
```

## 1. Worked Viterbi example (about 1.5 minutes)

Open `outputs/viterbi/worked_example.txt`. Sentence: `ልዩ ዞኑ ያስገነባቸው ፕሮጀክቶች`.

1. Section 1: the pi values and the emission values give V_1 for each tag.
2. Section 3: pick one row of the recursion, for example position 2, tag `N` from predecessor `ADJ`:
   `V_1(ADJ) + log A(ADJ -> N) + log B(N, ዞኑ) = -7.161 - 0.384 - 9.043 = -16.588`.
3. The backpointer table and the backtrack give the final tags.
4. Run `python src/worked_example.py --sentence "ልዩ ዞኑ ያስገነባቸው ፕሮጀክቶች"` to show the output is reproduced.
5. Point to the underflow table at the end of the file: the raw product is 0.0 for 160 words, the log score is -1,122.4.

## 2. The tagger (about 2 minutes)

```bash
python src/gui.py
```

1. Paste `በመንደራችን የሚገኘው አዲሱ የጤና ጣቢያ ለነዋሪዎች እርዳታ እየሰጠ ነው።` and press Tag: words that are not in the training vocabulary are marked `<UNK>` (red).
2. Paste a second sentence that is not in WIC, for example `ዝናቡ በመጣሉ ገበሬዎቹ ማሳቸውን ለማረስ ተዘጋጅተዋል።`.
3. Switch the model box to "unknown-word classes" and tag the same sentence again; point out the tags of the unknown words.

Command-line equivalent if the window does not open:

```bash
python src/tag.py "ዝናቡ በመጣሉ ገበሬዎቹ ማሳቸውን ለማረስ ተዘጋጅተዋል።"
python src/tag.py --ext "ዝናቡ በመጣሉ ገበሬዎቹ ማሳቸውን ለማረስ ተዘጋጅተዋል።"
```

## 3. Results (30 seconds)

Show `outputs/evaluation/results.csv`, `outputs/extension/results.csv` and `outputs/evaluation/confusion_matrix.png`.
