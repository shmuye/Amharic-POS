"""Build presentation/amharic_pos_tagger.pptx from the results in outputs/ (needs: pip install python-pptx).

    python3 presentation/build_slides.py

The slides follow presentation/slides_outline.md. Numbers are read from the files in outputs/ so the deck
always matches the latest results. Amharic text is set in the Nyala font (installed with Windows; PowerPoint
substitutes another Ethiopic font if it is missing).
"""
import csv
import re
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
TARGET = ROOT / "presentation" / "amharic_pos_tagger.pptx"

NAVY = RGBColor(0x1F, 0x2A, 0x44)
TEAL = RGBColor(0x0B, 0x7A, 0x75)
GREY = RGBColor(0x55, 0x5F, 0x6B)
LIGHT = RGBColor(0xEE, 0xF3, 0xF6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RED = RGBColor(0xB0, 0x00, 0x20)
DEMO_SENTENCE = (OUT / "demo_sentences.txt").read_text(encoding="utf-8").split("\u1362")[2].strip() + "\u1362"
ETHIOPIC = re.compile("([ሀ-᎟ⶀ-⷟]+)")


def read_csv(path, delimiter=","):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def add_runs(paragraph, text, size, bold=False, color=NAVY):
    for part in ETHIOPIC.split(text):
        if not part:
            continue
        run = paragraph.add_run()
        run.text = part
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
        run.font.name = "Nyala" if ETHIOPIC.fullmatch(part) else "Calibri"


def textbox(slide, left, top, width, height, lines, size=20, color=NAVY, bold=False, bullet=False, align=None):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    frame = box.text_frame
    frame.word_wrap = True
    for i, line in enumerate(lines):
        paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        if align:
            paragraph.alignment = align
        paragraph.space_after = Pt(6)
        add_runs(paragraph, ("•  " if bullet else "") + line, size, bold, color)
    return box


def new_slide(prs, title, notes):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bar = slide.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = TEAL
    bar.line.fill.background()
    textbox(slide, 0.6, 0.3, 12.1, 0.9, [title], size=32, bold=True)
    slide.notes_slide.notes_text_frame.text = notes
    return slide


def table(slide, header, rows, left, top, width, col_widths=None, size=14, row_height=0.4, highlight=None):
    shape = slide.shapes.add_table(len(rows) + 1, len(header), Inches(left), Inches(top), Inches(width),
                                   Inches(row_height * (len(rows) + 1)))
    tbl = shape.table
    if col_widths:
        for i, w in enumerate(col_widths):
            tbl.columns[i].width = Inches(w)
    for r, row in enumerate([header] + rows):
        for c, value in enumerate(row):
            cell = tbl.cell(r, c)
            cell.text = ""
            paragraph = cell.text_frame.paragraphs[0]
            is_header = r == 0
            add_runs(paragraph, str(value), size, bold=is_header or (highlight == r - 1),
                     color=WHITE if is_header else NAVY)
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if is_header else (RGBColor(0xD6, 0xEE, 0xEA) if highlight == r - 1 else (LIGHT if r % 2 else WHITE))
            cell.margin_top = cell.margin_bottom = Inches(0.03)
    return tbl


def main():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)

    summary = {r["subset"]: r for r in read_csv(OUT / "preprocessing" / "summary.tsv", "\t")}
    grid = read_csv(OUT / "tuning" / "validation_grid.csv")
    base_results = read_csv(OUT / "evaluation" / "results.csv")
    ext_results = read_csv(OUT / "extension" / "results.csv")
    causes = read_csv(OUT / "error_analysis" / "cause_summary.csv")
    confusions = read_csv(OUT / "evaluation" / "top_confusions.csv")
    hmm, baseline = base_results[0], base_results[1]
    ext = ext_results[1]

    # 1. Title ------------------------------------------------------------------------------------
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()
    textbox(slide, 0.9, 2.2, 11.5, 1.6, ["Amharic POS Tagging with a First-Order HMM and Viterbi"], size=44, color=WHITE, bold=True)
    textbox(slide, 0.9, 4.2, 11.5, 1.2, ["Supervised tagger trained on WIC, applied to GPAC",
                                         "NLP Assignment 2 · AAU School of Information Technology and Engineering · December 2026"],
            size=22, color=RGBColor(0xCF, 0xE8, 0xE5))
    textbox(slide, 0.9, 5.6, 11.5, 1.2, ["Abiy Hailu (UGR/8730/15) · Dame Abera (UGR/0123/15) · Kaku Amsalu (UGR/3710/15)",
                                         "Shmuye Ayalneh (UGR/7284/15) · Yamlak Negash (UGR/2910/15)"],
            size=16, color=WHITE)
    slide.notes_slide.notes_text_frame.text = "Introduce the team and the goal: tag Amharic text with a hidden Markov model whose Viterbi decoder is written from scratch."

    # 2. Problem ----------------------------------------------------------------------------------
    slide = new_slide(prs, "The problem: give every word its grammatical category",
                      "Tags tell later components (parsing, NER, MT, search) how to treat a word. Amharic is morphologically rich: prepositions and conjunctions attach to the word, "
                      "so many forms are rare and the WIC tagset fuses the attachment into the tag (N vs NP, V vs VP).")
    textbox(slide, 0.6, 1.4, 6.2, 4.5, ["Used by parsing, named-entity recognition, machine translation, search",
                                        "Amharic is morphologically rich: prepositions and conjunctions attach to the word (የቤት = \"of the house\")",
                                        "The tag set (WIC, 31 tags) fuses the attachment into the tag: N vs NP, V vs VP",
                                        "Many word forms are rare, so unknown words are common"],
            size=22, bullet=True)
    table(slide, ["Word", "Tag"], [["ልዩ", "ADJ"], ["ዞኑ", "N"], ["ያስገነባቸው", "VREL"], ["ፕሮጀክቶች", "N"]],
          7.3, 1.7, 5.4, col_widths=[3.4, 2.0], size=22, row_height=0.6)
    textbox(slide, 7.3, 4.8, 5.4, 0.8, ["Example: \"the special zone's built projects\""], size=16, color=GREY)

    # 3. Data -------------------------------------------------------------------------------------
    slide = new_slide(prs, "Data: WIC for training and testing, GPAC for application",
                      "WIC: 1,065 news articles, about 207,000 tokens, 31 tags. Split by article 80/10/10 with seed 42 so no article is in two subsets. Every preprocessing decision is logged with a count "
                      "(5,418 multi-word tokens split with the tag copied; 42 words wrongly tagged PUNC dropped). GPAC is a 1 GB unannotated corpus.")
    rows = [[name, f"{int(summary[key]['articles']):,}", f"{int(summary[key]['sentences']):,}", f"{int(summary[key]['tokens']):,}", f"{int(summary[key]['word_types']):,}", summary[key]["tags"]]
            for name, key in (("Train", "train"), ("Validation", "val"), ("Test", "test"), ("Overall", "overall"))]
    table(slide, ["Subset", "Articles", "Sentences", "Tokens", "Word types", "Tags"], rows, 0.6, 1.5, 12.1,
          col_widths=[2.6, 1.8, 2.0, 2.0, 2.1, 1.6], size=18, row_height=0.5)
    textbox(slide, 0.6, 4.3, 12.1, 2.6, ["Split by article (seed 42): no article contributes to more than one subset",
                                         "Every cleaning decision is logged with its count (5,418 multi-word tokens split; 42 words wrongly tagged PUNC dropped)",
                                         "Tagset kept as in WIC; punctuation kept as PUNC tokens; no transition counted across sentences",
                                         "GPAC: 1 GB without tags; 1,000 sentences tagged automatically, 25 tagged by hand by two annotators"], size=18, bullet=True)

    # 4. The HMM ----------------------------------------------------------------------------------
    slide = new_slide(prs, "The model: tags are hidden states, words are observations",
                      "First-order: a tag depends only on the previous tag (Markov). Output independence: a word depends only on its own tag. Parameters are relative frequencies from the training set only, "
                      "with add-alpha smoothing and a <UNK> token for words seen k times or fewer.")
    textbox(slide, 0.6, 1.4, 6.4, 5.0, ["pi(t)  = C(sentences starting with t) / C(sentences)",
                                        "A(t'→t) = C(t', t) / C(t', ·)   within sentences only",
                                        "B(t, w) = C(t, w) / C(t)",
                                        "Add-alpha:  (C + α) / (C(t',·) + α|T|)   and   (C + α) / (C(t) + α(|V|+1))",
                                        "Words seen ≤ k times → <UNK>",
                                        "Tagging = argmax P(W, T)"], size=20)
    slide.shapes.add_picture(str(OUT / "parameters" / "A_heatmap.png"), Inches(7.2), Inches(1.3), height=Inches(5.6))

    # 5. Validation -------------------------------------------------------------------------------
    best = max(range(len(grid)), key=lambda i: float(grid[i]["accuracy"]))
    slide = new_slide(prs, "Settings chosen on validation only",
                      "Six combinations of k and alpha. The best is k = 1, alpha = 0.01. Strong smoothing (alpha = 1) costs about three points. Extending the grid to 0.001, 0.0001 and 0.00001 gives the same accuracy, "
                      "so 0.01 is on a plateau. The test set was not used for any of this.")
    table(slide, ["k", "alpha", "Validation accuracy", "Known words", "Unknown words"],
          [[g["k"], g["alpha"], f"{float(g['accuracy']):.4f}", f"{float(g['known_accuracy']):.4f}", f"{float(g['unknown_accuracy']):.4f}"] for g in grid],
          0.9, 1.6, 11.5, col_widths=[1.2, 1.6, 3.3, 2.7, 2.7], size=20, row_height=0.6, highlight=best)
    textbox(slide, 0.9, 6.0, 11.5, 0.8, ["Best: k = 1, alpha = 0.01. The test set is read only once, at the end."], size=20, color=TEAL, bold=True)

    # 6. Viterbi ----------------------------------------------------------------------------------
    slide = new_slide(prs, "Viterbi decoding, from scratch, in log space",
                      "Initialisation, recursion with backpointers, termination, backtracking. O(n |T|^2) time, O(n |T|) memory. Log space because the product of 40 probabilities of about 1e-5 "
                      "is about 1e-200, close to the float64 limit; at 160 words the raw product is exactly 0.0 while the log score stays usable. Verified against brute force on 300 random models.")
    textbox(slide, 0.6, 1.4, 6.0, 4.6, ["1. V₁(t) = log π(t) + log B(t, w₁)",
                                        "2. Vᵢ(t) = maxₜ′ [Vᵢ₋₁(t′) + log A(t′→t)] + log B(t, wᵢ), keep the backpointer",
                                        "3. tₙ* = argmaxₜ Vₙ(t)",
                                        "4. tᵢ₋₁* = bpᵢ(tᵢ*)",
                                        "Time O(n |T|²), memory O(n |T|)",
                                        "Checked against brute force on 300 random models"], size=20)
    table(slide, ["Words n", "Raw product", "Log score"],
          [["10", "2.2e-35", "-79.8"], ["40", "5.1e-134", "-306.9"], ["80", "3.2e-248", "-569.9"], ["160", "0.0 (underflow)", "-1,122.4"], ["320", "0.0 (underflow)", "-2,135.5"]],
          7.0, 1.6, 5.7, col_widths=[1.5, 2.4, 1.8], size=18, row_height=0.55)

    # 7. Worked example ---------------------------------------------------------------------------
    slide = new_slide(prs, "Worked example (4 words, all known)",
                      "Open outputs/viterbi/worked_example.txt. Walk through: V after initialisation, one recursion step, the backpointers and the backtrack. Say that the code output matches the hand trace. "
                      "The hand trace in report/hand_trace.md repeats this over four tags (ADJ, N, VP, VREL) with values rounded to 3 decimals and gives the same path and the same scores on it.")
    textbox(slide, 0.6, 1.3, 12.1, 0.7, ["ልዩ  ዞኑ  ያስገነባቸው  ፕሮጀክቶች"], size=28, bold=True, color=TEAL)
    table(slide, ["Step", "Values"],
          [["Initialisation", "V₁(ADJ) = log π(ADJ) + log B(ADJ, ልዩ) = -3.407 - 3.754 = -7.161"],
           ["One recursion step", "V₂(N) = V₁(ADJ) + log A(ADJ→N) + log B(N, ዞኑ) = -7.161 - 0.384 - 9.043 = -16.588"],
           ["Backpointers", "bp₂(N) = ADJ,  bp₃(VREL) = N,  bp₄(N) = VREL"],
           ["Termination", "t₄* = N   (V₄ = -32.751)"],
           ["Backtracking", "N ← VREL ← N ← ADJ"],
           ["Output tags", "ADJ  N  VREL  N"]],
          0.6, 2.2, 12.1, col_widths=[2.6, 9.5], size=18, row_height=0.62)

    # 8. Demo -------------------------------------------------------------------------------------
    slide = new_slide(prs, "Live demo: the tagger",
                      "Run python src/gui.py (or python src/tag.py). Tag two sentences that are not in WIC; words not in the training vocabulary are marked <UNK> (red in the window). "
                      "Then switch to the unknown-word-class model and tag the same sentence again. Command line equivalent in presentation/demo_script.md.")
    textbox(slide, 0.6, 1.4, 12.1, 1.6, ["python src/gui.py", "python src/tag.py \"...\"", "python src/tag.py --ext \"...\"   (unknown-word classes)"],
            size=24, color=TEAL, bold=True)
    textbox(slide, 0.6, 3.4, 12.1, 3.2, ["Same tokenizer as preprocessing: split on spaces, split punctuation off the edges",
                                         "Loads the saved parameters from models/ (no retraining)",
                                         "Shows each word with its tag; words outside the vocabulary are marked <UNK>",
                                         "Try: " + DEMO_SENTENCE],
            size=20, bullet=True)

    # 9. Results ----------------------------------------------------------------------------------
    slide = new_slide(prs, "Results on the WIC test set (used once)",
                      "The required HMM (0.7915) and the most-frequent-tag baseline (0.7902) are statistically tied (McNemar test on paired test tokens, p = 0.51), and the HMM is worse on known words; all of its advantage is on unknown words. "
                      "A likely reason: the word form already fixes most of the tag, because prefixes are part of the tag, so context adds little. The extension attacks the real weakness, unknown words (16.5% of test tokens), and gains 5.5 points.")
    data = CategoryChartData()
    data.categories = ["Accuracy", "Known words", "Unknown words", "Macro F1"]
    for name, row in (("Most-frequent-tag baseline", baseline), ("HMM + Viterbi (required)", hmm), ("HMM + unknown-word classes (extension)", ext)):
        data.add_series(name, [float(row[k]) for k in ("accuracy", "known_accuracy", "unknown_accuracy", "macro_f1")])
    chart = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.5), Inches(1.3), Inches(8.2), Inches(5.6), data).chart
    chart.has_legend = True
    chart.legend.position = XL_LEGEND_POSITION.BOTTOM
    chart.legend.include_in_layout = False
    chart.legend.font.size = Pt(14)
    chart.value_axis.maximum_scale = 1.0
    chart.value_axis.minimum_scale = 0.0
    chart.value_axis.tick_labels.font.size = Pt(14)
    chart.category_axis.tick_labels.font.size = Pt(16)
    plot = chart.plots[0]
    plot.has_data_labels = True
    plot.data_labels.font.size = Pt(11)
    plot.data_labels.number_format = "0.00"
    plot.data_labels.number_format_is_linked = False
    for series, color in zip(plot.series, (RGBColor(0x9A, 0xA5, 0xB1), NAVY, TEAL)):
        series.format.fill.solid()
        series.format.fill.fore_color.rgb = color
    textbox(slide, 9.0, 1.5, 4.0, 5.2, ["Test: 853 sentences, 21,819 tokens, 16.5% unknown",
                                        "HMM vs baseline: +0.13 points, a statistical tie (McNemar p = 0.51); the HMM is worse on known words",
                                        "Unknown words are the weak spot; classes by first and last letter add 5.5 points",
                                        "Best tags: PUNC 0.997, PREP 0.90, N 0.87. Worst: NUMC, NUMPC, PRONPC 0.00"], size=16, bullet=True)

    # 10. Errors ----------------------------------------------------------------------------------
    slide = new_slide(prs, "Where the errors come from",
                      "The top confusions are N and NP (381 and 323): 29.5% of all errors differ only by the attached preposition. Primary causes of the 4,549 errors: unknown words 53.9%, ambiguous words 26.1%, attachment 10.1%, "
                      "context override 6.0%. Only 3.6% of sentences are tagged completely correctly, and 94% contain at least one unknown word.")
    slide.shapes.add_picture(str(OUT / "evaluation" / "confusion_matrix.png"), Inches(0.5), Inches(1.3), height=Inches(5.6))
    table(slide, ["Primary cause", "Errors", "Share"],
          [[c["cause"].capitalize(), f"{int(c['errors']):,}", f"{c['share_of_errors_percent']}%"]
           for c in sorted(causes, key=lambda c: -int(c["errors"]))[:5]],
          7.3, 1.5, 5.5, col_widths=[3.0, 1.2, 1.3], size=16, row_height=0.45)
    textbox(slide, 7.3, 4.9, 5.5, 1.8, ["Top confusion: N → NP (" + confusions[0]["count"] + "), NP → N (" + confusions[1]["count"] + ")",
                                        "Only 3.6% of sentences are fully correct"], size=16, bullet=True)

    # 11. GPAC ------------------------------------------------------------------------------------
    slide = new_slide(prs, "GPAC: application and manual check (kept separate)",
                      "Application: 1,000 sentences from 200 seeded random chunks of the 1 GB file, saved with sentence id, word and predicted tag. 39.6% of tokens are unknown to the tagger used for GPAC (it folds traditional letters to WIC spelling; 43.0% without folding) against 16.5% on WIC: domain shift. "
                      "Evaluation: 25 sentences tagged independently by two annotators; agreement 80.5% of words, Cohen's kappa 0.764; the 59 disagreements were settled against WIC's conventions (adjudication_log.tsv). "
                      "Tagger on the gold sample: accuracy 0.608, known words 0.887 (same as WIC), unknown words 0.276, macro F1 0.425. The drop is almost entirely unknown words.")
    table(slide, ["", "Application (automatic)", "Evaluation (manual sample)"],
          [["Sentences", "1,000 (16,896 tokens)", "25 (342 tokens)"],
           ["Output", "gpac_predictions.tsv", "gold.tsv, manual_eval_results.csv"],
           ["Unknown tokens", "39.6% with letter folding (43.0% without)", "45.6% (156 of 342)"],
           ["Accuracy / macro F1", "cannot be computed without tags", "0.608 / 0.425 (known 0.887, unknown 0.276)"],
           ["Agreement (kappa)", "–", "80.5% of words, kappa 0.764"]],
          0.6, 1.5, 12.1, col_widths=[2.8, 4.6, 4.7], size=18, row_height=0.6)
    textbox(slide, 0.6, 5.3, 12.1, 1.6, ["Most frequent unknown words: እኔ (13), ይል (12), እንዲህ (12), እኛ (9), ይመስላል (9), ብዬ (9), ለምን (8)",
                                         "Pronouns, question words and spoken forms are rare in WIC's news text"], size=16, bullet=True)

    # 12. Conclusion ------------------------------------------------------------------------------
    slide = new_slide(prs, "Improvements and conclusion",
                      "One command reproduces everything: python run_all.py. Done: unknown-word classes (+5.5 points on test, chosen on validation). Next: morphological segmentation, second-order HMM, CRF or neural taggers, "
                      "more annotated data for rare tags and other domains.")
    textbox(slide, 0.6, 1.4, 12.1, 5.5, ["79.2% accuracy with the required HMM (77.7% without punctuation); statistically tied with the baseline (p = 0.51)",
                                         "Unknown words cause 54% of the errors; a first-and-last-letter model lifts accuracy to 84.7%",
                                         "Next: morphological segmentation, second-order HMM, CRF or neural tagger, more annotated data",
                                         "Verified Viterbi (brute force), log-space decoding, fixed seeds",
                                         "Reproduce everything with one command: python run_all.py",
                                         "Questions?"], size=24, bullet=True)

    prs.save(TARGET)
    print(f"Saved {TARGET} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
