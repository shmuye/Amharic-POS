"""Task 4 (GUI): a small window around the saved tagger. Uses only tkinter from the standard library.

Type or paste an Amharic sentence, press "Tag" (or Ctrl+Enter). Each word is shown beside its
predicted tag; words that are not in the training vocabulary are marked <UNK> and shown in red.
The tokenizer and Viterbi code are the same as in the command-line tool (src/tag.py).

    python3 src/gui.py

The "unknown-word classes" box switches to the optional extension model (models/ext/), which exists
after `python3 src/extension.py` has been run.
"""
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

from tokenizer import split_sentences
from train import load_model
from viterbi import Tagger

ETHIOPIC_FONTS = ("Nyala", "Ebrima", "Noto Sans Ethiopic", "Abyssinica SIL", "Noto Serif Ethiopic")
SAMPLE = "በመንደራችን የሚገኘው አዲሱ የጤና ጣቢያ ለነዋሪዎች እርዳታ እየሰጠ ነው።"


def load_taggers():
    """Return {name: tagger}. The extension is included only if its model file exists."""
    taggers = {"HMM + Viterbi (required model)": Tagger(fold=True)}
    try:
        from extension import EXT_DIR, ExtTagger
        taggers["HMM + Viterbi + unknown-word classes"] = ExtTagger(load_model(EXT_DIR), fold=True)
    except (FileNotFoundError, OSError):
        pass
    return taggers


def tag_text(tagger, text):
    """List of (word, tag, is_unknown) over all sentences of the text, with None as a separator."""
    rows = []
    for words in split_sentences(text):
        if rows:
            rows.append(None)
        rows.extend(tagger.tag(words))
    return rows


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Amharic POS tagger (HMM + Viterbi)")
        self.geometry("760x600")
        self.taggers = load_taggers()

        available = set(tkfont.families())
        name = next((f for f in ETHIOPIC_FONTS if f in available), tkfont.nametofont("TkDefaultFont").actual("family"))
        self.text_font = (name, 15)

        top = ttk.Frame(self, padding=10)
        top.pack(fill="x")
        ttk.Label(top, text="Amharic sentence:").pack(anchor="w")
        self.entry = tk.Text(top, height=4, wrap="word", font=self.text_font)
        self.entry.pack(fill="x", pady=4)
        self.entry.insert("1.0", SAMPLE)
        self.entry.bind("<Control-Return>", lambda _e: (self.run(), "break")[1])

        bar = ttk.Frame(top)
        bar.pack(fill="x")
        ttk.Button(bar, text="Tag", command=self.run).pack(side="left")
        ttk.Button(bar, text="Clear", command=self.clear).pack(side="left", padx=6)
        self.model_name = tk.StringVar(value=next(iter(self.taggers)))
        if len(self.taggers) > 1:
            ttk.Label(bar, text="Model:").pack(side="left", padx=(16, 4))
            ttk.Combobox(bar, textvariable=self.model_name, values=list(self.taggers), state="readonly",
                         width=38).pack(side="left")

        style = ttk.Style(self)
        style.configure("Amharic.Treeview", font=self.text_font, rowheight=30)
        self.table = ttk.Treeview(self, columns=("word", "tag", "unk"), show="headings", style="Amharic.Treeview")
        for column, title, width in (("word", "Word", 360), ("tag", "Predicted tag", 160), ("unk", "Unknown", 100)):
            self.table.heading(column, text=title)
            self.table.column(column, width=width)
        self.table.tag_configure("unknown", foreground="#b00020")
        self.table.pack(fill="both", expand=True, padx=10, pady=(0, 4))
        self.status = ttk.Label(self, text="", padding=(10, 0, 10, 8))
        self.status.pack(fill="x")
        self.run()

    def clear(self):
        self.entry.delete("1.0", "end")
        self.table.delete(*self.table.get_children())
        self.status.config(text="")

    def run(self):
        text = self.entry.get("1.0", "end").strip()
        self.table.delete(*self.table.get_children())
        if not text:
            self.status.config(text="Type a sentence first.")
            return
        rows = tag_text(self.taggers[self.model_name.get()], text)
        words = unknown = 0
        for row in rows:
            if row is None:
                self.table.insert("", "end", values=("", "", ""))
                continue
            word, tag, is_unknown = row
            words += 1
            unknown += is_unknown
            self.table.insert("", "end", values=(word, tag, "<UNK>" if is_unknown else ""),
                              tags=("unknown",) if is_unknown else ())
        self.status.config(text=f"{words} tokens, {unknown} mapped to <UNK> "
                                f"({100 * unknown / max(words, 1):.0f}%).")


if __name__ == "__main__":
    App().mainloop()
