"""One command that rebuilds everything from the raw corpora.

    python3 src/run_all.py

Steps run in dependency order. All random choices use fixed seeds, so every reported
number is reproduced exactly. The model is trained from scratch (tune.py chooses alpha
and k on the validation set, then trains the final model on the training set only).
The log of the whole run is saved to outputs/run_log.txt.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
GPAC = ROOT / "data" / "raw" / "GPAC.txt"
WIC = ROOT / "data" / "raw" / "wic.vert.gz"

# (title, script and arguments, kind): kind "required" stops the run on failure,
# "optional" only prints a warning, "gpac" is skipped when GPAC.txt is missing.
STEPS = [
    ("Check Viterbi against brute force", ["test_viterbi.py"], "required"),
    ("Task 1: preprocess WIC and split by article", ["preprocess.py"], "required"),
    ("Task 2: choose alpha and k on validation, train the final model", ["tune.py"], "required"),
    ("Task 3: worked example, underflow demo, sample tagging", ["worked_example.py"], "required"),
    ("Validation checks: spelling fold", ["fold_check.py"], "required"),
    ("Validation checks: HMM vs baseline on known words", ["diagnose_val.py"], "required"),
    ("Task 5: evaluate on the WIC test set", ["evaluate.py"], "required"),
    ("Task 6: sample and tag GPAC sentences", ["gpac_apply.py"], "gpac"),
    ("Task 6: score the manually tagged GPAC sample", ["gpac_eval.py", "--single"], "optional"),
    ("Task 7: error analysis tables", ["error_analysis.py"], "required"),
]


def main():
    if not WIC.exists():
        raise SystemExit(f"Missing {WIC}. Put wic.vert.gz in data/raw/ first.")
    log_path = ROOT / "outputs" / "run_log.txt"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    warnings = []

    with open(log_path, "w", encoding="utf-8") as log:
        def say(text=""):
            print(text, flush=True)
            log.write(text + "\n")

        for number, (title, command, kind) in enumerate(STEPS, 1):
            say(f"\n[{number}/{len(STEPS)}] {title}")
            say("-" * 70)
            if kind == "gpac" and not GPAC.exists():
                say(f"SKIPPED: {GPAC} not found.")
                warnings.append(title)
                continue
            step_start = time.time()
            process = subprocess.Popen(
                [sys.executable, str(SRC / command[0]), *command[1:]], cwd=ROOT,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
            for line in process.stdout:
                say(line.rstrip("\n"))
            process.wait()
            say(f"(took {time.time() - step_start:.0f} s)")
            if process.returncode != 0:
                if kind == "optional":
                    say("WARNING: this step failed (it needs your manual annotation); "
                        "continuing.")
                    warnings.append(title)
                else:
                    say(f"FAILED: {title}")
                    raise SystemExit(process.returncode)

        say("\n" + "=" * 70)
        say(f"Done in {time.time() - started:.0f} s.")
        if warnings:
            say("Steps skipped or with warnings: " + "; ".join(warnings))
        say(f"Log saved to {log_path}")


if __name__ == "__main__":
    main()