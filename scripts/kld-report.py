#!/usr/bin/env python3
"""Summarize llama-perplexity / KL-divergence logs into a Markdown table.

Usage:
    kld-report.py run1.log run2.log ...
    kld-report.py --csv out.csv logs/*.log
    kld-report.py --label q4u32 log_q4u32.log

Each log is one `llama-perplexity` run. Fields are taken from the final
"perplexity:" lines and the "KL divergence statistics" block. Missing fields
are left empty so a run that only computed PPL still shows up.

The label defaults to the file name without directory and extension; use
--label (once per input, in order) to override.
"""

import argparse
import csv
import re
import sys
from pathlib import Path


FIELDS = [
    ("ppl",        "PPL"),
    ("ppl_base",   "PPL base"),
    ("mean_kld",   "Mean KLD"),
    ("median_kld", "Median KLD"),
    ("tail_kld",   "99.9% KLD"),
    ("es99",       "ES 99% KLD"),
    ("es999",      "ES 99.9% KLD"),
    ("rms_dp",     "RMS dp %"),
    ("tail_p",     "99.9% top p %"),
    ("same_top_p", "Same top p %"),
]

# the logs are prefixed with "<time> I ", so match anywhere in the line
PATTERNS = {
    "ppl":        re.compile(r"Final estimate: PPL\s*=\s*([0-9.]+)"),
    "ppl_base":   re.compile(r"Mean PPL\(base\)\s*:\s*([0-9.]+)"),
    "mean_kld":   re.compile(r"Mean\s+KLD:\s*([0-9.]+)"),
    "median_kld": re.compile(r"Median\s+KLD:\s*([0-9.]+)"),
    "tail_kld":   re.compile(r"(?<!ES )99\.9%\s+KLD:\s*([0-9.]+)"),
    "es99":       re.compile(r"ES\s+99\.0%\s+KLD:\s*([0-9.]+)"),
    "es999":      re.compile(r"ES\s+99\.9%\s+KLD:\s*([0-9.]+)"),
    "rms_dp":     re.compile(r"RMS\s+[^\s:]+\s*:\s*([0-9.]+)"),
    "tail_p":     re.compile(r"99\.9%\s+(?!KLD\b)[^\s:]+\s*:\s*([0-9.]+)"),
    "same_top_p": re.compile(r"Same top p:\s*([0-9.]+)"),
}


def read_text(path: Path) -> str:
    raw = path.read_bytes()
    # PowerShell redirects are UTF-16 on Windows, everything else is UTF-8
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def parse(path: Path) -> dict:
    text = read_text(path)
    out = {}
    for key, rx in PATTERNS.items():
        m = rx.search(text)
        if m:
            out[key] = float(m.group(1))
    return out


def fmt(value) -> str:
    return "" if value is None else f"{value:.6f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+", type=Path)
    ap.add_argument("--label", action="append", default=None)
    ap.add_argument("--csv", type=Path, default=None)
    args = ap.parse_args()

    labels = args.label or []
    if labels and len(labels) != len(args.logs):
        print("error: --label must be given once per log or not at all", file=sys.stderr)
        return 2

    rows = []
    for i, log in enumerate(args.logs):
        if not log.is_file():
            print(f"warning: {log} not found", file=sys.stderr)
            continue
        label = labels[i] if labels else log.stem
        rows.append((label, parse(log)))

    if not rows:
        print("error: no logs parsed", file=sys.stderr)
        return 1

    header = ["config"] + [title for _, title in FIELDS]
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join(["---"] * len(header)) + "|")
    for label, data in rows:
        cells = [label] + [fmt(data.get(key)) for key, _ in FIELDS]
        print("| " + " | ".join(cells) + " |")

    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            for label, data in rows:
                w.writerow([label] + [data.get(key, "") for key, _ in FIELDS])
        print(f"\nwrote {args.csv}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
