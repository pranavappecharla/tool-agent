"""Turn Markdown or LaTeX that a model slips into its answer into plain terminal text."""

import re

_LATEX = {r"\times": "×", r"\cdot": "·", r"\div": "÷", r"\approx": "≈", r"\le": "≤", r"\ge": "≥"}


def to_plain(text: str) -> str:
    for cmd, symbol in _LATEX.items():
        text = re.sub(re.escape(cmd) + r"(?![a-zA-Z])", symbol, text)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)          # **bold**
    text = re.sub(r"__(.+?)__", r"\1", text)              # __bold__
    text = re.sub(r"`([^`]+)`", r"\1", text)              # `code`
    text = re.sub(r"^(\s*)[*+] ", r"\1- ", text, flags=re.M)  # * bullets -> -
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.M)    # # headings
    text = re.sub(r"(?<=[\d)])\$(?!\d)", "", text)        # closing $ of inline math, e.g. "12$"
    return text
