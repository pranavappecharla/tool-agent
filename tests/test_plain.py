from agent.plain import to_plain
from agent.tools import calculator


def test_strips_markdown_and_latex():
    raw = ("* **NVDA** is trading at **$141.85 USD**.\n"
           "* 12 shares cost **$1,702.20** (calculated as $141.85 \\times 12$).")
    assert to_plain(raw) == ("- NVDA is trading at $141.85 USD.\n"
                             "- 12 shares cost $1,702.20 (calculated as $141.85 × 12).")


def test_keeps_dollar_amounts():
    assert to_plain("It costs $20 or $5.50.") == "It costs $20 or $5.50."


def test_calculator_rounds_float_noise():
    assert calculator("12 * 141.85")["result"] == 1702.2
