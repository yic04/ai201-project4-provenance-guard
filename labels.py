"""Transparency label generator.

Maps the aggregator's decision (variant + confidence) to the exact plain-language
label a reader sees. The three variants are defined verbatim in planning.md §3.

Rules (planning.md §3): confidence is shown as a plain word, never a bare
decimal; no label is phrased as a verdict/accusation; the AI and uncertain
variants always surface the appeal path.
"""

_LABEL_TEXT = {
    "likely_ai": (
        "Likely AI-generated. Multiple independent signals strongly agree this "
        "text was produced by an AI system. This is an automated estimate, not a "
        "certainty — if you wrote this yourself, you can appeal this result."
    ),
    "likely_human": (
        "Likely written by a person. Our signals agree this text shows the markers "
        "of human writing. This is an automated estimate, not a guarantee."
    ),
    "uncertain": (
        "Inconclusive. Our signals disagree, or the text was too short to judge "
        "reliably, so we are not making a determination either way. If a label was "
        "applied to your work in error, you can appeal."
    ),
}

# Plain-language confidence word shown to non-technical readers.
_CONFIDENCE_WORD = {
    "likely_ai": "high",
    "likely_human": "high",
    "uncertain": "inconclusive",
}


def generate_label(variant: str, confidence: float) -> dict:
    """Return the transparency label for a decision variant.

    `variant` is one of "likely_ai" | "likely_human" | "uncertain" (from the
    confidence aggregator). `confidence` is included for the structured response
    but the user-facing text uses the plain word, not the decimal.
    """
    if variant not in _LABEL_TEXT:
        variant = "uncertain"
    return {
        "variant": variant,
        "confidence_level": _CONFIDENCE_WORD[variant],
        "text": _LABEL_TEXT[variant],
    }
