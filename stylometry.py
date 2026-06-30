"""Signal B — stylometric analyzer (local, deterministic).

Measures surface-structure statistics and maps them to P(AI) in [0, 1].
See planning.md §1 for the rationale and blind spots.

Output shape (per spec):
    {
        "score":    float in [0, 1]   # P(AI)
        "abstain":  bool              # True when text is too short to judge
        "rationale": str              # plain-language explanation
        "features": dict              # raw feature values, for reviewers
    }
"""

import re
import statistics

# Tunable thresholds. Defaults are reasonable starting points; they are
# validated/adjusted against the labeled fixture set in M4.
MIN_SENTENCES = 3
MIN_WORDS = 35

_SENTENCE_SPLIT = re.compile(r"[.!?]+(?:\s+|$)")
_WORD = re.compile(r"[A-Za-z']+")
_PUNCT_MARKS = set(",;:—–-()\"'!?.")

# Discourse markers over-represented in default LLM prose (hedges, formal
# connectives, "safe" vocabulary). General list, not tuned to any one input.
_MARKER_PHRASES = (
    "it is important to note", "it is worth noting", "it is essential",
    "in conclusion", "in today's", "plays a crucial role", "plays a vital role",
    "delve into", "a testament to", "in the realm of", "paradigm shift",
    "when it comes to", "studies show", "research suggests", "on the other hand",
)
_MARKER_WORDS = frozenset({
    "furthermore", "moreover", "additionally", "consequently", "therefore",
    "however", "transformative", "leverage", "robust", "comprehensive",
    "multifaceted", "underscore", "stakeholders", "essential", "crucial",
    "numerous", "ensure", "foster", "enhance", "facilitate", "utilize",
    "myriad", "pivotal", "significant", "various",
})
_MARKERS_PER_100W_AT_MAX = 8.0  # marker density that saturates the feature


def _clamp(x: float) -> float:
    return max(0.0, min(1.0, x))


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]


def stylometry_signal(text: str) -> dict:
    """Return P(AI) and supporting features for `text`. Abstains on short input."""
    words = _WORD.findall(text.lower())
    sentences = _split_sentences(text)
    n_words = len(words)
    n_sents = len(sentences)

    # Blind spot: short text has no meaningful structural statistics, so we
    # abstain (neutral 0.5) rather than emit a misleading score.
    if n_sents < MIN_SENTENCES or n_words < MIN_WORDS:
        return {
            "score": 0.5,
            "abstain": True,
            "rationale": (
                f"Text too short for reliable stylometry: {n_sents} sentence(s), "
                f"{n_words} word(s) (need >= {MIN_SENTENCES} sentences and "
                f">= {MIN_WORDS} words). Abstaining."
            ),
            "features": {"n_sentences": n_sents, "n_words": n_words},
        }

    # Feature 1 (primary) — burstiness: coefficient of variation of sentence
    # length in words. Low CV = uniform cadence = AI-like. Human prose tends
    # to be bursty (CV ~0.6+); default AI prose is more even (CV ~0.3-0.4).
    sent_lengths = [len(_WORD.findall(s)) for s in sentences]
    sent_lengths = [n for n in sent_lengths if n > 0]
    mean_len = statistics.mean(sent_lengths)
    stdev_len = statistics.pstdev(sent_lengths) if len(sent_lengths) > 1 else 0.0
    cv = stdev_len / mean_len if mean_len else 0.0
    ai_burstiness = _clamp((0.6 - cv) / 0.5)

    # Feature 2 — punctuation variety: distinct marks used. Humans reach for a
    # wider range (dashes, semicolons, parens); few distinct marks = AI-like.
    distinct_punct = len({c for c in text if c in _PUNCT_MARKS})
    ai_punct = _clamp((3 - distinct_punct) / 3)

    # Feature 3 (minor) — lexical repetition via type-token ratio. Low vocab
    # diversity leans toward the "safe, repetitive" register of default AI.
    ttr = len(set(words)) / n_words
    ai_lexical = _clamp((0.55 - ttr) / 0.35)

    # Feature 4 — AI discourse-marker density. Polished AI with rich vocabulary
    # and varied sentence length can evade burstiness/TTR (the blind spot we
    # hit in M4 testing); its formal-connective register still gives it away.
    lowered = text.lower()
    marker_hits = sum(lowered.count(p) for p in _MARKER_PHRASES)
    marker_hits += sum(1 for w in words if w in _MARKER_WORDS)
    markers_per_100w = marker_hits / n_words * 100
    ai_markers = _clamp(markers_per_100w / _MARKERS_PER_100W_AT_MAX)

    score = round(
        _clamp(0.40 * ai_burstiness + 0.15 * ai_punct + 0.10 * ai_lexical + 0.35 * ai_markers),
        4,
    )

    lean = "AI-like" if score >= 0.5 else "human-like"
    rationale = (
        f"Stylometry leans {lean} (P(AI)={score}). "
        f"Sentence-length CV={cv:.2f} (low=uniform/AI), "
        f"distinct punctuation={distinct_punct} (few=AI), "
        f"type-token ratio={ttr:.2f} (low=repetitive/AI), "
        f"AI-marker density={markers_per_100w:.1f}/100w (high=AI)."
    )

    return {
        "score": score,
        "abstain": False,
        "rationale": rationale,
        "features": {
            "n_sentences": n_sents,
            "n_words": n_words,
            "sentence_length_cv": round(cv, 4),
            "distinct_punctuation": distinct_punct,
            "type_token_ratio": round(ttr, 4),
            "ai_markers_per_100w": round(markers_per_100w, 2),
            "subscores": {
                "ai_burstiness": round(ai_burstiness, 4),
                "ai_punctuation": round(ai_punct, 4),
                "ai_lexical": round(ai_lexical, 4),
                "ai_markers": round(ai_markers, 4),
            },
        },
    }
