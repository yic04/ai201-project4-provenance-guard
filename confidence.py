"""Confidence aggregator — combines the two signals into p_ai + confidence.

Implements planning.md §1/§2. Confidence is NOT max(p_ai, 1-p_ai); it is driven
by three things:
  1. distance of the combined p_ai from the 0.5 fence (raw_conf),
  2. agreement between the two signals (disagreement lowers confidence), and
  3. input sufficiency (short text caps confidence).

    p_ai       = weighted_avg(active signal scores)
    agreement  = 1 - |s_llm - s_sty|          (only when both signals active)
    raw_conf   = |p_ai - 0.5| * 2             (0 at the fence, 1 at the extremes)
    confidence = raw_conf * agreement * sufficiency

Abstaining signals are dropped, not averaged in as a fake 0.5 vote. If only one
signal is active we fall back to it with a single-signal penalty (no
corroboration). If both abstain, the result is uncertain with zero confidence.

Threshold (HIGH_CONF) calibrated empirically: because confidence is a product of
three sub-unit factors it is deliberately suppressed, so the high-confidence cut
sits below a naive 0.75. See planning.md §2.
"""

# Weights when both signals are active. The LLM catches higher-level patterns;
# stylometry is cruder but transparent. Renormalized if one signal drops out.
W_LLM = 0.65
W_STY = 0.35

# Threshold calibrated on the M4 fixture set (see test_calibration.py). Because
# confidence is a product of three sub-unit factors its scale is compressed, so
# the high-confidence cut sits below a naive 0.75 — see planning.md §2.
HIGH_CONF = 0.35
# A lone signal cannot confidently accuse: with this penalty a single signal
# only crosses HIGH_CONF when its score is near-extreme (>~0.9). This protects
# human writers from the LLM's documented over-flagging of formal prose.
SINGLE_SIGNAL_FACTOR = 0.45
SUFFICIENCY_FULL_WORDS = 40   # word count at which sufficiency reaches 1.0


def _sufficiency(n_words: int) -> float:
    return max(0.0, min(1.0, n_words / SUFFICIENCY_FULL_WORDS))


def aggregate(llm: dict, stylometry: dict, n_words: int) -> dict:
    """Combine the two signal dicts into a decision. Returns p_ai, confidence,
    attribution, variant, and the intermediate factors for the audit log."""
    sufficiency = round(_sufficiency(n_words), 4)
    llm_active = not llm.get("abstain", True)
    sty_active = not stylometry.get("abstain", True)
    active = [n for n, a in (("llm", llm_active), ("stylometry", sty_active)) if a]

    agreement = None
    if not active:
        p_ai, confidence = 0.5, 0.0
    elif llm_active and sty_active:
        s_llm, s_sty = float(llm["score"]), float(stylometry["score"])
        p_ai = (s_llm * W_LLM + s_sty * W_STY) / (W_LLM + W_STY)
        agreement = 1.0 - abs(s_llm - s_sty)
        raw_conf = abs(p_ai - 0.5) * 2
        confidence = raw_conf * agreement * sufficiency
    else:
        # single-signal fallback
        p_ai = float(llm["score"] if llm_active else stylometry["score"])
        raw_conf = abs(p_ai - 0.5) * 2
        confidence = raw_conf * sufficiency * SINGLE_SIGNAL_FACTOR

    p_ai = round(p_ai, 4)
    confidence = round(max(0.0, min(1.0, confidence)), 4)

    if confidence >= HIGH_CONF and p_ai >= 0.5:
        attribution, variant = "ai", "likely_ai"
    elif confidence >= HIGH_CONF and p_ai < 0.5:
        attribution, variant = "human", "likely_human"
    else:
        attribution, variant = "uncertain", "uncertain"

    return {
        "p_ai": p_ai,
        "confidence": confidence,
        "attribution": attribution,
        "variant": variant,
        "agreement": round(agreement, 4) if agreement is not None else None,
        "sufficiency": sufficiency,
        "active_signals": active,
    }
