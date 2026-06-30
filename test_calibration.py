"""Calibration tests — evidence that confidence scores are meaningful, not noise.

Run: .venv/bin/python test_calibration.py

Stylometry and the aggregator are deterministic, so they're tested directly. The
LLM signal is nondeterministic and costs an API call, so here it's MOCKED with
the scores observed from the live Groq model (llama-3.3-70b-versatile) during M4
calibration. That makes this test reproducible and offline. See planning.md §2.
"""

from confidence import HIGH_CONF, aggregate
from stylometry import stylometry_signal

CLEARLY_AI = (
    "Artificial intelligence represents a transformative paradigm shift in modern "
    "society. It is important to note that while the benefits of AI are numerous, it "
    "is equally essential to consider the ethical implications. Furthermore, "
    "stakeholders across various sectors must collaborate to ensure responsible deployment."
)
CLEARLY_HUMAN = (
    "ok so i finally tried that new ramen place downtown and honestly? underwhelming. "
    "the broth was fine but they put WAY too much sodium in it and i was thirsty for "
    "like three hours after. my friend got the spicy version and said it was better. "
    "probably won't go back unless someone drags me there"
)
FORMAL_HUMAN = (
    "The relationship between monetary policy and asset price inflation has been "
    "extensively studied in the literature. Central banks face a fundamental tension "
    "between their mandate for price stability and the unintended consequences of "
    "prolonged low interest rates on equity and real estate valuations."
)
EDITED_AI = (
    "I've been thinking a lot about remote work lately. There are genuine tradeoffs — "
    "flexibility and no commute on one side, isolation and blurred work-life boundaries "
    "on the other. Studies show productivity varies widely by individual and role type."
)


def _sig(score, abstain=False):
    return {"score": score, "abstain": abstain, "rationale": "fixture"}


def _decide(text, llm_score):
    sty = stylometry_signal(text)
    n_words = sty["features"]["n_words"] if not sty["abstain"] else len(text.split())
    return aggregate(_sig(llm_score), sty, n_words)


def test_stylometry_discriminates():
    ai = stylometry_signal(CLEARLY_AI)
    human = stylometry_signal(CLEARLY_HUMAN)
    assert not ai["abstain"] and not human["abstain"]
    assert ai["score"] > human["score"], (ai["score"], human["score"])
    # short text must abstain (blind spot acknowledged in planning §1)
    assert stylometry_signal("Short. Too short.")["abstain"]


def test_four_fixture_inputs():
    # (text, observed live Groq score, expected attribution)
    fixtures = [
        ("clearly_AI", CLEARLY_AI, 0.90, "ai"),
        ("clearly_human", CLEARLY_HUMAN, 0.20, "human"),
        ("formal_human", FORMAL_HUMAN, 0.80, "uncertain"),  # human NOT accused
        ("edited_AI", EDITED_AI, 0.70, "uncertain"),
    ]
    for name, text, llm_score, expected in fixtures:
        d = _decide(text, llm_score)
        assert d["attribution"] == expected, (name, expected, d)


def test_three_categories_reachable():
    got = {_decide(t, s)["attribution"] for t, s in [
        (CLEARLY_AI, 0.90), (CLEARLY_HUMAN, 0.20), (EDITED_AI, 0.70)]}
    assert got == {"ai", "human", "uncertain"}, got


def test_confidence_is_monotonic():
    # more extreme + agreeing signals => higher confidence
    weak = aggregate(_sig(0.60), _sig(0.55), 60)
    strong = aggregate(_sig(0.95), _sig(0.90), 60)
    assert strong["confidence"] > weak["confidence"]
    # disagreement lowers confidence relative to agreement at a similar lean
    agree = aggregate(_sig(0.90), _sig(0.85), 60)
    disagree = aggregate(_sig(0.90), _sig(0.30), 60)
    assert agree["confidence"] > disagree["confidence"]


def test_fence_is_uncertain():
    # p_ai near 0.5 must be uncertain however the signals are dressed up
    assert aggregate(_sig(0.52), _sig(0.50), 60)["attribution"] == "uncertain"
    # a lone over-flagging signal at 0.80 must not reach a "likely" verdict
    assert aggregate(_sig(0.80), _sig(0.5, abstain=True), 50)["confidence"] < HIGH_CONF


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"\nAll {len(tests)} calibration tests passed (HIGH_CONF={HIGH_CONF}).")
