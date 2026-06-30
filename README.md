# Provenance Guard

A backend that any creative-sharing platform can plug into to classify submitted
text as AI- or human-written, score its confidence honestly, surface a
plain-language transparency label, and handle appeals from creators who believe
they were misclassified.

Stack: **Python 3.12 + Flask**, `flask-limiter` (rate limiting), the **Groq** SDK
(one LLM signal), `python-dotenv`. Design rationale lives in
[planning.md](planning.md); this README documents the built system.

---

## Setup & run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "GROQ_API_KEY=gsk_your_real_key_here" > .env   # a real Groq key (gsk_…)
python app.py                                        # serves on 127.0.0.1:5000
```

The LLM signal **degrades gracefully**: with no key (or a network/API failure) it
abstains, and the pipeline falls back to stylometry alone with reduced
confidence. The system still runs and classifies — it just leans on one signal.

Run the calibration tests:

```bash
.venv/bin/python test_calibration.py
```

---

## Architecture (the path of one submission)

```
 request → rate limiter → validator → [ stylometry  +  LLM (Groq) ]
                                              ↓ scores [0,1]
                                       confidence aggregator → p_ai + confidence
                                              ↓
                                       label generator → transparency label
                                              ↓
                                       audit logger (JSONL) → GET /log
                                              ↓
                                          response
```

Full ASCII diagrams for the submission and appeal flows are in
[planning.md → Architecture](planning.md).

| Module | Role |
|---|---|
| [app.py](app.py) | Flask routes, rate limiting, request orchestration |
| [stylometry.py](stylometry.py) | Signal B — deterministic stylometric analyzer |
| [llm_detector.py](llm_detector.py) | Signal A — Groq LLM detector (graceful fallback) |
| [confidence.py](confidence.py) | Combines signals → `p_ai` + `confidence` |
| [labels.py](labels.py) | Maps a decision to its transparency label text |
| [store.py](store.py) | In-memory decisions + append-only JSONL audit log |

---

## API reference

| Method & path | Accepts | Returns |
|---|---|---|
| `POST /submit` | `{ "text": str, "creator_id"?: str }` | `content_id`, `attribution`, `confidence`, `p_ai`, `label`, `signals`, `aggregation`, `status` |
| `POST /appeal` | `{ "content_id": str, "creator_reasoning": str, "creator_id"?: str }` | confirmation + `status: "under_review"` |
| `GET /content/<id>` | path param | the stored decision + current status |
| `GET /log` | `?limit=N` | audit log entries, newest first |
| `GET /health` | — | `{"status": "ok"}` |

Example `POST /submit` response (abridged):

```json
{
  "content_id": "c_87ed239923",
  "attribution": "ai",
  "confidence": 0.3881,
  "p_ai": 0.7868,
  "label": {
    "variant": "likely_ai",
    "confidence_level": "high",
    "text": "Likely AI-generated. Multiple independent signals strongly agree ..."
  },
  "signals": {
    "llm":        { "score": 0.9,    "abstain": false, "rationale": "LLM (...): generic phrasing ..." },
    "stylometry": { "score": 0.5766, "abstain": false, "rationale": "Stylometry leans AI-like ..." }
  },
  "aggregation": { "agreement": 0.6766, "sufficiency": 1.0, "active_signals": ["llm", "stylometry"] },
  "status": "classified"
}
```

---

## 1. Multi-signal detection pipeline

Two signals were chosen for **complementary blind spots** — where one is weak,
the other tends to be strong.

### Signal A — LLM detector (Groq)
- **Captures:** a judge model's holistic read of whether the text "sounds
  generated" — generic phrasing, even hedging, characterless transitions.
- **Why it separates human/AI:** LLM output carries distributional fingerprints a
  capable model recognizes; it catches patterns no hand-written rule could.
- **Blind spot:** it *is* an LLM — biased against formal/non-native human writing
  (over-flags it as AI), uncalibrated confidence, nondeterministic, defeatable by
  paraphrase.

### Signal B — Stylometric analyzer (local, deterministic)
- **Captures:** four surface features — sentence-length **burstiness** (0.40),
  **punctuation variety** (0.15), **lexical repetition / TTR** (0.10), and **AI
  discourse-marker density** (0.35; formal connectives/hedges over-used by LLMs).
- **Why it separates human/AI:** humans write with bursty rhythm and idiosyncratic
  choices; default AI is more uniform and reaches for a "safe," formal register.
  Fully explainable — every number is visible to a reviewer.
- **Blind spot:** meaningless on short text (it **abstains**), mislabels stylized
  human writing (poetry), English-prose only, defeatable by an AI told to vary
  cadence.

> The discourse-marker feature was added during Milestone 4: testing revealed
> polished AI with varied sentence length and rich vocabulary evaded the
> burstiness/TTR features (it scored *human*), but its formal register still gave
> it away. This is documented honestly in [planning.md](planning.md).

**Why two:** when the signals **agree**, we have corroboration from two unrelated
methods. When they **disagree**, that is information — it *lowers* confidence
rather than being averaged into a false middle.

---

## 2. Confidence scoring with uncertainty

Confidence is **not** `max(p_ai, 1-p_ai)`. It is a product of three factors
(see [confidence.py](confidence.py)):

```
p_ai       = weighted_avg(active signals; W_llm=0.65, W_sty=0.35)
agreement  = 1 - |s_llm - s_sty|            (only when both signals active)
raw_conf   = |p_ai - 0.5| * 2               (0 at the fence, 1 at the extremes)
confidence = raw_conf * agreement * sufficiency
```

If a signal abstains it is **dropped, not averaged in** as a fake 0.5 vote; a
single remaining signal gets a `0.45` penalty (no corroboration). 

**Thresholds (`HIGH_CONF = 0.35`):** `confidence ≥ 0.35` with `p_ai ≥ 0.5` →
*likely AI*; with `p_ai < 0.5` → *likely human*; otherwise → *uncertain*. The cut
is 0.35 (not a naive 0.75) because confidence is a product of three sub-unit
factors, so its numeric scale is compressed. The raw number is internal — users
see plain words.

This is why **0.51 ≠ 0.95**: a `p_ai` near 0.51 gives `raw_conf ≈ 0` → *uncertain*;
a high `p_ai` with two agreeing signals → high confidence → a decisive label.

**False-positive protection (the core design concern):** the LLM over-flags
formal human writing (observed: it scored a human economics paragraph **0.80**).
Because a lone signal is penalized, that paragraph stays **uncertain** rather than
becoming a false accusation — accusing a human is the worst outcome, so the system
errs toward uncertainty.

### How I tested that the scores are meaningful

[test_calibration.py](test_calibration.py) (5 tests, all passing) asserts:
- **stylometry discriminates** — clearly-AI scores higher than clearly-human, and
  short text abstains;
- **the four fixture inputs land in the right categories** (below);
- **all three categories are reachable**;
- **confidence is monotonic** — more-extreme + agreeing signals score higher, and
  disagreement scores lower than agreement at a similar lean;
- **the fence is uncertain** — `p_ai ≈ 0.5` is uncertain however dressed up, and a
  lone signal at 0.80 cannot reach a "likely" verdict.

Stylometry/aggregator are deterministic and tested directly; the LLM is mocked
with the scores observed from the live Groq model, so the test is reproducible
offline. Real end-to-end results on the four brief inputs:

| input | stylometry | llm | p_ai | confidence | result |
|---|---|---|---|---|---|
| clearly AI | 0.58 | 0.90 | 0.79 | 0.39 | **likely_ai** |
| clearly human | 0.00 | 0.20 | 0.13 | 0.59 | **likely_human** |
| formal human (non-native register) | abstain | 0.80 | 0.80 | 0.27 | **uncertain** |
| lightly edited AI | 0.29 | 0.70 | 0.56 | 0.06 | **uncertain** |

---

## 3. Transparency label — the three variants (exact text)

The label changes with the decision; it is never the same text regardless of
score. Confidence is shown as a plain word, no label is a verdict/accusation, and
the AI + uncertain variants always surface the appeal path.

- **Likely AI (`likely_ai`, confidence "high"):**
  > Likely AI-generated. Multiple independent signals strongly agree this text was
  > produced by an AI system. This is an automated estimate, not a certainty — if
  > you wrote this yourself, you can appeal this result.

- **Likely human (`likely_human`, confidence "high"):**
  > Likely written by a person. Our signals agree this text shows the markers of
  > human writing. This is an automated estimate, not a guarantee.

- **Uncertain (`uncertain`, confidence "inconclusive"):**
  > Inconclusive. Our signals disagree, or the text was too short to judge
  > reliably, so we are not making a determination either way. If a label was
  > applied to your work in error, you can appeal.

All three are reachable from real submissions (verified in Milestone 5).

---

## 4. Appeals workflow

```bash
curl -s -X POST http://localhost:5000/appeal \
  -H "Content-Type: application/json" \
  -d '{"content_id": "c_87ed239923", "creator_reasoning": "I wrote this myself ... non-native English speaker ..."}'
```

The endpoint captures the creator's reasoning, **logs the appeal alongside the
original decision** in the audit log (the original is never overwritten), updates
the content's status to **`under_review`**, and returns a confirmation. There is
no automated re-classification — a human reviewer uses `GET /log` (and
`GET /content/<id>`, which includes the original text and per-signal rationales)
to weigh the appeal. The appeal log entry carries `appeal_reasoning` and
`status: "under_review"`.

---

## 5. Rate limiting

`POST /submit` is limited to **10 per minute; 100 per day** per client IP
(`flask-limiter`, in-memory storage). Read-only endpoints (`/log`, `/content`,
`/health`) are not limited.

**Reasoning:** every submit triggers a paid, latency-bearing Groq call, so the
limit is sized to genuine interactive use — a creator checking a handful of drafts
in a sitting (10/min) and over a day (100/day) — while capping the blast radius of
a runaway script or scraper. The numbers are deliberately generous for a human and
tight for automation: a person rarely submits 10 distinct drafts in 60 seconds,
but a flooding script trips it immediately.

**Evidence** — 12 rapid requests (limit 10/min); first 10 succeed (`201 Created`),
the rest are rejected `429`:

```
req 1 -> 201
req 2 -> 201
req 3 -> 201
req 4 -> 201
req 5 -> 201
req 6 -> 201
req 7 -> 201
req 8 -> 201
req 9 -> 201
req 10 -> 201
req 11 -> 429
req 12 -> 429
```
```
429 Too Many Requests — 10 per 1 minute
```
*(A successful submit returns `201 Created`; the brief's "200" refers to any 2xx
success. The evidence is identical: 10 succeed, the rest are blocked.)*

---

## 6. Audit log

Every decision and appeal is appended to [audit_log.jsonl](audit_log.jsonl) — one
structured JSON object per line (not console output), loaded into memory on
startup and surfaced via `GET /log` (newest first). Each **decision** entry
captures: `timestamp`, `content_id`, `attribution`, `confidence`, `p_ai`, **both**
individual signal scores (`llm_score`, `stylometry_score`) and their abstain
flags, `agreement`, `active_signals`, and `status`. Each **appeal** entry captures
`appeal_reasoning`, the original attribution/confidence, and `status:
"under_review"` — so whether an appeal has been filed is visible in the log.

Current log (3 decisions + 1 appeal):

```json
{"content_id": "c_87ed239923", "creator_id": "u-ai", "timestamp": "2026-06-30T20:28:34.677Z", "attribution": "ai", "confidence": 0.3881, "p_ai": 0.7868, "llm_score": 0.9, "llm_abstained": false, "stylometry_score": 0.5766, "stylometry_abstained": false, "agreement": 0.6766, "active_signals": ["llm","stylometry"], "status": "classified", "type": "decision"}
{"content_id": "c_5a876ad25f", "creator_id": "u-human", "timestamp": "2026-06-30T20:28:35.247Z", "attribution": "human", "confidence": 0.5993, "p_ai": 0.1475, "llm_score": 0.2, "llm_abstained": false, "stylometry_score": 0.05, "stylometry_abstained": false, "agreement": 0.85, "active_signals": ["llm","stylometry"], "status": "classified", "type": "decision"}
{"content_id": "c_f9e4c1ab1a", "creator_id": "u-formal", "timestamp": "2026-06-30T20:28:35.830Z", "attribution": "uncertain", "confidence": 0.27, "p_ai": 0.8, "llm_score": 0.8, "llm_abstained": false, "stylometry_score": 0.5, "stylometry_abstained": true, "active_signals": ["llm"], "status": "classified", "type": "decision"}
{"content_id": "c_87ed239923", "creator_id": "u-ai", "timestamp": "2026-06-30T20:28:49.918Z", "appeal_reasoning": "I wrote this myself ... non-native English speaker ...", "original_attribution": "ai", "original_confidence": 0.3881, "status": "under_review", "type": "appeal"}
```

Note the last two entries together tell the false-positive story: a human's formal
paragraph was (correctly) left *uncertain*, and the creator of the AI-flagged item
appealed → its status is now `under_review`.

---

## 7. Known limitations

**Formal, marker-heavy human writing is the system's most dangerous failure
mode** — specifically an academic abstract, a legal/financial paragraph, or a
non-native English speaker's deliberately formal prose. This content type attacks
*both* signals at once:

- The **LLM signal** is biased toward calling formal, evenly-hedged prose
  AI-generated (measured: it scored a genuine human economics paragraph **0.80**).
- The **stylometry signal's** discourse-marker feature fires on exactly the
  formal connectives ("furthermore", "moreover", "it is essential") that careful
  human writers also use, and such prose often has low burstiness too.

When both signals lean AI *and agree*, confidence is high and the system produces
a confident false positive — it tells a human their own writing is AI. The
single-signal penalty and the appeals workflow are the backstops (a lone signal
can't cross the threshold, and the creator can contest), but the system cannot
fully distinguish "writes formally" from "generated by a machine." We deliberately
bias toward *uncertain* on borderline formal input for this reason.

Two further known weaknesses: **short text** (under ~3 sentences / 35 words) makes
stylometry abstain — a terse poem or micro-fiction falls back to a single signal —
and **lightly humanized/paraphrased AI** (output edited to vary sentence length)
can defeat both signals and read as *uncertain* or human. The system does not
claim to catch adversarially-edited AI.

---

## 8. Spec reflection (how implementation diverged from planning.md)

**Divergence 1 — stylometry needed a fourth feature it wasn't planned to have.**
planning.md §1 specified three stylometric features (burstiness, punctuation
variety, type-token ratio). During Milestone 4 the "clearly AI" fixture scored
**0.35 (human)** on stylometry: polished AI with varied sentence length and rich
vocabulary simply doesn't look statistically uniform. The signals disagreed and
the system returned *uncertain* for obviously-AI text. Investigating *why*
revealed the real tell was the text's formal *register*, not its statistics — so I
added a fourth feature, **AI discourse-marker density**, and rebalanced the
weights. Only after this did the two signals agree on clearly-AI text for the
right reason. planning.md §1 was updated to match.

**Divergence 2 — the confidence threshold moved from 0.75 to 0.35.** planning.md
§2 originally set `HIGH_CONF = 0.75`. Implementation exposed a flaw in that number:
because `confidence = raw_conf × agreement × sufficiency` is a product of three
sub-unit factors, its scale is compressed and almost nothing reaches 0.75, so
every input collapsed to *uncertain*. I recalibrated `HIGH_CONF` to 0.35 against
the fixture set and documented that the raw value is internal (users see plain
words), rather than rescaling the formula. The plan's *logic* survived; its
*constant* was wrong, and testing is what caught it.

**Divergence 3 — first signal order.** The generic project brief floated Groq as
the "first signal," but my plan (and build) used **stylometry first** in M3
because it is deterministic and testable with no API key — which proved its worth
when the provided API key turned out to be invalid and the LLM signal was
unavailable for part of the build.

---

## 9. AI usage

This project was built using an AI coding assistant (Claude). Specific instances:

**1. Generating the stylometry signal + Flask skeleton (M3).** I directed the AI
to generate the `POST /submit` route and the first signal function, giving it the
detection-signals section and the architecture diagram as the spec, and requiring
the documented output shape (`score ∈ [0,1]`, `rationale`, `abstain`). *Output:* a
working stylometry function and route. *What I changed:* I tested the function
independently on three inputs first and found `MIN_SENTENCES = 4` / `MIN_WORDS =
40` caused typical 3-sentence paragraphs to abstain, so I lowered the thresholds to
3/35. I also kept the `abstain` flag the AI might have skipped, because the plan
required short-text abstention.

**2. Generating the confidence aggregator + LLM signal (M4).** I directed the AI
to implement the `p_ai`/`agreement`/`confidence` formula and the Groq signal with
graceful fallback. *Output:* an aggregator that faithfully implemented the planned
formula and threshold (0.75). *What I overrode:* testing showed the 0.75 threshold
made every input *uncertain* (Divergence 2 above), and that stylometry mis-scored
formal AI (Divergence 1). I overrode the threshold (→0.35), added the
discourse-marker feature, and set a single-signal penalty so the LLM's
documented over-flagging of formal human prose couldn't produce false positives —
a design decision driven by the project's false-positive concern, not by the AI's
initial output.

**3. Generating the label function + appeal endpoint (M5).** I directed the AI to
map decision variants to the exact label text from planning.md §3 and to build
`POST /appeal`. *Output:* both, plus the audit-log wiring. *What I revised:* I
verified the generated label text matched planning.md verbatim (it did), and I
changed the appeal status string to `under_review` (underscore) to match the
grading contract rather than the prose "under review" in my original plan, and
ensured the original decision is never overwritten (append-only appeal entry).
