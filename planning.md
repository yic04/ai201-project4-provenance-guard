# Provenance Guard — Planning

A backend that classifies submitted text as AI-written or human-written, scores
its confidence honestly, surfaces a plain-language transparency label, and lets
creators appeal. This document is written *before* application code so the hard
decisions (signals, blind spots, confidence, false positives, API contract) are
settled up front.

**Stack** (from the scaffolded repo): Python 3.12 + Flask, `flask-limiter` for
rate limiting, the **Groq** SDK for one LLM-based signal, `python-dotenv` for
the API key. Storage starts in-memory / JSON-file; nothing here needs a real DB.

---

## 1. Detection signals

Two signals, chosen because they have **complementary blind spots**. A signal is
only as trustworthy as our honesty about what it *can't* see.

### Signal A — LLM detector (Groq)

- **Measures:** a capable judge model's holistic read of whether the text
  "sounds generated" — generic phrasing, evenly-hedged claims, smooth but
  characterless transitions, absence of idiosyncratic voice.
- **Why human ≠ AI:** LLM output carries distributional fingerprints from
  training (safe vocabulary, balanced structure, low conceptual burstiness); a
  judge model recognizes the family of text it belongs to and catches patterns
  no hand-written rule could enumerate.
- **Output:** a float `score ∈ [0,1]` = P(AI), plus a short text `rationale`.
  We force JSON output from the model and clamp/validate the number.
- **Blind spot:** it *is* an LLM, so — biased against formal / non-native /
  carefully-edited human writing (over-flags as AI); its stated confidence is
  **not calibrated**; nondeterministic and can confidently hallucinate;
  defeatable by lightly paraphrased AI text; costs money + latency per call.

### Signal B — Stylometric analyzer (local, deterministic)

- **Measures:** four surface-structure features, combined into one score:
  **burstiness** (variance in sentence length — weight 0.40),
  **punctuation variety** (range of marks used — 0.15),
  **lexical repetition** (type-token ratio — 0.10), and
  **AI discourse-marker density** (rate of formal connectives/hedges over-used by
  LLMs, e.g. "furthermore", "it is important to note", "paradigm shift" — 0.35).
  *(The marker feature was added in M4: testing showed polished AI with varied
  sentence length and rich vocabulary evaded burstiness/TTR, but its formal
  register still gave it away. See planning.md edit history / README.)*
- **Why human ≠ AI:** human prose is bursty and idiosyncratic (long sentences
  next to abrupt fragments, dashes, rare words); default AI prose trends toward
  uniform cadence and a safe, repetitive connective vocabulary. Fully
  **explainable** — every number can be shown to a reviewer or appellant.
- **Output:** a float `score ∈ [0,1]` = P(AI), plus a `rationale` and the raw
  feature values, **and an `abstain` flag** when the text is too short for the
  statistics to mean anything.
- **Blind spot:** **short text is statistically meaningless** (a six-line poem
  has too few sentences to estimate variance → it abstains); **stylized human
  writing** (poetry, lists, terse minimalist prose) is naturally uniform and
  gets mislabeled AI; easily defeated by an AI told to "vary sentence length";
  tuned for English prose, breaks on code / markup / other languages.

### Combining them

Both signals emit `P(AI) ∈ [0,1]`. We combine into a single `p_ai` *and* a
separate `confidence`:

```
p_ai       = weighted_avg(s_llm, s_sty)      # stylometry down-weighted/dropped if it abstains
agreement  = 1 - abs(s_llm - s_sty)          # split decision → low
raw_conf   = abs(p_ai - 0.5) * 2             # 0 at the fence, 1 at the extremes
confidence = raw_conf * agreement * sufficiency_factor
```

The key idea: when the signals **disagree**, that disagreement is *information*
and must **lower confidence**, not get averaged into a false middle. That is the
entire argument for multi-signal over a single black box.

---

## 2. Uncertainty representation

Confidence is **not** `max(p_ai, 1-p_ai)`. It's driven by three things:
signal **agreement**, **distance from the 0.5 fence**, and **input
sufficiency** (short text caps confidence no matter how sure the signals sound).

Because confidence is a **product** of three sub-unit factors
(`raw_conf × agreement × sufficiency`), its numeric scale is compressed — values
rarely approach 1.0, so the high-confidence cut is a calibrated **0.35**, not a
naive 0.75. The raw number is internal; M5 maps it to plain words for users.

**What `confidence = 0.30` means to the system:** the signals lean one direction
but not decisively — they partly disagree, the lean is mild, or only one signal
was available. It is *below* the 0.35 bar, so it renders as **uncertain**: the
system is explicitly declining to make a firm call.

**Mapping raw outputs → calibrated score:** each signal is normalized to `[0,1]`
(the LLM returns it directly; stylometry maps four features through tuned
weights). They're combined per §1 (weights `W_llm=0.65`, `W_sty=0.35`), with a
`0.45` single-signal penalty when one abstains. "Calibrated" means *tested*, not
assumed — `test_calibration.py` asserts the four fixtures land in the right
categories, all three categories are reachable, and confidence is monotonic
(more-extreme + agreeing signals score higher; disagreement scores lower).

**Thresholds (`HIGH_CONF = 0.35`):**

| Condition | Result |
|---|---|
| `confidence ≥ 0.35` and `p_ai ≥ 0.5` | **likely AI** |
| `confidence ≥ 0.35` and `p_ai < 0.5` | **likely human** |
| `confidence < 0.35` | **uncertain** |

This is what makes 0.51 ≠ 0.95: a `p_ai` near 0.51 gives `raw_conf ≈ 0` → the
label is *uncertain*; a high `p_ai` with two agreeing signals → high confidence
and a decisive label. **False-positive backstop in code:** the LLM over-flags
formal human writing (observed: 0.80 on a human economics paragraph), but the
single-signal penalty keeps a lone signal below the bar unless it is near-extreme
(>~0.9), so that paragraph stays *uncertain* rather than a false accusation.

---

## 3. Transparency label design (3 variants, exact text)

Labels are shown to a non-technical reader. Rules: confidence is always a plain
word (not a bare decimal), no label is phrased as a verdict/accusation, and the
AI + uncertain variants always surface the appeal path.

- **Likely AI (high confidence)**
  > **Likely AI-generated.** Multiple independent signals strongly agree this
  > text was produced by an AI system. This is an automated estimate, not a
  > certainty — if you wrote this yourself, you can appeal this result.

- **Likely human (high confidence)**
  > **Likely written by a person.** Our signals agree this text shows the
  > markers of human writing. This is an automated estimate, not a guarantee.

- **Uncertain**
  > **Inconclusive.** Our signals disagree, or the text was too short to judge
  > reliably, so we are not making a determination either way. If a label was
  > applied to your work in error, you can appeal.

*(Reviewed per Milestone instruction: tightened so "likely AI" leads with the
result, names that signals **agree**, and every non-human variant points to the
appeal path. Kept short enough to fit a UI banner.)*

---

## 4. Appeals workflow

- **Who can appeal:** the creator of the content (identified by `creator_id`
  supplied at submit time, or claimed at appeal time), against any classified
  item. In practice the platform would gate this behind the creator's auth; here
  the appeal carries the `creator_id` and the `content_id` being contested.
- **What they provide:** `{ content_id, creator_id, reasoning }` — the
  `reasoning` is free-text required (their case for why the classification is
  wrong).
- **What the system does on receipt:**
  1. Validate the `content_id` exists and is not already under review.
  2. Append an **appeal record** to the audit log, linked to the original
     `content_id` and the original decision (which is **never deleted or
     overwritten**).
  3. Flip the content's `status` from `classified` → **`under review`**.
  4. Return the appeal record + updated status. **No automatic
     re-classification** (out of scope).
- **What a human reviewer sees in the appeal queue:** for each item — the
  original text, the original `attribution` + `confidence` + `p_ai`, **each
  signal's score and rationale** (the explainable stylometry numbers matter most
  here), the timestamp, the creator's `reasoning`, and the current status. This
  is served by `GET /log` (filterable to `status = under review`), so the
  reviewer can see *why* the machine decided what it did and weigh the appeal.

---

## 5. Anticipated edge cases (specific)

1. **Short, repetitive poem with simple vocabulary** (e.g. a six-line nursery-
   rhyme-style poem). Few sentences → stylometry has no meaningful burstiness to
   measure and its low lexical diversity *looks* AI-like; the LLM may also
   over-flag terse verse. Both could agree on "AI" → confidently wrong.
   **Handling:** stylometry **abstains** on short input; sufficiency_factor caps
   confidence → the item lands in **uncertain** rather than a false AI verdict.

2. **Formal essay by a careful or non-native English writer.** Even cadence +
   safe vocabulary makes *both* signals lean AI and **agree** → high-confidence
   false positive (the worst outcome — accusing a human). **Handling:** see the
   false-positive trace in `## Architecture`; asymmetric caution + the appeal
   path + the audit log are the backstops.

3. **Lightly humanized / paraphrased AI text.** AI output edited to vary
   sentence length defeats stylometry *and* can slip past the LLM judge → false
   negative. **Handling:** acknowledged limitation; we don't claim to catch
   adversarially-edited AI, and the label never claims certainty.

4. **Non-prose input** (code snippet, bullet list, single emoji, other
   language). Stylometry assumptions (English sentences) break. **Handling:**
   validator flags very short / non-sentence input; stylometry abstains;
   result trends to **uncertain**.

---

## Architecture

### Flow 1 — Submission (`POST /submit`)

```
              raw text (+ creator_id?)
 client ───────────────────────────────▶ ┌──────────────┐
                                          │ rate limiter │── over limit? ──▶ 429
                                          └──────┬───────┘
                                   raw text      ▼
                                          ┌──────────────┐
                                          │  validator   │── content_id,
                                          └──────┬───────┘   length, too-short flag
                          raw text  ┌───────────┴───────────┐  raw text
                                    ▼                       ▼
                            ┌──────────────┐        ┌──────────────┐
                            │  Signal A    │        │  Signal B    │
                            │  LLM (Groq)  │        │  stylometry  │
                            └──────┬───────┘        └──────┬───────┘
                       s_llm ∈[0,1]│                       │ s_sty ∈[0,1]
                       + rationale └───────────┬───────────┘ (+ abstain flag)
                                               ▼
                                     ┌────────────────────┐
                                     │ confidence aggreg.  │
                                     └─────────┬──────────┘
                              p_ai + confidence│
                                               ▼
                                     ┌────────────────────┐   decision record
                                     │  label generator   │──(id, scores, label)─▶ ┌──────────────┐
                                     └─────────┬──────────┘                        │ audit logger │
                       {variant, label text}   │                                   └──────┬───────┘
                                               ▼                              append-only │
                                          response JSON ◀──────────────────────────────────┘
                          (attribution, confidence, label text, per-signal scores, status)
                                               │
                                               ▼  to client
```

### Flow 2 — Appeal (`POST /appeal`)

```
        {content_id, creator_id, reasoning}
 client ─────────────────────────────────────▶ ┌──────────────────┐
                                                │ appeal handler    │
                                                │ - validate id     │
                                                └────────┬─────────┘
                          status: classified → under review
                                                         ▼
                                                ┌──────────────────┐
              appeal record (linked to original  │ status update    │
              content_id + original decision)    └────────┬─────────┘
                                                          ▼
                                                ┌──────────────────┐
                                                │  audit logger    │  (original decision
                                                │  append appeal   │   never overwritten)
                                                └────────┬─────────┘
                                       {appeal, status:"under review"}
                                                          ▼
                                                     response JSON ──▶ client

        GET /log?status=under_review  ──▶  human reviewer's appeal queue
        (original text, scores, rationales, creator reasoning, status)
```

**Narrative.** *Submission:* raw text enters through the rate limiter and
validator, fans out to both signals in parallel, whose `[0,1]` scores are fused
by the aggregator into a combined `p_ai` and a separate `confidence`; the label
generator turns those into one of three plain-language labels, the whole
decision is appended to the audit log, and the response carries the result,
confidence, label text, and per-signal breakdown back to the creator.
*Appeal:* a creator submits a `content_id` + reasoning; the handler appends an
appeal record alongside the untouched original decision, flips the item's status
to `under review`, and returns it — `GET /log` then exposes that record as a
human reviewer's appeal queue.

### API contract

| Method & path        | Accepts | Returns |
|----------------------|---------|---------|
| `POST /submit`       | `{ content, creator_id? }` | `content_id`, `attribution` (`ai`/`human`/`uncertain`), `confidence`, `p_ai`, `label {variant, text}`, `signals {llm, stylometry}`, `status` |
| `GET /content/<id>`  | path param | stored decision + status (`classified` / `under review`) |
| `POST /appeal`       | `{ content_id, creator_id, reasoning }` | appeal record + `status: "under review"` |
| `GET /log`           | `?status=`, `?limit=` | structured audit log (decisions + appeals), newest first |
| `GET /health`        | — | liveness check |

**Rate limiting (planned, justified in README):** tentative **10 req/min** and
**100/day** per client on `/submit`. Each submit triggers a paid, latency-bearing
Groq call, so the limit is sized to genuine interactive use (a creator checking
a few drafts) while capping the blast radius of a runaway script or scraper.
Read-only `/log` and `/content` can be looser. Final numbers confirmed in README.

---

## AI Tool Plan

How each implementation milestone will be prompted to an AI coding tool, with
the planning sections fed as context and the verification step before moving on.

### M3 — Submission endpoint + first signal
- **Spec sections provided:** §1 Detection signals (Signal B stylometry) + the
  Flow 1 diagram + API contract.
- **Ask it to generate:** the Flask app skeleton (`/submit`, `/health`,
  in-memory store) and the **stylometry signal function** with the documented
  `[0,1]` + `rationale` + `abstain` output shape. (Stylometry first because it's
  pure and testable with no API key.)
- **Verify:** call the signal function directly on a handful of inputs (a long
  human essay, a uniform AI-ish paragraph, a two-line snippet) and confirm the
  scores/abstain flag behave, *before* wiring it into the endpoint. Then hit
  `/submit` with curl.

### M4 — Second signal + confidence scoring
- **Spec sections provided:** §1 Detection signals (Signal A LLM) + §2
  Uncertainty representation + Flow 1 diagram.
- **Ask it to generate:** the **Groq LLM signal function** (forced-JSON output,
  validated/clamped, graceful fallback if the key/network is absent) and the
  **confidence aggregator** implementing the `p_ai`/`agreement`/`confidence`
  formula and the §2 thresholds.
- **Verify:** run clearly-AI vs clearly-human fixtures and confirm scores vary
  meaningfully and land in the right buckets; confirm short/disagreement inputs
  produce *uncertain*; assert confidence is monotonic (clearer cases score
  higher). A 0.51-style case must never yield a high-confidence label.

### M5 — Production layer (labels + appeals + audit + rate limiting)
- **Spec sections provided:** §3 Label variants + §4 Appeals workflow + Flow 2
  diagram + API contract.
- **Ask it to generate:** the **label generator** (maps `p_ai` + `confidence` →
  the three exact label texts), the **`/appeal` endpoint** (logs appeal, sets
  `under review`, never overwrites the original), the structured **audit log** +
  `GET /log`, and `flask-limiter` config.
- **Verify:** test that all three label variants are reachable from real inputs;
  that an appeal flips status to `under review` and the original decision is
  preserved; that `GET /log` shows ≥3 entries including an appeal; and that
  `/submit` returns 429 past the limit.

---

## Build order

1. **Done:** this planning doc.
2. M3 — stylometry signal + Flask skeleton + `/submit`.
3. M4 — Groq LLM signal + confidence aggregator + meaningfulness tests.
4. M5 — label generator, appeals, audit log, rate limiting.
5. README — label spec, rate-limit justification, ≥3 sample log entries, how
   confidence was tested.
6. Stretch features — *only after updating this planning.md first.*
