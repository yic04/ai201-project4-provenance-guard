"""Provenance Guard — Flask app.

Multi-signal attribution pipeline: POST /submit runs stylometry + an LLM signal,
aggregates them into a confidence-scored decision, attaches a transparency label,
and logs to the audit log. POST /appeal lets creators contest a decision. See
planning.md for the architecture.
"""

from flask import Flask, jsonify, request
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from dotenv import load_dotenv

import store
from confidence import aggregate
from labels import generate_label
from llm_detector import llm_signal
from stylometry import stylometry_signal

load_dotenv()
app = Flask(__name__)

# Rate limiting. Only /submit is limited (it triggers a paid LLM call); read-only
# endpoints are not. Limits + reasoning documented in the README.
limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=[],
    storage_uri="memory://",
)


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.get("/log")
def get_log():
    # Read-only audit log for documentation/grading visibility. In a real
    # system this would require auth. Newest entries first; ?limit=N to cap.
    limit = request.args.get("limit", type=int)
    return jsonify({"entries": store.audit_log(limit=limit)})


@app.get("/content/<content_id>")
def get_content(content_id):
    decision = store.get_decision(content_id)
    if decision is None:
        return jsonify({"error": f"Unknown content_id '{content_id}'."}), 404
    # Return the stored decision (including raw text, for human review of appeals).
    return jsonify(decision)


@app.post("/submit")
@limiter.limit("10 per minute;100 per day")
def submit():
    body = request.get_json(silent=True) or {}
    text = body.get("text")
    creator_id = body.get("creator_id")

    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "Field 'text' is required and must be a non-empty string."}), 400

    # --- Multi-signal detection pipeline ---
    stylometry = stylometry_signal(text)
    llm = llm_signal(text)

    # --- Confidence aggregation ---
    n_words = stylometry.get("features", {}).get("n_words")
    if n_words is None:
        n_words = len(text.split())
    decision = aggregate(llm, stylometry, n_words)

    content_id = store.new_content_id()
    record = {
        "content_id": content_id,
        "creator_id": creator_id,
        "attribution": decision["attribution"],
        "confidence": decision["confidence"],
        "p_ai": decision["p_ai"],
        "label": generate_label(decision["variant"], decision["confidence"]),
        "signals": {"llm": llm, "stylometry": stylometry},
        "aggregation": {
            "agreement": decision["agreement"],
            "sufficiency": decision["sufficiency"],
            "active_signals": decision["active_signals"],
        },
        "status": "classified",
    }
    store.save_decision(record, text)
    return jsonify(record), 201


@app.post("/appeal")
def appeal():
    body = request.get_json(silent=True) or {}
    content_id = body.get("content_id")
    reasoning = body.get("creator_reasoning") or body.get("reasoning")
    creator_id = body.get("creator_id")

    if not content_id:
        return jsonify({"error": "Field 'content_id' is required."}), 400
    if not isinstance(reasoning, str) or not reasoning.strip():
        return jsonify({"error": "Field 'creator_reasoning' is required and must be non-empty."}), 400

    decision = store.get_decision(content_id)
    if decision is None:
        return jsonify({"error": f"Unknown content_id '{content_id}'."}), 404

    # Log the appeal alongside the original decision, then flip status. The
    # original decision is preserved (append-only log); no auto re-classification.
    store.log_appeal(content_id, creator_id or decision.get("creator_id"), reasoning, decision)
    store.update_status(content_id, "under_review")

    return jsonify({
        "message": "Appeal received. Your content is now under review.",
        "content_id": content_id,
        "status": "under_review",
        "appeal_reasoning": reasoning,
        "original_decision": {
            "attribution": decision.get("attribution"),
            "confidence": decision.get("confidence"),
        },
    }), 201


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
