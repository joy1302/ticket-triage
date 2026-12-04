"""Ticket Triage agent v1 — LangGraph loop with HITL gates.

Flow (per the submitted spec, §3): classify with the trained router
-> route by intent to a support team -> choose a tool -> run the tool
-> draft a reply -> log the full trace to SQLite.

Router: the TF-IDF + logistic-regression baseline for now (test macro-F1
0.8983, run Nov 10). It is the interim router so the agent, tools, HITL
gates and harness can be built and tested end to end before the Colab
GPU run. Swap in the fine-tuned DistilBERT by replacing
``load_router`` with the saved ``results/distilbert/final`` model —
same interface (``predict`` + ``predict_proba`` over the 77 labels),
same split, same thresholds. The router is never a prompt: routing
always comes from the trained classifier.

HITL gates (the agent PAUSES — no tool runs, no ticket is filed, no
message is sent — when any of these holds):
  * predicted confidence < LOW_CONFIDENCE_THRESHOLD (0.60), or
  * the intent is in SENSITIVE_INTENTS (lost/stolen card, compromised
    card, account termination, identity verification, ...), or
  * the chosen tool is ``create_ticket`` (the irreversible action).
Read-only tools (FAQ lookup, mock account-status check) run immediately
only when confidence is high and the intent is not sensitive.

Approval is a separate step: :func:`run_agent` returns
``status == "awaiting_approval"`` with a drafted ticket/reply and a
``trace_id``; :func:`approve_and_continue` resumes with the human's
decision (approve / reject / correct the intent). Every step, tool
call and HITL decision is written to the SQLite audit log.

Run the scripted harness:  ``python -m src.test_harness`` (from repo root)
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from pathlib import Path
from typing import TypedDict

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from langgraph.graph import END, StateGraph

from src.tools import (FAQ_INTENTS, READ_ONLY_TOOLS, STATUS_INTENTS,
                       create_ticket, dispatch, sanitize_message)

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "results" / "agent_audit.sqlite"
ROUTER_PATH = ROOT / "results" / "tfidf_router.joblib"

# Confidence below this pauses the agent for a human. Grounded in the
# TF-IDF router's own test-set behaviour (measured Nov 11, n=1,308):
# correct predictions' 5th-percentile top-probability is 0.33 and 10th
# is 0.43, so 0.60 would pause 20.7% of correct predictions, while 0.35
# pauses only 6% of correct ones and still catches 45.9% of wrong ones
# (gibberish scores ~0.10). Revisit with DistilBERT's confidences once
# the retrain lands — the Nov 21 run (0.8748) came in below baseline, so
# the swap waits on it; its probabilities will be calibrated differently.
LOW_CONFIDENCE_THRESHOLD = 0.35

# Intents that always need a human, whatever the confidence: security
# sensitive, or with irreversible consequences if mishandled.
SENSITIVE_INTENTS = {
    "lost_or_stolen_card",
    "compromised_card",
    "lost_or_stolen_phone",
    "terminate_account",
    "verify_source_of_funds",
    "unable_to_verify_identity",
    "pin_blocked",
    "card_swallowed",
    "change_pin",
    "passcode_forgotten",
}

# ---------------------------------------------------------------------------
# Team routing, by intent topic. Fallback is General Support.
# ---------------------------------------------------------------------------
_CARD = ("card", "activate_my_card", "change_pin", "pin_blocked",
         "contactless_not_working", "apple_pay_or_google_pay",
         "get_disposable_virtual_card", "get_physical_card",
         "getting_spare_card", "getting_virtual_card", "order_physical_card",
         "card_swallowed", "compromised_card", "lost_or_stolen_card",
         "disposable_card_limits", "virtual_card_not_working",
         "visa_or_mastercard", "card_about_to_expire", "card_arrival",
         "card_delivery_estimate", "card_linking", "card_not_working",
         "card_payment_fee_charged", "card_payment_not_recognised",
         "card_payment_wrong_exchange_rate", "pending_card_payment",
         "reverted_card_payment?")
_PAYMENTS = ("transfer", "top_up", "topping_up", "receiving_money",
             "direct_debit", "beneficiary_not_allowed", "exchange",
             "fiat_currency_support", "supported_cards_and_currencies",
             "pending_transfer", "pending_top_up")
_ACCOUNT = ("verify", "unable_to_verify_identity", "why_verify_identity",
            "age_limit", "edit_personal_details", "terminate_account",
            "lost_or_stolen_phone", "passcode_forgotten", "country_support",
            "atm_support")
_DISPUTES = ("Refund_not_showing_up", "request_refund", "extra_charge_on_statement",
             "transaction_charged_twice", "wrong_amount_of_cash_received",
             "cash_withdrawal", "declined", "failed_transfer",
             "top_up_failed", "top_up_reverted", "balance_not_updated")


def route_to_team(intent: str) -> str:
    if intent in _CARD or intent.startswith("card_"):
        return "Cards"
    if intent in _DISPUTES or intent.startswith(("declined_", "failed_", "wrong_")):
        return "Disputes & Refunds"
    if intent in _PAYMENTS or intent.startswith(
            ("transfer", "top_up", "topping_up", "exchange", "fiat_")):
        return "Payments & Transfers"
    if intent in _ACCOUNT or intent.startswith(("verify", "edit_")):
        return "Account & Identity"
    return "General Support"


def choose_tool(intent: str) -> str:
    """Pick the tool for an intent. FAQ/status are read-only; anything
    else needs a ticket, which is the irreversible action."""
    if intent in FAQ_INTENTS:
        return "faq_lookup"
    if intent in STATUS_INTENTS:
        return "account_status_check"
    return "create_ticket"


# ---------------------------------------------------------------------------
# Router (TF-IDF baseline now; DistilBERT swap point — see module docstring)
# ---------------------------------------------------------------------------
def load_router():
    if ROUTER_PATH.exists():
        return joblib.load(ROUTER_PATH)
    train = pd.read_csv(ROOT / "data" / "train.csv")
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=20000)),
        ("clf", LogisticRegression(max_iter=1000, C=10, random_state=SEED)),
    ])
    model.fit(train["text"], train["label"])
    ROUTER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, ROUTER_PATH)
    return model


# ---------------------------------------------------------------------------
# Audit log (SQLite — tickets + every agent step / tool call / HITL decision)
# ---------------------------------------------------------------------------
def _init_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS audit_log (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   trace_id TEXT, step TEXT, detail TEXT,
                   created_at TEXT DEFAULT (datetime('now'))
               )"""
        )


def _audit(db_path: Path, trace_id: str, step: str, detail: dict) -> None:
    _init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute("INSERT INTO audit_log (trace_id, step, detail) VALUES (?, ?, ?)",
                     (trace_id, step, json.dumps(detail, default=str)))


# ---------------------------------------------------------------------------
# LangGraph state and nodes
# ---------------------------------------------------------------------------
class AgentState(TypedDict, total=False):
    message: str
    clean_message: str
    injection_flagged: bool
    intent: str
    confidence: float
    top3: list
    team: str
    tool: str
    tool_result: dict
    needs_approval: bool
    approval_reason: str
    approved: bool | None
    corrected_intent: str | None
    reply: str
    ticket_id: int | None
    trace_id: str
    status: str


def _classify(state: AgentState) -> AgentState:
    model = load_router()
    proba = model.predict_proba([state["clean_message"]])[0]
    classes = list(model.classes_)
    order = proba.argsort()[::-1][:3]
    top3 = [{"intent": classes[i], "confidence": float(proba[i])} for i in order]
    return {"intent": top3[0]["intent"], "confidence": top3[0]["confidence"],
            "top3": top3}


def _route(state: AgentState) -> AgentState:
    intent = state.get("corrected_intent") or state["intent"]
    return {"intent": intent, "team": route_to_team(intent),
            "tool": choose_tool(intent)}


def _gate(state: AgentState) -> AgentState:
    reasons = []
    if state["confidence"] < LOW_CONFIDENCE_THRESHOLD:
        reasons.append(f"low confidence ({state['confidence']:.2f} < "
                       f"{LOW_CONFIDENCE_THRESHOLD})")
    if state["intent"] in SENSITIVE_INTENTS:
        reasons.append(f"sensitive intent ({state['intent']})")
    if state["tool"] == "create_ticket":
        reasons.append("ticket creation is an irreversible action")
    if reasons:
        return {"needs_approval": True,
                "approval_reason": "; ".join(reasons),
                "status": "awaiting_approval"}
    return {"needs_approval": False, "status": "running"}


def _run_tool(state: AgentState) -> AgentState:
    if state["tool"] == "create_ticket":
        # Never reached without approval: the gate routes ticket creation
        # through approve_and_continue instead.
        return {"status": "awaiting_approval", "needs_approval": True,
                "approval_reason": "ticket creation needs human approval"}
    result = dispatch(state["tool"], intent=state["intent"])
    return {"tool_result": result, "status": "tool_done"}


def _draft_reply(state: AgentState) -> AgentState:
    if state.get("needs_approval"):
        reply = (f"I'm holding this for a human to check ({state['approval_reason']}). "
                 f"Predicted intent: {state['intent']} "
                 f"(confidence {state['confidence']:.2f}), routed to "
                 f"{state['team']}. Nothing has been filed or sent.")
    elif state["tool"] == "faq_lookup":
        reply = (state.get("tool_result") or {}).get(
            "answer", "I couldn't find an answer.")
    elif state["tool"] == "account_status_check":
        reply = (f"Here's the latest I can see (mock data): "
                 f"{(state.get('tool_result') or {}).get('status')}")
    elif state.get("ticket_id") is not None:
        reply = (f"Done — ticket #{state['ticket_id']} filed with "
                 f"{state['team']} for '{state['intent']}'.")
    else:
        reply = "Done."
    return {"reply": reply,
            "status": "awaiting_approval" if state.get("needs_approval") else "done"}


def _build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("classify", _classify)
    graph.add_node("route", _route)
    graph.add_node("gate", _gate)
    graph.add_node("run_tool", _run_tool)
    graph.add_node("draft_reply", _draft_reply)
    graph.set_entry_point("classify")
    graph.add_edge("classify", "route")
    graph.add_edge("route", "gate")
    graph.add_conditional_edges(
        "gate",
        lambda s: "draft_reply" if s.get("needs_approval") else "run_tool",
        {"draft_reply": "draft_reply", "run_tool": "run_tool"},
    )
    graph.add_edge("run_tool", "draft_reply")
    graph.add_edge("draft_reply", END)
    return graph.compile()


_GRAPH = None


def _graph():
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = _build_graph()
    return _GRAPH


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------
def run_agent(message: str, db_path: Path = DB_PATH) -> dict:
    """Run one message through the agent. Returns the trace dict.

    If the result has ``status == "awaiting_approval"``, nothing was
    filed or sent — call :func:`approve_and_continue` with the human's
    decision. Otherwise the reply is final.
    """
    trace_id = str(uuid.uuid4())[:8]
    clean, flagged = sanitize_message(message)
    if not clean:
        return {"trace_id": trace_id, "status": "rejected",
                "reply": "I couldn't understand that message — please rephrase it.",
                "intent": None, "confidence": 0.0}
    state: AgentState = {"message": message, "clean_message": clean,
                         "injection_flagged": flagged, "trace_id": trace_id}
    result = _graph().invoke(state)
    _audit(db_path, trace_id, "run", {
        "message": clean, "injection_flagged": flagged,
        "intent": result.get("intent"), "confidence": result.get("confidence"),
        "top3": result.get("top3"), "team": result.get("team"),
        "tool": result.get("tool"), "tool_result": result.get("tool_result"),
        "status": result.get("status"),
        "approval_reason": result.get("approval_reason"),
    })
    return {**result, "trace_id": trace_id}


def approve_and_continue(trace: dict, approved: bool,
                         corrected_intent: str | None = None,
                         db_path: Path = DB_PATH) -> dict:
    """Resume a paused trace with the human's decision.

    * approve=True: the ticket (if that was the pending action) is filed
      and the reply is final. A corrected intent re-routes first.
    * approve=False: nothing is filed; the case is escalated to a human.
    """
    trace_id = trace["trace_id"]
    if corrected_intent:
        trace = {**trace, "intent": corrected_intent,
                 "team": route_to_team(corrected_intent),
                 "tool": choose_tool(corrected_intent)}
    _audit(db_path, trace_id, "hitl_decision",
           {"approved": approved, "corrected_intent": corrected_intent,
            "reason": trace.get("approval_reason")})
    if not approved:
        return {**trace, "status": "escalated_to_human",
                "reply": ("A human will take this over — nothing was filed "
                          "or sent by the agent."),
                "ticket_id": None, "needs_approval": False}
    if trace.get("tool") == "create_ticket":
        result = create_ticket(db_path, trace["intent"], trace["team"],
                               trace["clean_message"], trace["confidence"])
        trace = {**trace, "tool_result": result, "ticket_id": result["ticket_id"]}
    elif trace.get("tool") in READ_ONLY_TOOLS:
        # A read-only case paused only for low confidence / a sensitive
        # intent: approval means run the tool now, then reply with it.
        trace = {**trace, "tool_result": dispatch(trace["tool"],
                                                  intent=trace["intent"])}
    trace = {**trace, "needs_approval": False, "approved": True}
    trace = {**trace, **_draft_reply(trace)}
    _audit(db_path, trace_id, "resumed", {
        "ticket_id": trace.get("ticket_id"), "status": trace.get("status"),
        "reply": trace.get("reply")})
    return trace
