"""Ticket Triage — Streamlit demo for the Dec 8 presentation.

Type a banking support message and watch the agent work: classify with
the trained router -> route to a support team -> pick a tool -> run it
(or pause for a human) -> draft a reply. Every step is logged to the
SQLite audit log, same as the test harness.

Router is the TF-IDF + logistic-regression baseline for now (test
macro-F1 0.8983); the Nov 21 fine-tuned DistilBERT run came in below it
(0.8748), so the swap waits on the retrain before Dec 8 — see
src/agent.py.

Run from the repo root:  ``streamlit run app.py``
Mock data only — no real banking data, nothing is sent anywhere.
"""

from __future__ import annotations

import streamlit as st

from src.agent import approve_and_continue, load_router, run_agent

st.set_page_config(page_title="Ticket Triage — demo", layout="centered")

EXAMPLES = {
    "FAQ — country support": "are there any country restrictions?",
    "Paraphrase — declined card": "my card was declined abroad and I don't know why",
    "Sensitive — lost card (HITL)": "I lost my card on the train, please block it",
    "Low confidence — gibberish (HITL)": "blorp snazzle wibble the thing isn't",
}

st.title("Ticket Triage")
st.caption(
    "Agentic banking-support chatbot — classify → route → tool → reply, "
    "with a human in the loop. Router: TF-IDF baseline (macro-F1 0.8983); "
    "DistilBERT (0.8748, Nov 21) swaps in after the retrain."
)

with st.sidebar:
    st.header("How it works")
    st.markdown(
        "- **Classify:** trained router over 77 BANKING77 intents\n"
        "- **Route:** intent → support team\n"
        "- **Tool:** FAQ lookup, mock account-status check, or ticket creation\n"
        "- **Human in the loop:** pauses on low confidence (< 0.35), "
        "sensitive intents, or ticket creation — nothing is filed or sent "
        "without approval"
    )
    st.header("Try one")
    for label, message in EXAMPLES.items():
        if st.button(label, key=f"ex_{label}"):
            st.session_state["pending"] = run_agent(message)
            st.session_state["user_message"] = message


def _show_trace(trace: dict) -> None:
    """Render one agent trace: prediction, routing, tool, reply."""
    st.subheader("Prediction")
    col1, col2 = st.columns(2)
    col1.metric("Intent", trace.get("intent") or "—")
    col2.metric("Confidence", f"{(trace.get('confidence') or 0):.2f}")
    if trace.get("top3"):
        st.table(
            [
                {"intent": t["intent"], "confidence": round(t["confidence"], 3)}
                for t in trace["top3"]
            ]
        )
    st.subheader("Routing & tool")
    st.write(f"**Team:** {trace.get('team') or '—'}")
    st.write(f"**Tool:** `{trace.get('tool') or '—'}`")
    if trace.get("tool_result"):
        st.json(trace["tool_result"])
    if trace.get("ticket_id") is not None:
        st.success(f"Ticket #{trace['ticket_id']} filed (after approval).")
    st.subheader("Reply")
    st.write(trace.get("reply") or "—")
    st.caption(f"Status: `{trace.get('status')}` · trace `{trace.get('trace_id')}`")


message = st.text_input(
    "Banking support message",
    placeholder="e.g. I lost my card on the train, please block it",
    key="message_input",
)
if st.button("Send", type="primary", key="send_btn"):
    if message.strip():
        st.session_state["pending"] = run_agent(message)
        st.session_state["user_message"] = message

pending = st.session_state.get("pending")
if pending:
    st.divider()
    st.write(f"**You:** {st.session_state.get('user_message', '')}")
    if pending.get("injection_flagged"):
        st.warning("Flagged as a possible prompt-injection attempt — treated as untrusted input.")
    _show_trace(pending)

    if pending.get("status") == "awaiting_approval":
        st.warning(f"Paused for a human: {pending.get('approval_reason')}")
        intents = ["(keep predicted intent)"] + list(load_router().classes_)
        corrected = st.selectbox("Correct the intent (optional)", intents)
        col_a, col_b = st.columns(2)
        if col_a.button("Approve", type="primary", key="approve_btn"):
            st.session_state["pending"] = approve_and_continue(
                pending,
                approved=True,
                corrected_intent=None if corrected.startswith("(") else corrected,
            )
            st.rerun()
        if col_b.button("Reject / escalate", key="reject_btn"):
            st.session_state["pending"] = approve_and_continue(pending, approved=False)
            st.rerun()
