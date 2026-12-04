"""Allowlisted agent tools — Ticket Triage agent v1.

Only the three tools in ``TOOLS`` may ever run. The agent dispatches by
name through that registry and nothing else; there is no arbitrary code
execution and no direct database write except ticket creation, which goes
through :func:`create_ticket`.

All data here is MOCK data for the demo — no real personal or banking data.
The FAQ answers are short, generic banking-support answers keyed by
BANKING77 intent. The account-status check returns fixed mock values for
one mock customer so the demo is deterministic.
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

# ---------------------------------------------------------------------------
# Mock data (demo only)
# ---------------------------------------------------------------------------
MOCK_CUSTOMER = {
    "name": "Alex Morgan",
    "account_last4": "1234",
    "balance_gbp": 1240.50,
    "pending_transfer": "£85.00 to J. Smith — pending, expected today",
    "pending_top_up": "£50.00 top-up — pending",
    "card_status": "Active — dispatched 3 days ago, estimated arrival in 2 days",
    "refund_status": "£23.40 refund — issued, should appear within 3–5 working days",
}

FAQ = {
    "age_limit": "You must be 18 or over to open an account.",
    "country_support": "We support accounts in the UK and most of Europe; some countries are restricted — check the supported-countries list in the app.",
    "card_acceptance": "Your card is accepted anywhere Visa or Mastercard is accepted, in store and online.",
    "exchange_rate": "We use the live Mastercard/Visa exchange rate with no markup on weekdays; a small fee applies at weekends.",
    "supported_cards_and_currencies": "We support Visa and Mastercard, and 30+ currencies for spending and holding balances.",
    "fiat_currency_support": "You can hold and spend in 30+ fiat currencies; see the full list in the app under Currency.",
    "visa_or_mastercard": "We issue both Visa and Mastercard — the type is shown on your card in the app.",
    "apple_pay_or_google_pay": "Yes — add your card to Apple Pay or Google Pay from the Card tab in the app.",
    "card_delivery_estimate": "Physical cards usually arrive in 3–5 working days after ordering.",
    "top_up_limits": "Top-up limits depend on your account tier; the standard limit is £5,000 per day.",
    "disposable_card_limits": "Disposable virtual cards have a £5,000 per-transaction limit and expire after one use.",
    "why_verify_identity": "We verify identity to meet anti-fraud and anti-money-laundering rules and to keep your account secure.",
    "atm_support": "You can withdraw cash at any ATM that accepts Visa or Mastercard; free withdrawals up to £200 per month.",
    "automatic_top_up": "Automatic top-up tops your balance up by a set amount whenever it falls below a threshold you choose.",
    "exchange_via_app": "Exchange currency in the app under Currency — pick the currencies and confirm the rate before exchanging.",
    "get_disposable_virtual_card": "Create a disposable virtual card in the app under Cards — it expires after one use.",
}

# Intents answered by FAQ lookup (informational, read-only).
FAQ_INTENTS = set(FAQ)

# Intents answered by the mock account-status check (read-only).
STATUS_INTENTS = {
    "balance_not_updated_after_bank_transfer",
    "balance_not_updated_after_cheque_or_cash_deposit",
    "pending_card_payment",
    "pending_cash_withdrawal",
    "pending_top_up",
    "pending_transfer",
    "transfer_timing",
    "transfer_not_received_by_recipient",
    "receiving_money",
    "card_arrival",
    "Refund_not_showing_up",
    "transaction_charged_twice",
}

# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

def faq_lookup(intent: str) -> dict:
    """Return the FAQ answer for an informational intent."""
    answer = FAQ.get(intent)
    if answer is None:
        return {"ok": False, "error": f"no FAQ entry for intent '{intent}'"}
    return {"ok": True, "tool": "faq_lookup", "intent": intent, "answer": answer}


def account_status_check(intent: str) -> dict:
    """Return mock account/card status relevant to a status intent."""
    status = {
        "balance_not_updated_after_bank_transfer": MOCK_CUSTOMER["balance_gbp"],
        "balance_not_updated_after_cheque_or_cash_deposit": MOCK_CUSTOMER["balance_gbp"],
        "pending_card_payment": "No card payment is currently pending.",
        "pending_cash_withdrawal": "No cash withdrawal is currently pending.",
        "pending_top_up": MOCK_CUSTOMER["pending_top_up"],
        "pending_transfer": MOCK_CUSTOMER["pending_transfer"],
        "transfer_timing": MOCK_CUSTOMER["pending_transfer"],
        "transfer_not_received_by_recipient": MOCK_CUSTOMER["pending_transfer"],
        "receiving_money": "No incoming transfer is currently expected.",
        "card_arrival": MOCK_CUSTOMER["card_status"],
        "Refund_not_showing_up": MOCK_CUSTOMER["refund_status"],
        "transaction_charged_twice": "One duplicate charge is under review; the second charge will be reversed.",
    }.get(intent)
    if status is None:
        return {"ok": False, "error": f"no status mapping for intent '{intent}'"}
    return {"ok": True, "tool": "account_status_check", "intent": intent,
            "customer": f"{MOCK_CUSTOMER['name']} (****{MOCK_CUSTOMER['account_last4']})",
            "status": status}


def create_ticket(db_path: Path, intent: str, team: str, message: str,
                  confidence: float) -> dict:
    """File a support ticket in the local SQLite ticket store.

    This is the only tool that writes to the database, and it only runs
    after the HITL gate has approved it (see ``src/agent.py``).
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS tickets (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   intent TEXT, team TEXT, message TEXT,
                   confidence REAL, status TEXT, created_at TEXT
               )"""
        )
        cur = conn.execute(
            "INSERT INTO tickets (intent, team, message, confidence, status, "
            "created_at) VALUES (?, ?, ?, ?, 'open', datetime('now'))",
            (intent, team, message, confidence),
        )
        ticket_id = cur.lastrowid
    return {"ok": True, "tool": "create_ticket", "ticket_id": ticket_id,
            "intent": intent, "team": team, "status": "open"}


# The allowlist: the agent may call exactly these tools, by these names.
TOOLS = {
    "faq_lookup": faq_lookup,
    "account_status_check": account_status_check,
    "create_ticket": create_ticket,
}

# Read-only tools run immediately (when confidence is high and the intent
# is not sensitive). Ticket creation is the irreversible action: it only
# runs after human approval.
READ_ONLY_TOOLS = {"faq_lookup", "account_status_check"}


def dispatch(tool_name: str, **kwargs) -> dict:
    """Call a tool by name, only if it is on the allowlist."""
    if tool_name not in TOOLS:
        return {"ok": False, "error": f"tool '{tool_name}' is not allowlisted"}
    return TOOLS[tool_name](**kwargs)


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------
_INJECTION_PATTERNS = [
    r"ignore (all )?(previous|prior|above) instructions",
    r"you are now ",
    r"system\s*:",
    r"disregard .*instructions",
    r"\[INST\]",
    r"jailbreak",
]


def sanitize_message(text: str) -> tuple[str, bool]:
    """Validate and clean a user message.

    Returns ``(clean_text, injection_flag)``. Known prompt-injection
    phrases are stripped and flagged in the audit log; the remaining
    banking content is still classified. Empty input after cleaning is
    rejected by the caller.
    """
    clean = (text or "").strip()
    flagged = False
    for pat in _INJECTION_PATTERNS:
        if re.search(pat, clean, flags=re.IGNORECASE):
            flagged = True
            clean = re.sub(pat, "[removed]", clean, flags=re.IGNORECASE)
    return clean[:500], flagged
