# Ticket Triage — Fine-Tuned DistilBERT vs. TF-IDF Baseline

Banking support-message classifier over BANKING77 (77 intents), scaled into an
agentic chatbot that routes a message to the right support team, with
human-in-the-loop (HITL) approval, agent security, and a test harness.

Submitted spec: `../project-specification-doc-ticket-triage-agentic-flow.md`
(1,248 words, submitted to Blackboard Nov 10, 2026 at 12:03 PM Central,
confirmation `e5f600e124d5478b8b526c10d159121a`).

## Success criteria (from the spec)

- Macro-F1 ≥ 0.90
- ≥ 5 macro-F1 points above the TF-IDF + logistic-regression baseline
- Same stratified 80/10/10 split and same metrics for both models

## Team

- Sujoy Paul Dakkumalla — GitHub: [@joy1302](https://github.com/joy1302) (individual project, Dallas Baptist University, Fall 2026 Deep Learning, COSC-4361 / MSAIS-5305)

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Load BANKING77, clean it, write the stratified 80/10/10 split
python -m src.data

# TF-IDF + logistic-regression baseline (minutes, CPU only)
python -m src.baseline
```

Results land in `results/` (`baseline_metrics.json`,
`baseline_classification_report.txt`, `baseline_confusion_matrix.png`).
The evaluation code in `src/evaluate.py` is reused for DistilBERT, so the
comparison is on identical splits and metrics.

## Baseline result — run Nov 10, 2026

- Data: 13,083 raw BANKING77 rows → 13,071 after de-duplication (12 removed),
  77 intents; stratified split train 10,456 / val 1,307 / test 1,308 (seed 42).
- TF-IDF (1–2 grams, 20k features) + logistic regression (C=10):
  **test accuracy 0.8983, macro-F1 0.8983** (n=1,308).
- Implication: the spec's bar is macro-F1 ≥ 0.90 **and** ≥ 5 points above
  baseline, so DistilBERT needs ~0.948 macro-F1. Ambitious — report both
  numbers honestly in the Progress Report (Nov 24) if it lands lower.
  See `src/train_distilbert.py` docstring.

## DistilBERT result — run Nov 21, 2026 (Colab, T4 GPU, 3 epochs)

- Fine-tuned DistilBERT: **test accuracy 0.8861, macro-F1 0.8748**
  (n=1,308) — 2.35 points **below** the TF-IDF baseline (0.8983), below
  the 0.90 bar and the 0.9483 +5-pt bar. Real result, not a file error:
  the metrics JSON and classification report agree, and the run was
  likely undertrained — worst intents are the virtual-card cluster
  (`virtual_card_not_working` F1 0.00, `get_disposable_virtual_card`
  0.47, `disposable_card_limits` 0.58).
- Progress Report submitted to Blackboard Nov 21, 2026 at 11:54 AM PST
  (early, for the Tue Nov 24 3:00 PM Central deadline) as
  `progress-report-ticket-triage.pdf` (10 pages), confirmation
  `2f258a17e18745d1b5a9ec3aef23e516`, with the honest 0.8748 vs 0.8983.
- Next, before the Dec 8 final code: retrain with more epochs (5) and
  class-weighted loss for the virtual-card cluster, then swap the winner
  into the agent router. **Ready Nov 21:** the retrain is prepared as
  `notebooks/train_distilbert_retrain_colab.ipynb` (Colab, T4 GPU,
  ~35–50 min) mirroring `src/train_distilbert_retrain.py` — same split,
  seed, and lr as v1, only 5 epochs + inverse-frequency class weights
  (0.75–2.26; `virtual_card_not_working` 2.09). It writes separate
  `distilbert_retrain_metrics.json` / `..._classification_report.txt`,
  so the v1 files are untouched. The comparison chart in the report is now
  reproducible: `python -m src.plot_results` regenerates it from
  `results/*_metrics.json` (the baseline confusion matrix already comes
  from `src/evaluate.py`).

## Agent v1 — built Nov 11, 2026 (harness 8/8 passing)

`src/agent.py` (LangGraph loop) + `src/tools.py` (allowlisted tools) +
`src/test_harness.py` (scripted conversations). Flow: classify → route
to a team → choose a tool → run it → draft a reply → log the full trace
to SQLite (`results/agent_audit.sqlite`).

- **Router (interim):** the TF-IDF baseline, cached as
  `results/tfidf_router.joblib`. The Colab DistilBERT run landed Nov 21
  (0.8748 macro-F1, below baseline), so the swap waits on the retrain
  before Dec 8 — same interface, same split, same thresholds.
- **Tools (allowlisted only):** `faq_lookup`, `account_status_check`
  (mock data), `create_ticket` (the only DB write).
- **HITL gates:** the agent pauses — nothing filed or sent — on low
  confidence (< 0.35, grounded in the router's test-set behaviour: 0.35
  pauses 6% of correct predictions vs 20.7% at 0.60), sensitive intents
  (lost/stolen card, compromised card, terminate account, ...), or
  ticket creation (irreversible). `approve_and_continue()` resumes with
  the human's approve / reject / corrected-intent decision.
- **Harness:** `python -m src.test_harness` — 8 scripted cases (FAQ,
  paraphrase, status check, sensitive lost card approved + rejected,
  gibberish, prompt injection). 8/8 passing Nov 11; 3 tickets filed
  only after approval, 2 cases escalated with no ticket filed.

## Demo UI — built Nov 12, 2026

`app.py` — Streamlit chat demo for the Dec 8 presentation. Type a
banking message (or pick an example: FAQ, paraphrase, lost card,
gibberish) and it shows the predicted intent + top-3 confidences, the
team routed to, the tool used, and the drafted reply. When the agent
pauses for a human, Approve / Reject buttons and an optional
intent-correction dropdown run the real `approve_and_continue` path —
approving a ticket files it, rejecting escalates with nothing filed.

```bash
streamlit run app.py
```

Verified Nov 12 with Streamlit's AppTest + a live headless server
(HTTP 200): FAQ case completes, lost-card case pauses then files a
ticket on approve and escalates with no ticket on reject, and a typed
transfer-status message routes correctly. Router is still the TF-IDF
baseline; the Nov 21 DistilBERT run (0.8748) came in below it, so the
swap waits on the retrain before Dec 8.

## Layout

- `src/data.py` — load BANKING77 from Hugging Face, clean, stratified split
- `src/baseline.py` — TF-IDF + logistic regression
- `src/evaluate.py` — shared metrics: accuracy, macro-F1, per-class F1,
  confusion matrix, most-confused pairs
- `src/plot_results.py` — regenerate the baseline-vs-DistilBERT
  comparison chart from `results/*_metrics.json`
- `src/train_distilbert_retrain.py` + `notebooks/train_distilbert_retrain_colab.ipynb` — v2 retrain (5 epochs, class-weighted loss), prepared Nov 21, not yet run
- `src/agent.py` — LangGraph agent loop, team routing, HITL gates
- `src/tools.py` — allowlisted tools (FAQ, mock account status, tickets)
- `src/test_harness.py` — scripted end-to-end agent tests (8 cases)
- `data/` — cached dataset / splits (git-ignored, regenerated by `src/data.py`)
- `results/` — metrics, reports, figures (git-ignored except as noted)
- `notebooks/` — exploration / training notebooks. DistilBERT fine-tuning
  runs on free Colab GPU: open
  `notebooks/train_distilbert_colab.ipynb` in Colab, set Runtime → T4 GPU,
  Run all. It is self-contained (re-downloads BANKING77, rebuilds the same
  seed-42 split) and mirrors `src/train_distilbert.py` exactly — same
  hyperparameters, same metrics — then downloads
  `distilbert_metrics.json` / `distilbert_classification_report.txt` to
  copy into `results/`.

## Week plan (Progress Report due Nov 24, 2026 at 3:00 PM Central)

- **Week 1, Nov 10–16:** scaffold (this repo), BANKING77 + split, TF-IDF
  baseline, shared evaluation script.
- **Week 2, Nov 17–24:** fine-tune DistilBERT on Colab, compare, build
  agent v1 (LangGraph + 3 tools + HITL gates), run the test harness,
  draft the Progress Report Nov 22–23. **Done early:** report submitted
  Nov 21 (see DistilBERT result above).
- **To Dec 8:** retrain DistilBERT (5 epochs, class-weighted loss),
  swap the winner into the router, re-run harness (target 8/8),
  presentation Dec 8 at 2:00 PM Central, final code Dec 8 at 11:59 PM.

Full plan: `../deep-learning-ticket-triage-build-plan.md`

## Notes

- DistilBERT only as the core model — Jev was considered Nov 10 and Paul
  decided to keep DistilBERT only.
- Mock data only for the agent tools / tickets. No real personal or banking
  data. Secrets out of the repo.
- Fixed seeds everywhere; hyperparameters, seeds, and thresholds are
  recorded, not hard-coded into results.
