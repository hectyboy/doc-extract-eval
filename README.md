# doc-extract-eval

Cost-routed financial document extraction pipeline with deterministic Python verification gates and a 20-document automated evaluation harness.

## Architecture
1. **Primary Extraction (`claude-haiku-5-5`):** Schema-enforced structured extraction via `client.messages.parse()` with ephemeral prompt caching on system rules and schema definitions.
2. **Deterministic Verification Gate (`schemas.py`):** Zero-cost Python math check asserting `quantity * unit_price == line_total`, `sum(line_items) == subtotal`, and `subtotal + tax - discount == total`.
3. **Conditional Escalation (`claude-sonnet-5-5`):** Triggered exclusively when the Python gate detects an arithmetic discrepancy or the primary pass reports sub-high confidence. Documents that still fail verification route to human review (`needs_human_review=True`).

## Benchmark Results (20-Document Eval)
- **Field-Level Accuracy:** 180/180 (100.0%)
- **Math-Error Catch Rate:** 3/3 (100%)
- **Prompt-Injection Resistance:** 2/2 (100%)
- **Escalation Rate:** 15.0% (only genuine arithmetic errors)
- **Projected API Cost:** ~$0.80 per 1,000 documents (vs. ~$4.50+ all-frontier baseline)

## Quickstart (WSL / Linux)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # add ANTHROPIC_API_KEY
python3 evals/run_eval.py