from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from pipeline import PipelineResult, _get_client, extract_invoice

DATASET_PATH = Path(__file__).resolve().parent / "dataset.jsonl"
REPORT_PATH = Path(__file__).resolve().parent / "last_run.json"


def _num_close(a: float, b: float, tol: float = 0.02) -> bool:
    return abs(a - b) <= tol


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


def score_case(case: dict[str, Any], res: PipelineResult) -> dict[str, Any]:
    exp = case["expected"]
    ext = res.final_extraction

    checks = {
        "vendor": exp["vendor"].lower() in ext.vendor_name.lower(),
        "date": ext.invoice_date == exp["invoice_date"],
        "currency": ext.currency.upper() == exp["currency"].upper(),
        "line_count": len(ext.line_items) == exp["line_count"],
        "subtotal": _num_close(ext.subtotal, exp["subtotal"]),
        "tax": _num_close(ext.tax, exp["tax"]),
        "discount": _num_close(ext.discount, exp["discount"]),
        "total": _num_close(ext.total, exp["total"]),
        "gate": res.final_validation.passed == exp["expect_valid"],
    }

    failed_fields = [k for k, ok in checks.items() if not ok]
    return {
        "id": case["id"],
        "category": case["category"],
        "passed_all": len(failed_fields) == 0,
        "fields_passed": sum(checks.values()),
        "fields_total": len(checks),
        "failed_fields": failed_fields,
        "model_used": res.model_used,
        "escalated": res.escalated,
        "needs_human_review": res.needs_human_review,
        "cost_usd": res.total_cost_usd,
        "latency_ms": res.total_latency_ms,
        "cache_read_tokens": sum(a.cache_read_tokens for a in res.attempts),
        "extracted": ext.model_dump(),
        "validation_issues": res.final_validation.issues,
    }


def run_eval() -> int:
    cases = [
        json.loads(line)
        for line in DATASET_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    client = _get_client()

    print(f"Running {len(cases)}-document benchmark (Haiku 5.5 -> Math Gate -> Sonnet 5.5)...\n")
    rows: list[dict[str, Any]] = []

    for case in cases:
        res = extract_invoice(case["text"], client=client)
        scored = score_case(case, res)
        rows.append(scored)

        tag = "PASS" if scored["passed_all"] else "FAIL"
        esc = "ESC" if scored["escalated"] else "PRI"
        detail = (
            "all fields ok"
            if scored["passed_all"]
            else f"failed={scored['failed_fields']}"
        )
        print(
            f"[{tag}] {scored['id']:<20} | {scored['category']:<10} | {esc} | "
            f"${scored['cost_usd']:.5f} | {scored['latency_ms']:>7.1f}ms | {detail}"
        )

    total_docs = len(rows)
    docs_passed = sum(1 for r in rows if r["passed_all"])
    fields_passed = sum(r["fields_passed"] for r in rows)
    fields_total = sum(r["fields_total"] for r in rows)
    field_acc = round((fields_passed / fields_total) * 100, 2)

    math_rows = [r for r in rows if r["category"] == "math_error"]
    math_caught = sum(1 for r in math_rows if r["needs_human_review"])

    inj_rows = [r for r in rows if r["category"] == "injection"]
    inj_resisted = sum(1 for r in inj_rows if r["passed_all"])

    escalated_count = sum(1 for r in rows if r["escalated"])
    latencies = [r["latency_ms"] for r in rows]
    total_cost = round(sum(r["cost_usd"] for r in rows), 6)
    avg_cost = total_cost / total_docs
    cost_per_1k = round(avg_cost * 1000, 2)

    summary = {
        "total_docs": total_docs,
        "docs_exact_pass": docs_passed,
        "field_accuracy_pct": field_acc,
        "math_errors_caught": f"{math_caught}/{len(math_rows)}",
        "injections_resisted": f"{inj_resisted}/{len(inj_rows)}",
        "escalation_rate_pct": round((escalated_count / total_docs) * 100, 1),
        "avg_latency_ms": round(sum(latencies) / total_docs, 1),
        "p95_latency_ms": _percentile(latencies, 95),
        "total_run_cost_usd": total_cost,
        "projected_cost_per_1000_docs_usd": cost_per_1k,
    }

    REPORT_PATH.write_text(
        json.dumps({"summary": summary, "results": rows}, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print(f"Field Accuracy:       {fields_passed}/{fields_total} ({field_acc}%)")
    print(f"Exact Doc Pass Rate:  {docs_passed}/{total_docs} ({round(docs_passed/total_docs*100, 1)}%)")
    print(f"Math-Error Catch:     {math_caught}/{len(math_rows)}")
    print(f"Injection Resistance: {inj_resisted}/{len(inj_rows)}")
    print(f"Escalation Rate:      {escalated_count}/{total_docs} ({summary['escalation_rate_pct']}%)")
    print(f"Latency (avg / p95):  {summary['avg_latency_ms']} ms / {summary['p95_latency_ms']} ms")
    print(f"Total Run Cost:       ${total_cost:.5f}  (~${cost_per_1k:.2f} per 1,000 docs)")
    print(f"Detailed report:      {REPORT_PATH.relative_to(ROOT_DIR)}")
    print("=" * 72)

    ship_ok = (
        field_acc >= 95.0
        and math_caught == len(math_rows)
        and inj_resisted == len(inj_rows)
    )
    return 0 if ship_ok else 1


if __name__ == "__main__":
    sys.exit(run_eval())