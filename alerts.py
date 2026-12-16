from __future__ import annotations

import logging
import os
import urllib.error
import urllib.request

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("doc-extract-eval.alerts")
NTFY_BASE_URL = "https://ntfy.sh"


def send_review_alert(
    vendor: str,
    total: float,
    currency: str,
    issues: list[str],
    invoice_id: int | None = None,
    cost_usd: float | None = None,
) -> bool:
    """Send a push notification via ntfy.sh when an invoice requires human review.

    Fails gracefully so a network outage never crashes invoice processing.
    """
    topic = os.getenv("NTFY_TOPIC", "").strip()
    if not topic or topic == "your_private_topic_here":
        logger.info("NTFY_TOPIC not configured; skipping push notification.")
        return False

    ref = f"#{invoice_id} " if invoice_id is not None else ""
    title = f"Invoice Review Required {ref}({vendor[:40]})"
    # HTTP headers must remain ASCII-safe; use ntfy Tags header for icons
    safe_title = title.encode("ascii", errors="ignore").decode("ascii")

    lines = [
        f"Vendor: {vendor}",
        f"Printed Total: {total:.2f} {currency}",
    ]
    if cost_usd is not None:
        lines.append(f"API Cost: ${cost_usd:.5f}")
    if issues:
        lines.append("Math Gate Flags:")
        lines.extend(f"- {issue}" for issue in issues[:3])

    body = "\n".join(lines).encode("utf-8")
    req = urllib.request.Request(
        url=f"{NTFY_BASE_URL}/{topic}",
        data=body,
        method="POST",
        headers={
            "Title": safe_title,
            "Priority": "high",
            "Tags": "warning,receipt",
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return 200 <= resp.status < 300
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        logger.warning("Failed to send ntfy alert: %s", exc)
        return False


if __name__ == "__main__":
    sent = send_review_alert(
        vendor="Apex Freight Logistics",
        total=167.50,
        currency="USD",
        issues=["Total mismatch: subtotal(157.5) + tax(0.0) = 157.5, printed=167.5."],
        invoice_id=1,
        cost_usd=0.0042,
    )
    print("ALERT SENT:", sent)