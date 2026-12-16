from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class LineItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str = Field(description="Item or service description")
    quantity: float = Field(description="Quantity billed (use 1.0 if unstated)")
    unit_price: float = Field(description="Price per single unit before tax")
    line_total: float = Field(description="Line total as printed on the invoice")


class InvoiceExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ambiguity_notes: str = Field(
        default="",
        description="Brief 1-sentence note on currency, date format (MM/DD vs DD/MM), OCR noise, or math issues",
    )
    vendor_name: str = Field(description="Seller or merchant name")
    currency: str = Field(default="USD", description="3-letter ISO currency code")
    invoice_number: str | None = Field(default=None, description="Invoice or receipt ID if present")
    invoice_date: str | None = Field(default=None, description="ISO date YYYY-MM-DD if present")
    line_items: list[LineItem] = Field(description="All itemized charges listed on the document")
    subtotal: float = Field(description="Subtotal before tax and discounts")
    tax: float = Field(default=0.0, description="Total tax amount (0.0 if none)")
    discount: float = Field(default=0.0, description="Total discount as a positive number (0.0 if none)")
    total: float = Field(description="Final amount due")
    confidence: Literal["high", "medium", "low"] = Field(
        description="Extraction confidence based on document clarity"
    )

class ValidationReport(BaseModel):
    passed: bool
    issues: list[str]
    computed_subtotal: float
    computed_total: float
    should_escalate: bool


def validate_invoice(invoice: InvoiceExtraction, tolerance: float = 0.02) -> ValidationReport:
    """Deterministic Python verification gate. Catches math hallucinations at $0 cost."""
    issues: list[str] = []

    if not invoice.vendor_name.strip():
        issues.append("Missing vendor_name.")
    if not invoice.line_items:
        issues.append("No line_items extracted.")
    if invoice.total < 0 or invoice.subtotal < 0 or invoice.tax < 0 or invoice.discount < 0:
        issues.append("Negative monetary amount detected in totals/tax/discount.")

    computed_subtotal = 0.0
    for idx, item in enumerate(invoice.line_items, start=1):
        expected_line = round(item.quantity * item.unit_price, 2)
        if abs(expected_line - item.line_total) > tolerance:
            issues.append(
                f"Line {idx} ('{item.description}') mismatch: "
                f"{item.quantity} * {item.unit_price} = {expected_line}, got {item.line_total}."
            )
        computed_subtotal += item.line_total

    computed_subtotal = round(computed_subtotal, 2)
    if invoice.line_items and abs(computed_subtotal - invoice.subtotal) > tolerance:
        issues.append(
            f"Subtotal mismatch: sum(line_items)={computed_subtotal}, extracted subtotal={invoice.subtotal}."
        )

    computed_total = round(invoice.subtotal + invoice.tax - invoice.discount, 2)
    if abs(computed_total - invoice.total) > tolerance:
        issues.append(
            f"Total mismatch: subtotal({invoice.subtotal}) + tax({invoice.tax}) "
            f"- discount({invoice.discount}) = {computed_total}, extracted total={invoice.total}."
        )

    passed = len(issues) == 0
    
    should_escalate = (not passed) or (invoice.confidence == "low")
    
    return ValidationReport(
        passed=passed,
        issues=issues,
        computed_subtotal=computed_subtotal,
        computed_total=computed_total,
        should_escalate=should_escalate,
    )