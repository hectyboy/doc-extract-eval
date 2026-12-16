from __future__ import annotations

import csv
import io
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from pypdf import PdfReader

from alerts import send_review_alert
from pipeline import extract_invoice
from storage import (
    get_dashboard_stats,
    get_invoice,
    init_db,
    list_invoices,
    save_result,
    update_review_status,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB hard cap


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(title="Doc Extract & Review Dashboard", lifespan=lifespan)


class ReviewRequest(BaseModel):
    status: Literal["approved", "rejected"]
    reviewer_note: str = Field(default="", max_length=500)


def _extract_upload_text(filename: str, data: bytes) -> str:
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 5 MB limit.")

    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        try:
            reader = PdfReader(io.BytesIO(data))
            pages = [(page.extract_text() or "").strip() for page in reader.pages]
            text = "\n\n".join(p for p in pages if p).strip()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not parse PDF: {exc}") from exc
        if not text:
            raise HTTPException(
                status_code=422,
                detail="PDF contains no selectable text (scanned image PDFs require OCR/vision).",
            )
        return text

    if ext in {".txt", ".md", ".csv", ".json", ""}:
        return data.decode("utf-8", errors="replace").strip()

    raise HTTPException(
        status_code=400,
        detail=f"Unsupported file type '{ext}'. Upload a .pdf or .txt file.",
    )


def _csv_safe(value: Any) -> Any:
    if isinstance(value, str) and value and value[0] in ("=", "+", "-", "@"):
        return f"'{value}"
    return value


@app.get("/")
def serve_dashboard() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="static/index.html not found.")
    return FileResponse(index_path)


@app.get("/api/invoices")
def api_list_invoices(status: str = "all") -> dict[str, Any]:
    return {
        "stats": get_dashboard_stats(),
        "invoices": list_invoices(status=status, limit=100),
    }


@app.post("/api/extract")
def api_extract_invoice(
    background_tasks: BackgroundTasks,
    raw_text: str = Form(default=""),
    file: UploadFile | None = File(default=None),
) -> dict[str, Any]:
    if file is not None and file.filename:
        source_name = Path(file.filename).name
        text = _extract_upload_text(source_name, file.file.read())
    else:
        source_name = "pasted_text.txt"
        text = raw_text.strip()

    if not text:
        raise HTTPException(status_code=400, detail="Provide invoice text or upload a .pdf/.txt file.")

    try:
        result = extract_invoice(text)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Extraction failed: {exc}") from exc

    invoice_id = save_result(source_name=source_name, raw_text=text, result=result)

    if result.needs_human_review:
        ext = result.final_extraction
        background_tasks.add_task(
            send_review_alert,
            vendor=ext.vendor_name,
            total=ext.total,
            currency=ext.currency,
            issues=result.final_validation.issues,
            invoice_id=invoice_id,
            cost_usd=result.total_cost_usd,
        )

    return {
        "invoice": get_invoice(invoice_id),
        "stats": get_dashboard_stats(),
    }


@app.post("/api/invoices/{invoice_id}/review")
def api_review_invoice(invoice_id: int, payload: ReviewRequest) -> dict[str, Any]:
    updated = update_review_status(
        invoice_id=invoice_id,
        status=payload.status,
        reviewer_note=payload.reviewer_note,
    )
    if not updated:
        raise HTTPException(status_code=404, detail=f"Invoice #{invoice_id} not found.")

    return {
        "invoice": get_invoice(invoice_id),
        "stats": get_dashboard_stats(),
    }


@app.get("/api/invoices/export.csv")
def api_export_csv() -> StreamingResponse:
    rows = list_invoices(status="all", limit=1000)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "id",
            "created_at",
            "status",
            "vendor_name",
            "invoice_number",
            "invoice_date",
            "currency",
            "subtotal",
            "tax",
            "discount",
            "total",
            "model_used",
            "escalated",
            "cost_usd",
            "reviewer_note",
        ]
    )
    for r in rows:
        writer.writerow(
            [
                r["id"],
                r["created_at"],
                r["status"],
                _csv_safe(r["vendor_name"]),
                _csv_safe(r["invoice_number"] or ""),
                r["invoice_date"] or "",
                r["currency"],
                r["subtotal"],
                r["tax"],
                r["discount"],
                r["total"],
                r["model_used"],
                r["escalated"],
                r["cost_usd"],
                _csv_safe(r["reviewer_note"]),
            ]
        )

    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=invoices_export.csv"},
    )