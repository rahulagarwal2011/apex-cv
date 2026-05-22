"""HTML, PDF, and JSON batch inspection report generator using Jinja2 + WeasyPrint."""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader
from loguru import logger
from pydantic import BaseModel

from src.config import settings
from src.inference.infer import InferResult


class DefectiveImageReport(BaseModel):
    """Schema for a single defective image in the JSON report."""
    image: str
    confidence: float
    defect_map: str | None = None
    bbox: list[int] | None = None


class ReportSummary(BaseModel):
    """Aggregate statistics for an inspection batch."""
    total_inspected: int
    total_defective: int
    pass_rate: float
    avg_confidence_defective: float


class InspectionReport(BaseModel):
    """Full JSON inspection report schema."""
    report_id: str
    generated_at: str
    lot: str
    batch_date: str
    model_version: str
    threshold: float
    summary: ReportSummary
    defective_images: list[DefectiveImageReport]


def generate_json_report(
    results: list[InferResult],
    lot: str = "unknown",
    output_dir: Path | None = None,
) -> Path:
    """Generate a structured JSON inspection report.

    Args:
        results: List of inference results for the batch.
        lot: Lot identifier.
        output_dir: Output directory (uses config default if None).

    Returns:
        Path to the saved JSON report file.
    """
    output_dir = output_dir or Path(settings.reporting.report_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    total = len(results)
    defective = [r for r in results if r.is_defective]
    pass_count = total - len(defective)
    pass_rate = pass_count / total if total > 0 else 1.0
    avg_conf = (
        sum(r.anomaly_score for r in defective) / len(defective)
        if defective else 0.0
    )

    threshold = results[0].threshold_used if results else 0.5

    report = InspectionReport(
        report_id=str(uuid.uuid4()),
        generated_at=datetime.now().isoformat(),
        lot=lot,
        batch_date=datetime.now().strftime("%Y-%m-%d"),
        model_version=settings.project.version,
        threshold=threshold,
        summary=ReportSummary(
            total_inspected=total,
            total_defective=len(defective),
            pass_rate=round(pass_rate, 4),
            avg_confidence_defective=round(avg_conf, 4),
        ),
        defective_images=[
            DefectiveImageReport(
                image=r.filename,
                confidence=round(r.anomaly_score, 4),
                defect_map=str(r.heatmap_path) if r.heatmap_path else None,
                bbox=list(r.bbox) if r.bbox else None,
            )
            for r in defective
        ],
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = output_dir / f"{lot}_{timestamp}.json"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    logger.info("JSON report saved to {}", json_path)
    return json_path


def _render_html(
    results: list[InferResult],
    vlm_diagnoses: dict[str, dict],
    lot: str,
    threshold: float,
) -> str:
    """Render the Jinja2 HTML report template.

    Args:
        results: List of inference results.
        vlm_diagnoses: Dict mapping filename to VLM diagnosis dict.
        lot: Lot identifier.
        threshold: Decision threshold used.

    Returns:
        Rendered HTML string.
    """
    template_dir = Path(__file__).resolve().parent.parent.parent / "templates"
    env = Environment(loader=FileSystemLoader(str(template_dir)), autoescape=True)
    template = env.get_template("report.html")

    total = len(results)
    defective = [r for r in results if r.is_defective]
    pass_count = total - len(defective)
    pass_rate = pass_count / total * 100.0 if total > 0 else 100.0

    return template.render(
        lot=lot,
        date=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        total=total,
        pass_count=pass_count,
        fail_count=len(defective),
        pass_rate=round(pass_rate, 1),
        threshold=threshold,
        model_version=settings.project.version,
        results=[r.model_dump() for r in results],
        defective=[r.model_dump() for r in defective],
        vlm_diagnoses=vlm_diagnoses,
    )


def generate_html_report(
    results: list[InferResult],
    vlm_diagnoses: dict[str, dict] | None = None,
    lot: str = "unknown",
    output_dir: Path | None = None,
) -> Path:
    """Generate and save an HTML inspection report.

    Args:
        results: List of inference results.
        vlm_diagnoses: Optional dict of VLM diagnoses keyed by filename.
        lot: Lot identifier.
        output_dir: Output directory (uses config default if None).

    Returns:
        Path to the saved HTML file.
    """
    output_dir = output_dir or Path(settings.reporting.report_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    threshold = results[0].threshold_used if results else 0.5
    html = _render_html(results, vlm_diagnoses or {}, lot, threshold)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    html_path = output_dir / f"{lot}_{timestamp}.html"
    html_path.write_text(html, encoding="utf-8")
    logger.info("HTML report saved to {}", html_path)

    return html_path


def generate_pdf_report(
    html_path: Path,
    output_dir: Path | None = None,
) -> Path | None:
    """Convert an HTML report to PDF using WeasyPrint.

    Args:
        html_path: Path to the HTML report file.
        output_dir: Output directory (same as HTML if None).

    Returns:
        Path to the saved PDF file, or None if conversion fails.
    """
    if not html_path.exists():
        logger.error("HTML report not found: {}", html_path)
        return None

    output_dir = output_dir or html_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    pdf_path = output_dir / f"{html_path.stem}.pdf"

    try:
        from weasyprint import HTML
        HTML(filename=str(html_path)).write_pdf(str(pdf_path))
        logger.info("PDF report saved to {}", pdf_path)
        return pdf_path
    except ImportError:
        logger.warning("WeasyPrint not available — skipping PDF generation")
        return None
    except Exception:
        logger.exception("PDF generation failed for {}", html_path)
        return None
