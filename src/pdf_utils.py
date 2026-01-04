import os
from dataclasses import dataclass
from typing import Optional

from weasyprint import HTML


@dataclass
class PdfExportResult:
    pdf_path: str
    encrypted_pdf_path: Optional[str] = None


def render_html_to_pdf(html: str, out_pdf_path: str) -> str:
    os.makedirs(os.path.dirname(out_pdf_path), exist_ok=True)
    HTML(string=html).write_pdf(out_pdf_path)
    return out_pdf_path


def encrypt_pdf_pypdf(in_pdf_path: str, out_pdf_path: str, password: str) -> str:
    """
    Uses pypdf (preferred per requirement) to password-protect the PDF.
    """
    from pypdf import PdfReader, PdfWriter

    reader = PdfReader(in_pdf_path)
    writer = PdfWriter()
    for page in reader.pages:
        writer.add_page(page)

    writer.encrypt(password)

    os.makedirs(os.path.dirname(out_pdf_path), exist_ok=True)
    with open(out_pdf_path, "wb") as f:
        writer.write(f)

    return out_pdf_path


def export_report_pdf(
    html: str,
    out_dir: str,
    base_name: str = "radiology_report",
    encrypt: bool = False,
    password: str = "",
) -> PdfExportResult:
    """
    Exports:
      - PDF via WeasyPrint
      - Optional encryption via pypdf
    """
    os.makedirs(out_dir, exist_ok=True)

    pdf_path = os.path.join(out_dir, f"{base_name}.pdf")
    render_html_to_pdf(html, pdf_path)

    encrypted_path = None
    if encrypt:
        if not password:
            raise ValueError("encrypt=True but password is empty")
        encrypted_path = os.path.join(out_dir, f"{base_name}_encrypted.pdf")
        encrypt_pdf_pypdf(pdf_path, encrypted_path, password)

    return PdfExportResult(pdf_path=pdf_path, encrypted_pdf_path=encrypted_path)
