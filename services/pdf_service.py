import os
from typing import List

import numpy as np
import pdfplumber
from PIL import Image
import pypdfium2 as pdfium

try:
    from rapidocr_onnxruntime import RapidOCR
except ImportError:  # pragma: no cover - optional dependency for OCR fallback
    RapidOCR = None


OCR_READER = RapidOCR() if RapidOCR else None


def _ocr_image(image) -> str:
    """Run OCR on a PIL image or image array and return the extracted text."""
    if OCR_READER is None:
        return ""

    try:
        if hasattr(image, "mode"):
            image = image.convert("RGB")
            image = np.array(image)
        results, _ = OCR_READER(image)
    except Exception:
        return ""

    if not results:
        return ""

    lines: List[str] = []
    for result in results:
        if not isinstance(result, (list, tuple)) or len(result) < 2:
            continue
        text = str(result[1]).strip()
        if text:
            lines.append(text)

    return "\n".join(lines).strip()


def _ocr_pdf_pages(file_path: str) -> str:
    """Fallback OCR for scanned PDFs or PDFs with hidden text layers."""
    chunks: List[str] = []
    pdf = pdfium.PdfDocument(file_path)

    try:
        for page_index in range(len(pdf)):
            page = pdf.get_page(page_index)
            try:
                bitmap = page.render(scale=2)
                image = bitmap.to_pil()
                page_text = _ocr_image(image)
                if page_text and page_text.strip():
                    chunks.append(page_text.strip())
            finally:
                page.close()
    finally:
        pdf.close()

    return "\n".join(chunks).strip()


def extract_text_from_image(file_path: str) -> str:
    """Extract text from a scanned image file using OCR."""
    if not file_path or not os.path.exists(file_path):
        raise FileNotFoundError(f"Image file not found: {file_path}")

    try:
        with Image.open(file_path) as image:
            extracted_text = _ocr_image(image)
    except Exception as exc:
        raise ValueError(f"Failed to read image file: {file_path}. Reason: {exc}") from exc

    if not extracted_text or not extracted_text.strip():
        raise ValueError(f"No readable text found in image: {file_path}")

    return extracted_text.strip()


def extract_text_from_pdf(file_path: str) -> str:
    """Extract text from a PDF file safely and return a single concatenated string.

    Handles unreadable or encrypted PDFs gracefully by raising a ValueError instead of
    crashing the application.
    """
    if not file_path or not os.path.exists(file_path):
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    text_chunks: List[str] = []

    try:
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                if page is None:
                    continue

                page_text = page.extract_text()
                if page_text and page_text.strip():
                    text_chunks.append(page_text.strip())

                if not page_text or len(page_text.strip()) < 20:
                    try:
                        fallback_text = page.extract_text(x_tolerance=1, y_tolerance=1)
                        if fallback_text and fallback_text.strip():
                            text_chunks.append(fallback_text.strip())
                    except Exception:
                        pass
    except Exception as exc:
        raise ValueError(f"Failed to read PDF file: {file_path}. Reason: {exc}") from exc

    cleaned_text = "\n".join(text_chunks).strip()
    if not cleaned_text:
        ocr_text = _ocr_pdf_pages(file_path)
        if ocr_text:
            return ocr_text
        raise ValueError(f"No readable text found in PDF: {file_path}")

    return cleaned_text
