import fitz


class PDFExtractionError(ValueError):
    pass


def extract_pdf_pages(pdf_bytes: bytes) -> list[tuple[int, str]]:
    if b"%PDF-" not in pdf_bytes[:1024]:
        raise PDFExtractionError("Uploaded file is not a valid, readable PDF.")

    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as pdf:
            if not pdf.is_pdf:
                raise PDFExtractionError(
                    "Uploaded file is not a valid, readable PDF."
                )

            return [
                (page_number, page.get_text())
                for page_number, page in enumerate(pdf, start=1)
            ]
    except (fitz.FileDataError, RuntimeError, ValueError) as exc:
        raise PDFExtractionError(
            "Uploaded file is not a valid, readable PDF."
        ) from exc
