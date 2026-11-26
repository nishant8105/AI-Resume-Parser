import io
from pypdf import PdfReader
from pypdf.errors import PdfReadError


def extract_text_from_pdf(file):
    """
    Extract text from an uploaded PDF file (or BytesIO / file path).
    Handles encrypted, password-protected, or malformed PDFs gracefully.
    """
    if hasattr(file, "seek"):
        file.seek(0)

    try:
        reader = PdfReader(file)

        # Handle password protection/encryption if empty password allows reading
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as decrypt_error:
                raise ValueError("The uploaded PDF is password protected and cannot be read.") from decrypt_error

        pages_text = []
        for index, page in enumerate(reader.pages):
            try:
                extracted = page.extract_text()
                if extracted:
                    pages_text.append(extracted)
            except Exception:
                continue

        return "\n".join(pages_text).strip()

    except PdfReadError as error:
        raise ValueError(f"Corrupted or invalid PDF file: {error}") from error
