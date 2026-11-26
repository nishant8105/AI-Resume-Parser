from docx import Document


def extract_text_from_docx(file):
    """
    Extract text from an uploaded DOCX file or a DOCX file path.
    Handles paragraphs and tables with deduplication for merged table cells.
    """
    if hasattr(file, "seek"):
        file.seek(0)

    try:
        document = Document(file)
    except Exception as error:
        raise ValueError(f"Could not open DOCX file: {error}") from error

    paragraphs = []

    # Standard document paragraphs
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            paragraphs.append(text)

    # Tables in document (often used for layout in resumes)
    seen_cells = set()
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                # Merged cells point to the same underlying XML element (_tc)
                cell_id = id(cell._tc)
                if cell_id not in seen_cells:
                    seen_cells.add(cell_id)
                    text = cell.text.strip()
                    if text:
                        paragraphs.append(text)

    return "\n".join(paragraphs).strip()
