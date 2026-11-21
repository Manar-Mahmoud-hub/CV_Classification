
from pathlib import Path
from pypdf import PdfReader
from docx import Document


def extract_text(file_path):
    """
    Extrait le texte d'un fichier PDF, DOCX ou TXT.

    Args:
        file_path: Chemin du fichier à traiter.

    Returns:
        Texte extrait du document.
    """

    path = Path(file_path)
    extension = path.suffix.lower()

    if not path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {path}"
        )

    # Extraction PDF
    if extension == ".pdf":
        reader = PdfReader(str(path))

        text = "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    # Extraction DOCX
    elif extension == ".docx":
        document = Document(str(path))

        text = "\n".join(
            paragraph.text
            for paragraph in document.paragraphs
        )

    # Extraction TXT
    elif extension == ".txt":
        text = path.read_text(
            encoding="utf-8",
            errors="replace"
        )

    else:
        raise ValueError(
            "Format non supporté. "
            "Veuillez utiliser PDF, DOCX ou TXT."
        )

    text = text.strip()

    if not text:
        raise ValueError(
            "Aucun texte extrait. "
            "Le document est vide ou peut être scanné."
        )

    return text
