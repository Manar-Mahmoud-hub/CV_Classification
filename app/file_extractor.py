
from pathlib import Path

from pypdf import PdfReader
from docx import Document
import pymupdf
import pytesseract


# Configuration du moteur Tesseract sous Windows
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


def extract_pdf_text(path):
    """
    Extrait le texte d'un PDF numérique.
    Si aucun texte n'est disponible, utilise l'OCR.
    """

    # 1. Extraction classique avec pypdf
    reader = PdfReader(str(path))

    pages_text = [
        page.extract_text() or ""
        for page in reader.pages
    ]

    text = "\n".join(pages_text).strip()

    # Reconnaissance du texte en français et en anglais
    page_text = pytesseract.image_to_string(
    image,
    lang="eng+fra"
)

    # 2. Si le PDF est scanné, utiliser l'OCR
    if len(text) < 30:
        print("Aucun texte exploitable. Démarrage de l'OCR...")

        ocr_pages = []

        document = pymupdf.open(str(path))

        try:
            for page_number, page in enumerate(document):
                print(f"OCR : page {page_number + 1}/{len(document)}")

                # Conversion de la page PDF en image
                pix = page.get_pixmap(
                    matrix=pymupdf.Matrix(2, 2),
                    alpha=False
                )

                image = pix.pil_image()

                # Reconnaissance du texte en anglais
                page_text = pytesseract.image_to_string(
                    image,
                    lang="eng+fra"
                )

                ocr_pages.append(page_text)

        finally:
            document.close()

        text = "\n".join(ocr_pages).strip()

    return text


def extract_text(file_path):
    """
    Extrait le texte d'un fichier PDF, DOCX ou TXT.
    Les PDF scannés sont traités automatiquement par OCR.
    """

    path = Path(file_path)
    extension = path.suffix.lower()

    if not path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {path}"
        )

    # Extraction PDF
    if extension == ".pdf":
        text = extract_pdf_text(path)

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
            "Aucun texte extrait après extraction classique et OCR. "
            "Le document est peut-être vide, illisible ou dans une "
            "langue non prise en charge."
        )

    return text
