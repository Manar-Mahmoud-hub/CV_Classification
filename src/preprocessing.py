
from pathlib import Path
import html
import re
import pandas as pd

# Chemins du projet
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR / "data" / "raw" / "resume_dataset" / "Resume.csv"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_PATH = OUTPUT_DIR / "resumes_clean.csv"


def clean_text(text):
    """Nettoyer le texte d'un CV avant la vectorisation NLP."""

    if pd.isna(text):
        return ""

    # Décoder les entités HTML, par exemple &amp;
    text = html.unescape(str(text))

    # Supprimer les éventuelles balises HTML
    text = re.sub(r"<[^>]+>", " ", text)

    # Uniformiser la casse
    text = text.lower()

    # Remplacer les URL et les adresses e-mail
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b", " ", text)

    # Normaliser les espaces et les retours à la ligne
    text = re.sub(r"\s+", " ", text).strip()

    return text


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {INPUT_PATH}"
        )

    # Charger les données originales
    df = pd.read_csv(INPUT_PATH, dtype={"ID": "string"})

    # Vérifier les colonnes nécessaires
    required_columns = {"ID", "Resume_str", "Category"}
    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"Colonnes requises absentes : {required_columns}"
        )

    # Conserver uniquement les informations utiles
    data = df[["ID", "Resume_str", "Category"]].copy()

    # Nettoyer les textes et les catégories
    data["Resume_clean"] = data["Resume_str"].apply(clean_text)
    data["Category"] = data["Category"].str.strip()

    # Retirer les textes vides
    data = data[
        data["Resume_clean"].str.len() > 0
    ].copy()

    # Retirer les lignes sans catégorie
    data = data.dropna(subset=["Category"])

    # Garder les colonnes utiles au modèle
    data = data[["ID", "Resume_clean", "Category"]]

    # Créer le dossier de sortie s'il n'existe pas
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Enregistrer les données préparées
    data.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    print("===== PRÉTRAITEMENT TERMINÉ =====")
    print(f"Nombre de CV conservés : {len(data)}")
    print(f"Nombre de catégories : {data['Category'].nunique()}")
    print(f"Textes vides : {(data['Resume_clean'] == '').sum()}")
    print(f"Fichier généré : {OUTPUT_PATH}")

    print("\n===== EXEMPLE DE TEXTE NETTOYÉ =====")
    print(data["Resume_clean"].iloc[0][:1000])

    print("\n===== RÉPARTITION DES CATÉGORIES =====")
    print(data["Category"].value_counts())


if __name__ == "__main__":
    main()
