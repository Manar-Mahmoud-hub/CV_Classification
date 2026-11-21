
from pathlib import Path
import pandas as pd

# Chemin du projet
BASE_DIR = Path(__file__).resolve().parent.parent

# Chemin du dataset Kaggle
DATA_PATH = BASE_DIR / "data" / "raw" / "resume_dataset" / "Resume.csv"

# Vérifier l'existence du fichier
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Fichier introuvable : {DATA_PATH}\n"
        "Vérifie le nom du fichier et son emplacement."
    )

# Charger le dataset
df = pd.read_csv(DATA_PATH)

# 1. Dimensions du dataset
print("\n===== DIMENSIONS DU DATASET =====")
print(f"Nombre de CV : {df.shape[0]}")
print(f"Nombre de colonnes : {df.shape[1]}")

# 2. Colonnes disponibles
print("\n===== COLONNES =====")
print(df.columns.tolist())

# 3. Premières lignes
print("\n===== APERÇU DES DONNÉES =====")
print(df.head())

# 4. Informations générales
print("\n===== INFORMATIONS =====")
df.info()

# 5. Valeurs manquantes
print("\n===== VALEURS MANQUANTES =====")
print(df.isnull().sum())

# 6. Nombre de CV par catégorie
print("\n===== NOMBRE DE CV PAR CATÉGORIE =====")
if "Category" in df.columns:
    print(df["Category"].value_counts())
else:
    print("La colonne 'Category' est absente.")

# 7. Doublons
print("\n===== DOUBLONS =====")
print(f"Nombre de lignes dupliquées : {df.duplicated().sum()}")
