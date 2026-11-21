
import pandas as pd
from pathlib import Path

# Chemins
CORRECTIONS_PATH = Path("reports/audit/arts_corrections_validated.csv")
RAW_PATH = Path("data/raw/resume_dataset/Resume.csv")

# Nouvelles corrections validées
new_corrections = [
    {
        "ID": 19936735,
        "Original_Category": "CONSULTANT",
        "Corrected_Category": "DIGITAL-MEDIA",
        "Validation_Status": "VALIDATED",
        "Justification": (
            "Spécialiste de la radio, de la programmation, "
            "de la production et de la distribution de contenus médiatiques."
        )
    },
    {
        "ID": 24590489,
        "Original_Category": "PUBLIC-RELATIONS",
        "Corrected_Category": "ACCOUNTANT",
        "Validation_Status": "VALIDATED",
        "Justification": (
            "Professionnel de la facturation, des comptes clients, "
            "des paiements et des opérations comptables."
        )
    },
    {
        "ID": 85421438,
        "Original_Category": "HEALTHCARE",
        "Corrected_Category": "DIGITAL-MEDIA",
        "Validation_Status": "VALIDATED",
        "Justification": (
            "Spécialiste du marketing digital, SEO/SEM, Google Analytics "
            "et de la gestion de campagnes publicitaires."
        )
    }
]

# Vérifier les fichiers
if not CORRECTIONS_PATH.exists():
    raise FileNotFoundError(CORRECTIONS_PATH)

if not RAW_PATH.exists():
    raise FileNotFoundError(RAW_PATH)

# Charger les données
corrections = pd.read_csv(CORRECTIONS_PATH)
raw = pd.read_csv(RAW_PATH)

corrections["ID"] = corrections["ID"].astype(int)
raw["ID"] = raw["ID"].astype(int)

new_df = pd.DataFrame(new_corrections)

# Vérifier les catégories originales dans le dataset brut
for _, row in new_df.iterrows():
    source = raw.loc[raw["ID"] == row["ID"]]

    if len(source) != 1:
        raise ValueError(
            f"ID {row['ID']} : enregistrement absent ou dupliqué."
        )

    actual_category = source.iloc[0]["Category"]

    if actual_category != row["Original_Category"]:
        raise ValueError(
            f"Catégorie originale incorrecte pour {row['ID']} : "
            f"{actual_category}"
        )

# Vérifier les doublons
existing_ids = set(corrections["ID"])

duplicates = new_df[new_df["ID"].isin(existing_ids)]

if not duplicates.empty:
    raise ValueError(
        "Certaines corrections existent déjà : "
        f"{duplicates['ID'].tolist()}"
    )

# Ajouter les corrections
updated = pd.concat(
    [corrections, new_df],
    ignore_index=True
)

updated = updated.sort_values("ID")

# Vérification finale
if updated["ID"].duplicated().any():
    raise ValueError("Des identifiants sont dupliqués.")

# Sauvegarder
updated.to_csv(
    CORRECTIONS_PATH,
    index=False,
    encoding="utf-8-sig"
)

print("Corrections ajoutées avec succès.")
print("Anciennes corrections :", len(corrections))
print("Nouvelles corrections :", len(new_df))
print("Total des corrections :", len(updated))

print("\nRépartition des corrections :")
print(updated["Corrected_Category"].value_counts())

print("\nFichier mis à jour :", CORRECTIONS_PATH)
