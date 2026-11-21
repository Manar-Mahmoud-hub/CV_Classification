
import pandas as pd
from pathlib import Path

# ==========================================
# 1. CHEMINS DES FICHIERS
# ==========================================

raw_path = Path("data/raw/resume_dataset/Resume.csv")
clean_path = Path("data/processed/resumes_clean.csv")
corrections_path = Path("reports/audit/arts_corrections_validated.csv")
output_path = Path("data/processed/resumes_corrected.csv")

# ==========================================
# 2. VERIFIER LES FICHIERS
# ==========================================

for path in [raw_path, clean_path, corrections_path]:
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")

# ==========================================
# 3. CHARGER LES DONNEES
# ==========================================

raw = pd.read_csv(raw_path, dtype={"ID": "string"})
clean = pd.read_csv(clean_path, dtype={"ID": "string"})
corrections = pd.read_csv(corrections_path, dtype={"ID": "string"})

print("Dataset brut :", len(raw))
print("Dataset nettoyé :", len(clean))
print("Corrections trouvées :", len(corrections))

# ==========================================
# 4. VERIFIER LES COLONNES
# ==========================================

required_columns = [
    "ID",
    "Original_Category",
    "Corrected_Category",
    "Validation_Status",
    "Justification"
]

for col in required_columns:
    if col not in corrections.columns:
        raise ValueError(f"Colonne manquante : {col}")

for col in ["ID", "Category"]:
    if col not in raw.columns or col not in clean.columns:
        raise ValueError(f"Colonne manquante : {col}")

# ==========================================
# 5. VERIFIER LES CORRECTIONS
# ==========================================

if corrections["ID"].duplicated().any():
    raise ValueError("Des IDs sont dupliqués dans les corrections.")

if not corrections["Validation_Status"].eq("VALIDATED").all():
    raise ValueError("Certaines corrections ne sont pas validées.")

verified = corrections.merge(
    raw[["ID", "Category"]],
    on="ID",
    how="left",
    validate="one_to_one",
    indicator=True
)

if (verified["_merge"] != "both").any():
    raise ValueError("Certains IDs sont absents du dataset brut.")

wrong_labels = verified[
    verified["Category"] != verified["Original_Category"]
]

if not wrong_labels.empty:
    raise ValueError(
        "Les catégories originales ne correspondent pas :\n"
        + wrong_labels[
            ["ID", "Original_Category", "Category"]
        ].to_string(index=False)
    )

# ==========================================
# 6. VERIFIER LE DATASET NETTOYE
# ==========================================

clean_check = corrections.merge(
    clean[["ID", "Category"]],
    on="ID",
    how="left",
    validate="one_to_one"
)

wrong_clean_labels = clean_check[
    clean_check["Category"] != clean_check["Original_Category"]
]

if not wrong_clean_labels.empty:
    raise ValueError(
        "Les catégories du dataset nettoyé ne correspondent pas :\n"
        + wrong_clean_labels[
            ["ID", "Original_Category", "Category"]
        ].to_string(index=False)
    )

if clean_check["ID"].isna().any():
    raise ValueError("Certains IDs sont absents du dataset nettoyé.")

# ==========================================
# 7. APPLIQUER LES CORRECTIONS
# ==========================================

corrected = clean.copy()

correction_mapping = dict(
    zip(
        corrections["ID"],
        corrections["Corrected_Category"]
    )
)

corrected["Category"] = (
    corrected["ID"]
    .map(correction_mapping)
    .fillna(corrected["Category"])
)

# ==========================================
# 8. CONTROLES FINAUX
# ==========================================

if len(corrected) != len(clean):
    raise ValueError("Le nombre de CV a changé.")

if corrected["ID"].duplicated().any():
    raise ValueError("Des IDs dupliqués ont été détectés.")

if not clean["ID"].equals(corrected["ID"]):
    raise ValueError("Les IDs ont été modifiés ou réordonnés.")

text_columns = [
    col for col in clean.columns
    if col != "Category"
]

if not clean[text_columns].equals(corrected[text_columns]):
    raise ValueError("Des données autres que les catégories ont changé.")

changed = clean["Category"].ne(corrected["Category"])

if changed.sum() != len(corrections):
    raise ValueError(
        f"Nombre de catégories modifiées inattendu : {changed.sum()}"
    )

# ==========================================
# 9. SAUVEGARDER LE DATASET
# ==========================================

output_path.parent.mkdir(parents=True, exist_ok=True)

corrected.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)

print("\n========== RESULTAT FINAL ==========")
print("CV nettoyés :", len(clean))
print("CV corrigés :", len(corrected))
print("Corrections appliquées :", changed.sum())

print("\nDétail des corrections :")
print(
    corrections[
        ["ID", "Original_Category", "Corrected_Category"]
    ].to_string(index=False)
)

print("\nRépartition des corrections :")
print(corrections["Corrected_Category"].value_counts())

print("\nDataset sauvegardé :", output_path)
print("\nOPERATION TERMINEE AVEC SUCCES")
