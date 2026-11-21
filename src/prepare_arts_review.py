
import pandas as pd
from pathlib import Path

# Chemins des fichiers
audit_path = Path("reports/audit/suspected_label_errors.csv")
raw_path = Path("data/raw/resume_dataset/Resume.csv")

# Chargement des données
audit = pd.read_csv(audit_path)
raw = pd.read_csv(raw_path)

# Sélection des CV ARTS suspects
arts = audit[
    (audit["Original_Category"] == "ARTS") &
    (audit["Audit_Status"] == "SUSPECTED")
].copy()

# Récupération des CV originaux grâce à leur ID
review = arts.merge(
    raw[["ID", "Resume_str", "Category"]],
    on="ID",
    how="left",
    validate="one_to_one"
)

# Vérification des correspondances
if review["Resume_str"].isna().any():
    raise ValueError("Certains CV n'ont pas été retrouvés dans Resume.csv.")

if not (review["Original_Category"] == review["Category"]).all():
    raise ValueError("Une catégorie originale ne correspond pas au fichier source.")

# Export
output_path = Path("reports/audit/arts_to_review.csv")
review.to_csv(output_path, index=False, encoding="utf-8-sig")

print("CV ARTS suspects :", len(review))
print("Fichier créé :", output_path)
