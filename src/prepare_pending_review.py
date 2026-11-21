
import pandas as pd
from pathlib import Path

# ==================================================
# 1. CONFIGURATION DES FICHIERS
# ==================================================

raw_path = Path("data/raw/resume_dataset/Resume.csv")
output_path = Path("reports/audit/pending_categories_review.csv")

# ==================================================
# 2. CHARGEMENT DU DATASET ORIGINAL
# ==================================================

if not raw_path.exists():
    raise FileNotFoundError(
        f"Dataset introuvable : {raw_path}"
    )

df = pd.read_csv(raw_path, dtype={"ID": "string"})

print("Dataset original chargé :", len(df), "CV")

# Vérifier les colonnes nécessaires
required_columns = ["ID", "Category", "Resume_str"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(
            f"Colonne manquante dans le dataset : {column}"
        )

# ==================================================
# 3. EXTRACTION DES DEUX CV EN ATTENTE
# ==================================================

pending_ids = ["28063132", "23617240"]

pending = df[df["ID"].isin(pending_ids)].copy()

# Vérifier que les deux CV existent
found_ids = set(pending["ID"].tolist())
missing_ids = set(pending_ids) - found_ids

if missing_ids:
    raise ValueError(
        f"CV introuvables dans Resume.csv : {missing_ids}"
    )

pending["Review_Type"] = "CV_TO_REVIEW"

print("\nCV en attente extraits :", len(pending))

# ==================================================
# 4. EXTRACTION DES EXEMPLES DE COMPARAISON
# ==================================================

categories = [
    "CONSULTANT",
    "DIGITAL-MEDIA",
    "ENGINEERING",
    "INFORMATION-TECHNOLOGY"
]

samples_list = []

for category in categories:

    group = df[df["Category"] == category].copy()

    if group.empty:
        print(f"Attention : aucun CV trouvé pour {category}")
        continue

    # Sélection de 10 CV aléatoires avec un résultat reproductible
    selected = group.sample(
        n=min(10, len(group)),
        random_state=42
    ).copy()

    selected["Review_Type"] = "CATEGORY_EXAMPLE"

    samples_list.append(selected)

    print(f"{category} : {len(selected)} exemples extraits")

# Combiner les exemples
if not samples_list:
    raise ValueError("Aucun exemple de comparaison n'a été extrait.")

samples = pd.concat(
    samples_list,
    ignore_index=True
)

# ==================================================
# 5. COMBINAISON DES CV
# ==================================================

result = pd.concat(
    [pending, samples],
    ignore_index=True
)

# Garder uniquement les colonnes utiles
result = result[
    ["ID", "Category", "Review_Type", "Resume_str"]
]

# ==================================================
# 6. VERIFICATIONS
# ==================================================

print("\n========== VERIFICATION ==========")

print("CV en attente :", len(pending))
print("Exemples de comparaison :", len(samples))
print("Total des CV extraits :", len(result))

print("\nRépartition des exemples :")

print(
    samples["Category"].value_counts()
)

# Vérifier l'absence de doublons d'identifiants
if result["ID"].duplicated().any():
    raise ValueError(
        "Des doublons d'identifiants ont été détectés."
    )

# ==================================================
# 7. EXPORTATION DU FICHIER
# ==================================================

output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

result.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)

print("\n==================================")
print("Fichier créé avec succès :", output_path)
print("Nombre total de CV :", len(result))
print("==================================")
