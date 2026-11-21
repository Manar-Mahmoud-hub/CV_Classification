
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

# ==================================================
# 1. CHEMINS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

ORIGINAL_PATH = (
    BASE_DIR / "data" / "processed" / "resumes_clean.csv"
)

CORRECTED_PATH = (
    BASE_DIR / "data" / "processed" / "resumes_corrected.csv"
)

AUDIT_PATH = (
    BASE_DIR / "reports" / "audit" / "arts_corrections_validated.csv"
)


# ==================================================
# 2. CHARGEMENT DES DATASETS
# ==================================================

original = pd.read_csv(
    ORIGINAL_PATH,
    dtype={"ID": "string"}
)

corrected = pd.read_csv(
    CORRECTED_PATH,
    dtype={"ID": "string"}
)

audit = pd.read_csv(
    AUDIT_PATH,
    dtype={"ID": "string"}
)

required = {"ID", "Resume_clean", "Category"}

for name, df in [
    ("Original", original),
    ("Corrected", corrected)
]:
    if not required.issubset(df.columns):
        raise ValueError(
            f"Colonnes manquantes dans {name} : "
            f"{required - set(df.columns)}"
        )

print("Dataset original :", len(original))
print("Dataset corrigé :", len(corrected))
print("Corrections validées :", len(audit))


# ==================================================
# 3. VERIFIER L'INTEGRITE DES DATASETS
# ==================================================

if len(original) != len(corrected):
    raise ValueError("Le nombre de CV est différent.")

if not original["ID"].equals(corrected["ID"]):
    raise ValueError("Les IDs ou leur ordre diffèrent.")

if not original["Resume_clean"].equals(
    corrected["Resume_clean"]
):
    raise ValueError("Les textes nettoyés ont été modifiés.")

print("\nTextes et identifiants identiques : OUI")


# ==================================================
# 4. IDENTIFIER LES CATEGORIES MODIFIEES
# ==================================================

comparison = original[
    ["ID", "Category"]
].merge(
    corrected[["ID", "Category"]],
    on="ID",
    suffixes=("_original", "_corrected"),
    validate="one_to_one"
)

changed = comparison[
    comparison["Category_original"]
    != comparison["Category_corrected"]
].copy()

print("\nNombre de catégories modifiées :", len(changed))

if len(changed) != len(audit):
    raise ValueError(
        "Le nombre de catégories modifiées ne correspond "
        "pas au nombre de corrections validées."
    )

# Vérifier que les IDs corrigés correspondent à l'audit
if set(changed["ID"]) != set(audit["ID"]):
    raise ValueError(
        "Les IDs corrigés ne correspondent pas au fichier d'audit."
    )

print("\nCorrections détectées :")
print(changed.to_string(index=False))


# ==================================================
# 5. REPRODUIRE LE SPLIT ORIGINAL
# ==================================================

indices = np.arange(len(original))

train_indices, test_indices = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=original["Category"]
)

train_ids = set(original.iloc[train_indices]["ID"])
test_ids = set(original.iloc[test_indices]["ID"])


# ==================================================
# 6. LOCALISER LES CORRECTIONS
# ==================================================

changed["Split"] = changed["ID"].apply(
    lambda x: "TRAIN" if x in train_ids else "TEST"
)

print("\n========== POSITION DES CORRECTIONS ==========")

print(
    changed[
        [
            "ID",
            "Category_original",
            "Category_corrected",
            "Split"
        ]
    ].to_string(index=False)
)

train_count = (changed["Split"] == "TRAIN").sum()
test_count = (changed["Split"] == "TEST").sum()

print("\nCorrections dans TRAIN :", train_count)
print("Corrections dans TEST :", test_count)


# ==================================================
# 7. VERIFICATION FINALE
# ==================================================

if train_count != 0:
    print("\nATTENTION : certaines corrections sont dans TRAIN.")
else:
    print("\nAucune correction dans TRAIN : OK")

if test_count == len(audit):
    print("Toutes les corrections sont dans TEST : OK")
else:
    print("ATTENTION : toutes les corrections ne sont pas dans TEST.")


# ==================================================
# 8. SAUVEGARDE DU RAPPORT
# ==================================================

output_dir = BASE_DIR / "reports" / "audit"
output_dir.mkdir(parents=True, exist_ok=True)

changed.to_csv(
    output_dir / "corrections_split_analysis.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nRapport sauvegardé dans :")
print(output_dir / "corrections_split_analysis.csv")

print("\nVERIFICATION TERMINEE")
