
import pandas as pd
from pathlib import Path

# Chemins
DATA_PATH = Path("data/raw/resume_dataset/Resume.csv")
OUTPUT_DIR = Path("reports/audit")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Charger le dataset original
df = pd.read_csv(DATA_PATH)

# Identifiants des cinq faux positifs
false_positive_ids = [
    85421438,
    13727873,
    14937492,
    24590489,
    19936735
]

# Vérifier les identifiants
df["ID"] = df["ID"].astype(str)

results = df[df["ID"].isin(
    [str(x) for x in false_positive_ids]
)].copy()

# Vérifier que les cinq CV sont présents
print("Nombre de CV retrouvés :", len(results))

# Conserver uniquement les informations utiles
results = results[
    ["ID", "Category", "Resume_str"]
].copy()

results.rename(columns={
    "Category": "Original_Category",
    "Resume_str": "Resume"
}, inplace=True)

# Trier selon les identifiants demandés
results["ID"] = results["ID"].astype(int)
results = results.sort_values("ID")

# Exporter
output_path = OUTPUT_DIR / "digital_media_false_positives_review.csv"

results.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)

print("\n========== CV À VÉRIFIER ==========")

for _, row in results.iterrows():
    print("\n" + "=" * 70)
    print("ID :", row["ID"])
    print("Catégorie originale :", row["Original_Category"])
    print("\nCV :\n")
    print(str(row["Resume"])[:5000])

print("\nFichier créé :", output_path)
