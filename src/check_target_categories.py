
import pandas as pd
from pathlib import Path

raw_path = Path("data/raw/resume_dataset/Resume.csv")
output_dir = Path("reports/audit")

df = pd.read_csv(raw_path)

target_categories = [
    "TEACHER",
    "DIGITAL-MEDIA",
    "HEALTHCARE",
    "INFORMATION-TECHNOLOGY",
    "ENGINEERING"
]

# Vérifier les catégories disponibles
print("Nombre de CV par catégorie :")
print(
    df[df["Category"].isin(target_categories)]
    ["Category"]
    .value_counts()
)

# Extraire quelques CV représentatifs
samples = (
    df[df["Category"].isin(target_categories)]
    .groupby("Category", group_keys=False)
    .head(5)
    [["ID", "Category", "Resume_str"]]
)

output_path = output_dir / "target_categories_samples.csv"
samples.to_csv(output_path, index=False, encoding="utf-8-sig")

print("\nFichier créé :", output_path)
print("Nombre de CV extraits :", len(samples))
