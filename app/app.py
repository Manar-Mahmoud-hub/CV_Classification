import math
import sys
import time
from pathlib import Path

import streamlit as st

# ==================================================
# FONCTION SOFTMAX
# ==================================================

def softmax(scores):
    scores = [float(score) for score in scores]

    if not scores:
        return []

    max_score = max(scores)

    exp_scores = [
        math.exp(score - max_score)
        for score in scores
    ]

    total = sum(exp_scores)

    return [
        score / total
        for score in exp_scores
    ]

# Ajouter le dossier de l'application au chemin Python
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
sys.path.insert(0, str(APP_DIR))

from file_extractor import extract_text
from predictor import predict_resume


# ==================================================
# CONFIGURATION DE LA PAGE
# ==================================================

st.set_page_config(
    page_title="AI Resume Classifier",
    page_icon="📄",
    layout="wide",
)


# ==================================================
# STYLE CSS (couleurs + animations)
# ==================================================

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }

/* Fond animé en dégradé */
.stApp {
    background: linear-gradient(-45deg, #eef2ff, #f5f3ff, #ecfeff, #fdf2f8);
    background-size: 400% 400%;
    animation: bgShift 18s ease infinite;
}
@keyframes bgShift {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

/* Bannière principale */
.hero {
    background: linear-gradient(120deg, #4f46e5, #7c3aed, #ec4899);
    background-size: 200% 200%;
    animation: heroShift 8s ease infinite, fadeDown 0.9s ease-out;
    padding: 2.4rem 2rem;
    border-radius: 22px;
    color: white;
    box-shadow: 0 18px 40px rgba(79, 70, 229, 0.30);
    text-align: center;
    margin-bottom: 1.5rem;
}
.hero h1 { font-size: 2.6rem; font-weight: 700; margin: 0 0 .4rem 0; color: white; }
.hero p  { font-size: 1.05rem; opacity: .95; margin: 0; }
.hero .icon { display: inline-block; animation: float 3s ease-in-out infinite; }

@keyframes heroShift {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
@keyframes float {
    0%, 100% { transform: translateY(0); }
    50%      { transform: translateY(-8px); }
}
@keyframes fadeDown {
    from { opacity: 0; transform: translateY(-25px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(25px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes pop {
    0%   { opacity: 0; transform: scale(.7); }
    70%  { transform: scale(1.06); }
    100% { opacity: 1; transform: scale(1); }
}
@keyframes pulse {
    0%   { box-shadow: 0 0 0 0 rgba(124, 58, 237, .45); }
    70%  { box-shadow: 0 0 0 22px rgba(124, 58, 237, 0); }
    100% { box-shadow: 0 0 0 0 rgba(124, 58, 237, 0); }
}

/* Titres de section */
.step {
    display: flex; align-items: center; gap: .7rem;
    margin: 1.8rem 0 .8rem 0;
    animation: fadeUp .7s ease-out;
}
.step .num {
    width: 38px; height: 38px; border-radius: 50%;
    background: linear-gradient(135deg, #4f46e5, #ec4899);
    color: white; font-weight: 700;
    display: flex; align-items: center; justify-content: center;
    box-shadow: 0 6px 14px rgba(79, 70, 229, .35);
}
.step .label { font-size: 1.35rem; font-weight: 600; color: #312e81; }

/* Zone d'upload */
[data-testid="stFileUploader"] section {
    background: rgba(255, 255, 255, .75);
    border: 2px dashed #7c3aed;
    border-radius: 18px;
    transition: all .3s ease;
}
[data-testid="stFileUploader"] section:hover {
    background: #f5f3ff;
    transform: translateY(-3px);
    box-shadow: 0 10px 25px rgba(124, 58, 237, .20);
}

/* Bouton principal */
.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #4f46e5, #7c3aed, #ec4899);
    background-size: 200% auto;
    color: white; border: none;
    padding: .75rem 2rem; border-radius: 14px;
    font-weight: 600; font-size: 1.05rem;
    transition: all .35s ease;
    animation: pulse 2.2s infinite;
}
.stButton > button[kind="primary"]:hover {
    background-position: right center;
    transform: translateY(-3px) scale(1.03);
    box-shadow: 0 12px 28px rgba(124, 58, 237, .40);
}

/* Carte du résultat principal */
.result-card {
    background: linear-gradient(135deg, #ffffff, #f5f3ff);
    border-left: 8px solid #7c3aed;
    border-radius: 20px;
    padding: 1.8rem 2rem;
    box-shadow: 0 14px 34px rgba(79, 70, 229, .18);
    animation: pop .7s ease-out;
}
.result-card .tag {
    font-size: .85rem; letter-spacing: .12em; text-transform: uppercase;
    color: #7c3aed; font-weight: 600;
}
.result-card .value {
    font-size: 2.3rem; font-weight: 700; margin-top: .3rem;
    background: linear-gradient(90deg, #4f46e5, #ec4899);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}

/* Cartes Top 3 */
.cat-card {
    background: white; border-radius: 16px;
    padding: 1rem 1.3rem; margin-bottom: .9rem;
    box-shadow: 0 6px 18px rgba(0, 0, 0, .07);
    opacity: 0;
    animation: fadeUp .7s ease-out forwards;
    transition: transform .25s ease, box-shadow .25s ease;
}
.cat-card:hover { transform: translateX(8px); box-shadow: 0 10px 26px rgba(79, 70, 229, .20); }
.cat-head { display: flex; justify-content: space-between; align-items: center; font-weight: 600; color: #1e1b4b; }
.cat-head .medal { font-size: 1.4rem; margin-right: .5rem; }
.cat-head .pct { color: #7c3aed; }
.bar-bg { background: #ede9fe; border-radius: 999px; height: 12px; margin-top: .6rem; overflow: hidden; }
.bar-fill {
    height: 100%; border-radius: 999px; width: 0;
    animation: grow 1.4s cubic-bezier(.22, 1, .36, 1) forwards;
}
@keyframes grow { to { width: var(--w); } }
.score { font-size: .78rem; color: #6b7280; margin-top: .4rem; }

/* Pied de page */
.footer { text-align: center; color: #6b7280; font-size: .9rem; padding: 1rem 0 .5rem 0; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ==================================================
# FONCTIONS UTILITAIRES
# ==================================================

def step_title(number: int, label: str) -> None:
    st.markdown(
        f"""
        <div class="step">
            <div class="num">{number}</div>
            <div class="label">{label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )




MEDALS = ["🥇", "🥈", "🥉"]
GRADIENTS = [
    "linear-gradient(90deg, #4f46e5, #7c3aed)",
    "linear-gradient(90deg, #0ea5e9, #6366f1)",
    "linear-gradient(90deg, #14b8a6, #0ea5e9)",
]


# ==================================================
# EN-TÊTE
# ==================================================

st.markdown(
    """
    <div class="hero">
        <h1><span class="icon">📄</span> AI Resume Classifier</h1>
        <p>Classification automatique des CV avec Machine Learning et NLP<br>
        Modèle hybride <b>TF-IDF + Sentence-BERT</b></p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==================================================
# IMPORT DU CV
# ==================================================

step_title(1, "Importer un CV")

uploaded_file = st.file_uploader(
    "Sélectionnez un fichier PDF, DOCX ou TXT",
    type=["pdf", "docx", "txt"],
)

if uploaded_file is not None:

    # Sauvegarde temporaire du fichier
    temp_dir = PROJECT_ROOT / "app" / "temp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_path = temp_dir / uploaded_file.name

    try:
        temp_path.write_bytes(uploaded_file.getvalue())

        # Extraction du texte
        with st.spinner("📥 Extraction du texte en cours..."):
            extracted_text = extract_text(temp_path)

        st.toast("CV importé avec succès !", icon="✅")
        st.success("CV importé et texte extrait avec succès.")

        # Statistiques rapides
        n_words = len(extracted_text.split())
        c1, c2, c3 = st.columns(3)
        c1.metric("📁 Fichier", uploaded_file.name[:22])
        c2.metric("🔤 Caractères", f"{len(extracted_text):,}")
        c3.metric("📝 Mots", f"{n_words:,}")

        # Affichage du texte
        step_title(2, "Texte extrait")

        with st.expander("👁️ Afficher le contenu du CV"):
            st.text_area("Contenu extrait", extracted_text, height=250)

        # Classification
        step_title(3, "Classification automatique")

        if st.button("🚀 Analyser le CV", type="primary"):

            progress = st.progress(0, text="Initialisation du modèle...")
            steps = [
                "Nettoyage du texte...",
                "Calcul des vecteurs TF-IDF...",
                "Encodage Sentence-BERT...",
                "Prédiction de la catégorie...",
            ]
            for i, msg in enumerate(steps, start=1):
                progress.progress(int(i / (len(steps) + 1) * 100), text=msg)
                time.sleep(0.25)

            result = predict_resume(extracted_text)

            progress.progress(100, text="Terminé ✔")
            time.sleep(0.3)
            progress.empty()

            st.balloons()
            st.toast("Classification terminée !", icon="🎉")

            # Catégorie prédite
            st.markdown(
                f"""
                <div class="result-card">
                    <div class="tag">Catégorie prédite</div>
                    <div class="value">{result["prediction"]}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Top 3
            st.markdown("### 🏆 Top 3 des catégories")

            items = result["top_categories"][:3]
            percents = softmax([it["score"] for it in items])

            cards_html = ""
            for i, (item, pct) in enumerate(zip(items, percents)):
                cards_html += f"""
                <div class="cat-card" style="animation-delay: {i * 0.25}s">
                    <div class="cat-head">
                        <span><span class="medal">{MEDALS[i]}</span>{item["category"]}</span>
                        <span class="pct">{pct * 100:.1f} %</span>
                    </div>
                    <div class="bar-bg">
                        <div class="bar-fill"
                             style="--w: {pct * 100:.1f}%; background: {GRADIENTS[i]};
                                    animation-delay: {0.3 + i * 0.25}s"></div>
                    </div>
                    <div class="score">Score de décision : {item["score"]:.4f}</div>
                </div>
                """
            st.markdown(cards_html, unsafe_allow_html=True)
            st.caption(
                "Les pourcentages sont une confiance relative calculée "
                "à partir des scores de décision du Top 3."
            )

    except Exception as error:
        st.error(f"❌ Erreur lors du traitement du CV : {error}")

    finally:
        if temp_path.exists():
            temp_path.unlink()


# ==================================================
# PIED DE PAGE
# ==================================================

st.divider()

st.markdown(
    '<div class="footer">🎓 Master Data Science | '
    "Projet de classification automatique des CV</div>",
    unsafe_allow_html=True,
)