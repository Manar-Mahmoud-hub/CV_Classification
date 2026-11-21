
from pathlib import Path
import sys
import joblib
import numpy as np

from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer


# ==================================================
# CONFIGURATION DES CHEMINS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "hybrid_classifier.joblib"
ENCODER_PATH = PROJECT_ROOT / "models" / "sentence_bert_encoder"


# ==================================================
# CHARGEMENT DU MODELE
# ==================================================

_model = None
_encoder = None


def load_model():
    """
    Charge le modèle hybride et Sentence-BERT une seule fois.
    """

    global _model, _encoder

    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Modèle introuvable : {MODEL_PATH}"
            )

        _model = joblib.load(MODEL_PATH)

    if _encoder is None:
        if not ENCODER_PATH.exists():
            raise FileNotFoundError(
                f"Encodeur Sentence-BERT introuvable : {ENCODER_PATH}"
            )

        _encoder = SentenceTransformer(str(ENCODER_PATH))

    return _model, _encoder


# ==================================================
# PREDICTION
# ==================================================

def predict_resume(text):
    """
    Prédit la catégorie professionnelle d'un CV.

    Args:
        text: Texte prétraité du CV.

    Returns:
        Dictionnaire contenant la catégorie prédite,
        les trois meilleures catégories et leurs scores.
    """

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Le texte du CV est vide.")

    model, encoder = load_model()

    tfidf = model["tfidf"]
    classifier = model["classifier"]

    tfidf_weight = model["tfidf_weight"]
    sbert_weight = model["sbert_weight"]

    # 1. Représentation TF-IDF
    X_tfidf = tfidf.transform([text])

    from sklearn.preprocessing import normalize
    X_tfidf = normalize(X_tfidf, norm="l2")

    # 2. Représentation Sentence-BERT
    X_sbert = encoder.encode(
        [text],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    X_sbert = csr_matrix(X_sbert)

    # 3. Fusion des représentations
    X_hybrid = hstack(
        [
            X_tfidf * tfidf_weight,
            X_sbert * sbert_weight
        ],
        format="csr"
    )

    # 4. Prédiction
    prediction = classifier.predict(X_hybrid)[0]

    # 5. Scores de décision
    decision_scores = classifier.decision_function(X_hybrid)[0]

    top_indices = np.argsort(decision_scores)[::-1][:3]

    top_categories = [
        {
            "category": str(classifier.classes_[i]),
            "score": float(decision_scores[i])
        }
        for i in top_indices
    ]

    return {
        "prediction": str(prediction),
        "top_categories": top_categories
    }
