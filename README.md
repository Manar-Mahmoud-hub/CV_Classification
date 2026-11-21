# AI-Powered Resume Classification

An NLP and Machine Learning project that automatically classifies resumes into professional categories.

## Project Overview

This project aims to develop an intelligent system capable of extracting information from resumes and predicting their professional category.

Main features:
- Resume text extraction from PDF, DOCX and TXT files.
- Text preprocessing and exploratory data analysis.
- Comparison of Machine Learning and NLP models.
- Hybrid classification using TF-IDF and Sentence-BERT.
- Linear Support Vector Machine (LinearSVC).
- Interactive Streamlit application.

## Hybrid Model Architecture

The final model combines three representations:

- Word-level TF-IDF.
- Character-level TF-IDF.
- Sentence-BERT embeddings using all-MiniLM-L6-v2.

The combined feature representation contains 80,384 features:
- 80,000 TF-IDF features.
- 384 Sentence-BERT dimensions.

The final classifier is LinearSVC.

## Model Evaluation

Evaluation on a stratified test set of 497 resumes across 24 categories.

| Metric | Original Labels | Audited Labels |
|---|---:|---:|
| Accuracy | 79.28% | 81.69% |
| Macro F1-score | 75.66% | 77.86% |
| Weighted F1-score | 78.23% | 80.97% |

Note: Audited-label metrics were calculated using the same trained model and predictions, after manually reviewing 13 test labels. No model retraining was performed.

## Project Structure

- app/: Streamlit application and prediction modules.
- src/: preprocessing, training, evaluation and analysis scripts.
- data/: datasets (excluded from Git).
- models/: trained models (excluded from Git).
- reports/: evaluation reports (excluded from Git).

## Technologies

Python, NLP, Scikit-learn, Sentence-Transformers, TF-IDF, LinearSVC, Pandas, NumPy, SciPy, Streamlit, Matplotlib and Seaborn.

## Installation

1. Clone this repository.
2. Create a Python virtual environment.
3. Install dependencies using:

    pip install -r requirements.txt

## Run the Application

The trained model files must first be placed in the models/ directory.

Run:

    streamlit run app/app.py

The application supports PDF, DOCX and TXT resume uploads.

## Required Model Files

- models/hybrid_classifier.joblib
- models/sentence_bert_encoder/

The dataset and trained model files are not included in this repository.

## Future Improvements

- Improve classification on underrepresented categories.
- Add explainability for individual predictions.
- Enhance the Streamlit interface.
- Explore additional NLP architectures.

---

Master's in Data Science Project.
