import os
import joblib
import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)


# ─────────────────────────────────────────
# CHEMINS
# ─────────────────────────────────────────

DATA_PATH  = "data/train.xlsx"
MODEL_PATH = "data/resume_model.joblib"


# ─────────────────────────────────────────
# CONSTRUCTION DU DATASET TEXTE
# ─────────────────────────────────────────

def build_text_features(df):
    """
    Combine les colonnes textuelles et numériques en une
    représentation textuelle pour TF-IDF.
    """
    texts = []

    for _, row in df.iterrows():

        parts = []

        # Spécialisation et désignation
        if pd.notna(row.get("Specialization")):
            parts.append(str(row["Specialization"]))

        if pd.notna(row.get("Designation")):
            parts.append(str(row["Designation"]))

        if pd.notna(row.get("Degree")):
            parts.append(str(row["Degree"]))

        # Scores techniques — répétés pour pondérer leur importance
        tech_cols = [
            "ComputerProgramming",
            "ComputerScience",
            "ElectronicsAndSemicon",
            "English",
            "Logical",
            "Quant",
            "Domain",
        ]

        for col in tech_cols:
            val = row.get(col, 0)
            if pd.notna(val) and val > 0:
                repeat = max(1, int(val * 5))
                parts.extend([col.lower()] * repeat)

        texts.append(" ".join(parts))

    return texts


# ─────────────────────────────────────────
# ENTRAÎNEMENT
# ─────────────────────────────────────────

def train_model():
    """Entraîne le modèle et le sauvegarde avec joblib."""

    print("Chargement des données...")
    df = pd.read_excel(DATA_PATH)

    # Label : 1 si salaire >= médiane, 0 sinon
    median_salary = df["Salary"].median()
    df["label"] = (df["Salary"] >= median_salary).astype(int)

    print(f"Médiane salaire : {median_salary:,.0f}")
    print(f"Distribution labels : {df['label'].value_counts().to_dict()}")

    # Construction des features texte
    texts  = build_text_features(df)
    labels = df["label"].tolist()

    n_total = len(texts)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    # Pipeline TF-IDF + Régression Logistique
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=5000,
            sublinear_tf=True
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ))
    ])

    print("Entraînement du modèle...")
    pipeline.fit(X_train, y_train)

    # ── Évaluation ──
    y_pred      = pipeline.predict(X_test)
    y_proba     = pipeline.predict_proba(X_test)[:, 1]

    acc         = round(accuracy_score(y_test, y_pred) * 100, 2)
    f1          = round(f1_score(y_test, y_pred) * 100, 2)
    precision   = round(precision_score(y_test, y_pred) * 100, 2)
    recall      = round(recall_score(y_test, y_pred) * 100, 2)
    roc_auc     = round(roc_auc_score(y_test, y_proba) * 100, 2)
    cm          = confusion_matrix(y_test, y_pred).tolist()
    fpr, tpr, _ = roc_curve(y_test, y_proba)

    print("\nRapport de classification :")
    print(classification_report(y_test, y_pred, target_names=["Faible", "Fort"]))

    # ── Métriques à sauvegarder avec le modèle ──
    metrics = {
        "accuracy"  : acc,
        "f1"        : f1,
        "precision" : precision,
        "recall"    : recall,
        "roc_auc"   : roc_auc,
        "confusion_matrix": cm,
        "roc_curve" : {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
        },
        "n_train"   : len(X_train),
        "n_test"    : len(X_test),
        "n_total"   : n_total,
    }

    # Sauvegarde modèle + métriques dans le même fichier
    joblib.dump({"model": pipeline, "metrics": metrics}, MODEL_PATH)
    print(f"Modèle + métriques sauvegardés → {MODEL_PATH}")

    return pipeline, metrics


# ─────────────────────────────────────────
# CHARGEMENT (avec cache)
# ─────────────────────────────────────────

def load_model():
    """
    Charge le modèle depuis le disque s'il existe,
    sinon l'entraîne et le sauvegarde.
    Retourne (pipeline, metrics).
    """
    if os.path.exists(MODEL_PATH):
        data = joblib.load(MODEL_PATH)
        # Compatibilité : anciens fichiers sauvegardés sans métriques
        if isinstance(data, dict) and "model" in data:
            return data["model"], data.get("metrics", {})
        else:
            # Ancien format — pipeline seul, sans métriques
            return data, {}
    else:
        return train_model()


# Chargement unique au démarrage du module
_model, _metrics = load_model()


# ─────────────────────────────────────────
# PRÉDICTION
# ─────────────────────────────────────────

def predict_resume(text):
    """
    Prédit si un CV est 'fort' (1) ou 'faible' (0).
    Retourne (prediction, confidence%).
    """
    prediction = _model.predict([text])[0]
    proba      = _model.predict_proba([text])[0]
    confidence = round(max(proba) * 100, 1)
    return prediction, confidence


# ─────────────────────────────────────────
# MÉTRIQUES DU MODÈLE
# ─────────────────────────────────────────

def get_model_metrics():
    """
    Retourne le dictionnaire de métriques du modèle.
    Clés : accuracy, f1, precision, recall, roc_auc,
           confusion_matrix, roc_curve, n_train, n_test, n_total.
    """
    return _metrics
