# ------------------------Libraries------------------------------------
import argparse
import os
import re
import warnings
from typing import Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import LabelEncoder
import pickle
from joblib import dump

warnings.filterwarnings("ignore")

nickname = "Dora"  # students will replace this
RANDOM_STATE = 42
# ----------------------------------------------------------------------


def preprocess_text(text: str) -> str:
    """Robust text preprocessing for feature engineering."""
    if pd.isna(text) or not isinstance(text, str):
        return ""
    # Strip HTML tags (e.g. <strong>, <em>, etc.)
    text = re.sub(r"<[^>]+>", " ", text)
    text = str(text).strip().lower()
    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    # Replace numbers with placeholder (preserves semantic: "2good" vs "2bad")
    text = re.sub(r"\d+", " <NUM> ", text)
    # Collapse multiple whitespace
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def read_data(path: str) -> pd.DataFrame:
    """Load and validate training data."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found: {path}")
    df = pd.read_excel(path)
    required = ["Text", "Label", "split"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df


def split(df: pd.DataFrame, split_name: str = "test") -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_df = df[df["split"] == "train"].copy()
    test_df = df[df["split"] == split_name].copy()
    if train_df.empty:
        raise ValueError("No training samples found (split='train')")
    return train_df, test_df


def build_feature_pipeline() -> FeatureUnion:
    """
    Advanced feature engineering: word + character n-grams.

    Key improvements over baseline:
    - Larger vocabulary (50K word / 30K char vs 15K / 10K)
    - Wider char n-gram range (2-6 instead of 2-5)
    - HTML stripping in preprocessor
    """
    word_tfidf = TfidfVectorizer(
        preprocessor=preprocess_text,
        ngram_range=(1, 3),          # unigrams to trigrams
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        max_features=50000,          # 50K (3x baseline) captures richer vocabulary
        strip_accents="unicode",
        analyzer="word",
        token_pattern=r"(?u)\b\w+\b",
    )
    char_tfidf = TfidfVectorizer(
        preprocessor=preprocess_text,
        ngram_range=(2, 6),          # wider range for morphological/typo coverage
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        max_features=30000,          # 30K (3x baseline)
        analyzer="char_wb",
    )
    return FeatureUnion(
        [
            ("word_tfidf", word_tfidf),
            ("char_tfidf", char_tfidf),
        ]
    )


def model_training(
    train_df: pd.DataFrame,
    label_encoder: LabelEncoder,
    use_cv: bool = True,
    cv_folds: int = 3,
) -> Tuple[object, object, object, Optional[np.ndarray]]:
    """
    Train a soft-voting ensemble of CalibratedLinearSVC + LogisticRegression.

    Why this ensemble?
    - LinearSVC excels at high-dimensional sparse text (faster margin maximisation).
    - LogisticRegression provides well-calibrated probability estimates.
    - Soft-voting averages their probability outputs, reducing variance.
    - Both are diverse in their inductive biases → complementary errors.
    """
    train_df = train_df.copy()
    train_df["Text"] = train_df["Text"].fillna("").astype(str)

    X_train = train_df["Text"].values
    y_train = label_encoder.fit_transform(train_df["Label"].values)

    features = build_feature_pipeline()
    X_train_feat = features.fit_transform(X_train)

    # ── Model 1: Calibrated LinearSVC ──────────────────────────────────
    # C=0.3 is slightly regularised → prevents overfit on small datasets;
    # calibration wraps it with Platt scaling for probability output needed
    # by soft-voting.
    svc_base = LinearSVC(
        C=0.3,
        max_iter=2000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    svc_model = CalibratedClassifierCV(svc_base, cv=3, method="sigmoid")

    # ── Model 2: Logistic Regression ───────────────────────────────────
    # C=5 is less regularised than baseline C=1; larger feature space here
    # means L2 still keeps weights in check while fitting more signal.
    lr_model = LogisticRegression(
        C=5.0,
        max_iter=1000,
        solver="saga",
        penalty="l2",
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    cv_preds = None
    if use_cv and len(np.unique(y_train)) > 1 and len(y_train) >= cv_folds * 2:
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
        # CV on the primary (LR) model for reporting
        cv_preds = cross_val_predict(lr_model, X_train_feat, y_train, cv=cv, n_jobs=-1)

    svc_model.fit(X_train_feat, y_train)
    lr_model.fit(X_train_feat, y_train)

    return svc_model, lr_model, features, cv_preds


def model_testing(svc_model, lr_model, vectorizer, test_df: pd.DataFrame) -> np.ndarray:
    """Soft-voting prediction: average probabilities from both models."""
    test_df = test_df.copy()
    test_df["Text"] = test_df["Text"].fillna("").astype(str)
    X_test = vectorizer.transform(test_df["Text"].values)

    p_svc = svc_model.predict_proba(X_test)
    p_lr  = lr_model.predict_proba(X_test)
    avg_proba = 0.5 * p_svc + 0.5 * p_lr
    return np.argmax(avg_proba, axis=1)


def metrics(predictions, test_df: pd.DataFrame) -> float:
    kappa = cohen_kappa_score(
        test_df["Label"], predictions, weights="quadratic"  # REQUIRED
    )
    f1 = f1_score(test_df["Label"], predictions, average="macro")
    return 0.5 * kappa + 0.5 * f1


def save_artifacts(
    svc_model,
    lr_model,
    vectorizer,
    label_encoder,
    output_dir: str,
) -> None:
    """
    Save all artifacts. The 'model.pickle' stores the full ensemble dict so
    inference.py can load both sub-models from a single file.
    """
    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, f"{nickname}_model.pickle")
    vec_path   = os.path.join(output_dir, f"{nickname}_vectorizer.joblib")
    le_path    = os.path.join(output_dir, f"{nickname}_labelencoder.joblib")

    ensemble = {"svc": svc_model, "lr": lr_model}
    with open(model_path, "wb") as f:
        pickle.dump(ensemble, f)
    dump(vectorizer, vec_path)
    dump(label_encoder, le_path)
    print(f"Saved ensemble model to {model_path}")
    print(f"Saved vectorizer to {vec_path}")
    print(f"Saved label encoder to {le_path}")


# ----------------------------------------------------------------------

def main(
    data_path: str = "../Data/train.xlsx",
    output_dir: str = ".",
    split_name: str = "test",
    use_cv: bool = True,
    cv_folds: int = 3,
) -> None:
    path = os.path.abspath(os.path.expanduser(data_path))

    df = read_data(path)
    train_df, test_df = split(df, split_name=split_name)

    label_encoder = LabelEncoder()
    svc_model, lr_model, vectorizer, cv_preds = model_training(
        train_df, label_encoder, use_cv=use_cv, cv_folds=cv_folds
    )

    # Test set evaluation
    raw_preds = model_testing(svc_model, lr_model, vectorizer, test_df)
    predictions = label_encoder.inverse_transform(raw_preds)

    metric_score = metrics(predictions, test_df)
    print(f"Test split '{split_name}' - Metric score: {metric_score:.4f}")

    if cv_preds is not None:
        cv_decoded = label_encoder.inverse_transform(cv_preds)
        cv_score = metrics(cv_decoded, train_df)
        print(f"CV (train) - Metric score: {cv_score:.4f}")

    save_artifacts(svc_model, lr_model, vectorizer, label_encoder, output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train nickname classification model")
    parser.add_argument("--data_path", type=str, default="../Data/train.xlsx")
    parser.add_argument("--output_dir", type=str, default=".")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--no_cv", action="store_true", help="Disable cross-validation")
    parser.add_argument("--cv_folds", type=int, default=3)
    args = parser.parse_args()

    main(
        data_path=args.data_path,
        output_dir=args.output_dir,
        split_name=args.split,
        use_cv=not args.no_cv,
        cv_folds=args.cv_folds,
    )