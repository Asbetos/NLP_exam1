import argparse
import os
import re
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score
import pickle
from joblib import load
import numpy as np

nickname = 'Dora'

# -------------------------------------------------------------------------------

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


def read_data(path):
    df = pd.read_excel(path)
    return df


def split_data(df, split='test'):
    test_df = df[df['split'] == split].copy()
    return test_df


def load_model(path):
    with open(path, 'rb') as f:
        loaded = pickle.load(f)
    return loaded


def load_vectorizer(path):
    return load(path)


def load_labelencoder(path):
    return load(path)


def inference(test_df, vectorizer, label_encoder, model_path):
    test_df = test_df.copy()
    test_df['Text'] = test_df['Text'].astype(str)

    X_test = vectorizer.transform(test_df['Text'])

    model = load_model(model_path)

    # Support both ensemble dict {"svc": ..., "lr": ...} and plain model
    if isinstance(model, dict) and 'svc' in model and 'lr' in model:
        p_svc = model['svc'].predict_proba(X_test)
        p_lr  = model['lr'].predict_proba(X_test)
        avg_proba = 0.5 * p_svc + 0.5 * p_lr
        predictions_encoded = np.argmax(avg_proba, axis=1)
    else:
        predictions_encoded = model.predict(X_test)

    predictions = label_encoder.inverse_transform(predictions_encoded)
    return predictions


def metrics(predictions, test_df):
    kappa = cohen_kappa_score(
        test_df['Label'],
        predictions,
        weights='quadratic'   # REQUIRED
    )
    f1 = f1_score(
        test_df['Label'],
        predictions,
        average='macro'
    )
    return 0.5 * kappa + 0.5 * f1


def main(data_path, train_file, model_path, split):

    df = read_data(os.path.join(data_path, train_file))

    test_df = split_data(df, split)

    label_encoder = load_labelencoder(
        os.path.join(model_path, f'{nickname}_labelencoder.joblib')
    )

    vectorizer = load_vectorizer(
        os.path.join(model_path, f'{nickname}_vectorizer.joblib')
    )

    predictions = inference(
        test_df,
        vectorizer,
        label_encoder,
        os.path.join(model_path, f'{nickname}_model.pickle')
    )

    np.save(
        os.path.join(model_path, f'{nickname}-{split}_predictions.npy'),
        predictions
    )

    metric_score = metrics(predictions, test_df)

    print(f'Metric score: {metric_score}')


# -------------------------------------------------------------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str)
    parser.add_argument('--train_df', type=str)
    parser.add_argument('--model_path', type=str)
    parser.add_argument('--split', type=str)
    args = parser.parse_args()

    main(args.data_path, args.train_df, args.model_path, args.split)