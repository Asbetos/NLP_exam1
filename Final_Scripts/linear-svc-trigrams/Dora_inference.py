import argparse
import os
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score
import pickle
from joblib import load
import numpy as np
import re
import html

nickname = 'Dora'

# -------------------------------------------------------------------------------

def read_data(path):
    df = pd.read_excel(path)
    return df


def split_data(df, split='test'):
    test_df = df[df['split'] == split].copy()
    return test_df


def load_model(path):
    with open(path, 'rb') as f:
        loaded_model = pickle.load(f)
    return loaded_model


def load_vectorizer(path):
    return load(path)


def load_labelencoder(path):
    return load(path)

def clean_text(text):
    """Same cleaning as before — MUST be used in both train & inference"""
    if not isinstance(text, str):
        text = str(text)
    text = html.unescape(text)
    text = re.sub(r'<[^>]+>', ' ', text)  # remove HTML tags
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def inference(test_df, vectorizer, label_encoder, model_path):
    test_df = test_df.copy()
    test_df['Text'] = test_df['Text'].astype(str)
    test_df['Text'] = test_df['Text'].apply(clean_text)

    X_test = vectorizer.transform(test_df['Text'])

    model = load_model(model_path)

    predictions = model.predict(X_test)

    predictions = label_encoder.inverse_transform(predictions)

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