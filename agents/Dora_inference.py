import argparse
import os
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score
import pickle
from joblib import load
import numpy as np
import re
import html
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.base import BaseEstimator, TransformerMixin   # ← needed for custom class

nickname = 'Dora'

# --------------------- ROBUST NLTK SETUP ---------------------
# os.system('pip3 install nltk --quiet')
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('wordnet', quiet=True)
lemmatizer = WordNetLemmatizer()

# --------------------- CUSTOM CLASS (this fixes the error) ---------------------
class TextLengthExtractor(BaseEstimator, TransformerMixin):
    """This class was used in training — must be defined here too"""
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        return np.array([[len(text.split())] for text in X]).reshape(-1, 1)

# ----------------------------------------------------------------------
def clean_text(text):
    if not isinstance(text, str):
        text = str(text)
    text = html.unescape(text)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip().lower()
    text = re.sub(r'\b\d+\b', '', text)
    tokens = word_tokenize(text)
    text = ' '.join([lemmatizer.lemmatize(t) for t in tokens])
    return text

def read_data(path):
    df = pd.read_excel(path)
    return df

def split_data(df, split='test'):
    test_df = df[df['split'] == split].copy()
    return test_df

def load_model(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

def load_vectorizer(path):
    return load(path)

def load_selector(path):
    return load(path)

def load_labelencoder(path):
    return load(path)

def inference(test_df, vectorizer, selector, label_encoder, model_path):
    test_df = test_df.copy()
    test_df['Text'] = test_df['Text'].apply(clean_text)

    X_test = vectorizer.transform(test_df['Text'])
    X_test = selector.transform(X_test)

    model = load_model(model_path)
    predictions = model.predict(X_test)
    predictions = label_encoder.inverse_transform(predictions)
    return predictions

def metrics(predictions, test_df):
    kappa = cohen_kappa_score(test_df['Label'], predictions, weights='quadratic')
    f1 = f1_score(test_df['Label'], predictions, average='macro')
    return 0.5 * kappa + 0.5 * f1

def main(data_path, train_file, model_path, split):
    df = read_data(os.path.join(data_path, train_file))
    test_df = split_data(df, split)

    label_encoder = load_labelencoder(os.path.join(model_path, f'{nickname}_labelencoder.joblib'))
    vectorizer = load_vectorizer(os.path.join(model_path, f'{nickname}_vectorizer.joblib'))
    selector = load_selector(os.path.join(model_path, f'{nickname}_selector.joblib'))

    predictions = inference(
        test_df,
        vectorizer,
        selector,
        label_encoder,
        os.path.join(model_path, f'{nickname}_model.pickle')
    )

    np.save(os.path.join(model_path, f'{nickname}-{split}_predictions.npy'), predictions)

    metric_score = metrics(predictions, test_df)
    print(f'Metric score on {split} split: {metric_score}')

# ----------------------------------------------------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str)
    parser.add_argument('--train_df', type=str)
    parser.add_argument('--model_path', type=str)
    parser.add_argument('--split', type=str)
    args = parser.parse_args()

    main(args.data_path, args.train_df, args.model_path, args.split)