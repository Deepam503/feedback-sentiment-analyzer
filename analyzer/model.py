"""Step 2: train, evaluate, save, load and use the sentiment model."""
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from analyzer.preprocess import clean_text

MODEL_PATH = "model.joblib"
LABELS = ("negative", "neutral", "positive")


def build_pipeline():
    """TF-IDF turns text into numbers; Logistic Regression learns from them.

    ngram_range=(1, 2) lets the model see pairs of words like "not good".
    """
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), preprocessor=clean_text)),
        ("clf", LogisticRegression(max_iter=1000)),
    ])


def load_labeled_data(csv_path):
    df = pd.read_csv(csv_path)
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError("CSV must have 'text' and 'label' columns")
    df = df.dropna(subset=["text", "label"]).drop_duplicates(subset=["text"])
    df["label"] = df["label"].str.strip().str.lower()
    return df


def train_model(csv_path, extra_csv=None, model_path=MODEL_PATH):
    """Train the model and report accuracy honestly.

    csv_path  : real/hand-written labelled data. 30% is kept aside as the test set.
    extra_csv : optional extra training data (e.g. synthetic). It is used ONLY for
                training, never for testing, so the accuracy is not inflated.
    The final saved model is trained on everything.
    """
    df = load_labeled_data(csv_path)
    extra = load_labeled_data(extra_csv) if extra_csv else df.iloc[0:0]

    train_df, test_df = train_test_split(
        df, test_size=0.3, random_state=42, stratify=df["label"]
    )
    train_all = pd.concat([train_df, extra], ignore_index=True)

    pipeline = build_pipeline()
    pipeline.fit(train_all["text"], train_all["label"])
    predictions = pipeline.predict(test_df["text"])
    accuracy = accuracy_score(test_df["label"], predictions)
    report = classification_report(test_df["label"], predictions, zero_division=0)

    everything = pd.concat([df, extra], ignore_index=True)
    final_model = build_pipeline()
    final_model.fit(everything["text"], everything["label"])
    joblib.dump(final_model, model_path)
    return accuracy, report, len(everything), len(test_df)


def load_model(model_path=MODEL_PATH):
    try:
        return joblib.load(model_path)
    except FileNotFoundError:
        raise FileNotFoundError("No trained model found. Run: python main.py train")


def predict_texts(model, texts):
    """Return a list of (label, confidence) for each text."""
    texts = list(texts)
    labels = model.predict(texts)
    confidences = model.predict_proba(texts).max(axis=1)
    return [(label, round(float(conf), 3)) for label, conf in zip(labels, confidences)]
