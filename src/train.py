# src/train.py
import argparse
import json
import os
import re
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.metrics import accuracy_score, f1_score, classification_report

@dataclass
class Config:
    train_path: str = "data/sentiment/train.csv"
    dev_path: str = "data/sentiment/dev.csv"
    test_path: str = "data/sentiment/test.csv"
    submission_path: str = "submissions/sentiment_test_predictions.csv"
    model_path: str = "models/tfidf_logreg.pkl"

def load_config(config_path: Optional[str]) -> Config:
    if config_path is None or not os.path.exists(config_path):
        return Config()
    with open(config_path, "r", encoding="utf-8") as f:
        cfg_json = json.load(f)
    def _get(d: Dict, key: str, default: str) -> str:
        return d.get(key, d.get("sentiment", {}).get(key, default))
    return Config(
        train_path=_get(cfg_json, "train_path", Config.train_path),
        dev_path=_get(cfg_json, "dev_path", Config.dev_path),
        test_path=_get(cfg_json, "test_path", Config.test_path),
        submission_path=_get(cfg_json, "submission_path", Config.submission_path),
        model_path=_get(cfg_json, "model_path", Config.model_path),
    )

_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_USER_RE = re.compile(r"@[A-Za-z0-9_]+")
_HASH_RE = re.compile(r"#[A-Za-z0-9_]+")
_WS_RE = re.compile(r"\s+")

def simple_clean(texts: pd.Series) -> pd.Series:
    def _clean(t: str) -> str:
        if not isinstance(t, str):
            return ""
        t = t.lower()
        t = _URL_RE.sub(" ", t)
        t = _USER_RE.sub(" ", t)
        t = _HASH_RE.sub(" ", t)
        t = t.replace("\u200d", " ")
        t = re.sub(r'[^\w\s]', ' ', t)
        t = _WS_RE.sub(" ", t).strip()
        t = re.sub(r'(.)\1{3,}', r'\1\1\1', t)
        t = re.sub(r'\b(\w+)(?:\s+\1){2,}\b', r'\1', t)
        return t
    return texts.apply(_clean)

def map_labels_to_binary(y: pd.Series) -> np.ndarray:
    unique_vals = sorted(pd.unique(y))
    if set(unique_vals) <= {0, 1}:
        return y.astype(int).values
    if set(unique_vals) <= {-1, 1}:
        return (y.astype(int).values == 1).astype(int)
    min_val, max_val = min(unique_vals), max(unique_vals)
    y_bin = (y.values == max_val).astype(int)
    return y_bin

def build_pipeline(char_ngram: bool = False, hybrid: bool = False,
                   ngram_range: Tuple[int,int]=(1,2),
                   max_features: int = 50000,
                   C: float = 2.0, random_state: int = 42) -> Pipeline:

    if hybrid:
        # Word-level
        word_vectorizer = TfidfVectorizer(
            ngram_range=(1,2),
            min_df=2,
            max_df=0.9,
            sublinear_tf=True,
            strip_accents="unicode",
            max_features=max_features,
        )
        # Char-level
        char_vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(3,5),
            max_features=max_features,
            sublinear_tf=True,
        )
        vectorizer = FeatureUnion([
            ("word", word_vectorizer),
            ("char", char_vectorizer)
        ])
    elif char_ngram:
        vectorizer = TfidfVectorizer(
            analyzer='char_wb',
            ngram_range=ngram_range,
            max_features=max_features,
            sublinear_tf=True
        )
    else:
        vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            min_df=2,
            max_df=0.9,
            sublinear_tf=True,
            strip_accents="unicode",
            max_features=max_features
        )

    clf = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="saga",
        C=C,
        random_state=random_state,
    )

    return Pipeline([
        ("vectorizer", vectorizer),
        ("clf", clf),
    ])

def evaluate(y_true: np.ndarray, y_pred: np.ndarray):
    acc = accuracy_score(y_true, y_pred)
    f1_binary = f1_score(y_true, y_pred, average="binary")
    f1_macro = f1_score(y_true, y_pred, average="macro")
    report = classification_report(y_true, y_pred, digits=4)
    return acc, f1_binary, f1_macro, report

def ensure_dir_for_file(path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)

def main():
    parser = argparse.ArgumentParser(description="Train sentiment classifier and generate test predictions.")
    parser.add_argument("--config", type=str, default="config.json")
    parser.add_argument("--submission_path", type=str, default=None)
    parser.add_argument("--char", action="store_true")
    parser.add_argument("--hybrid", action="store_true", help="Use both word + char TF-IDF features")
    parser.add_argument("--max-features", type=int, default=50000)
    parser.add_argument("--ngram", type=int, nargs=2, default=(1,2))
    parser.add_argument("--C", type=float, default=2.0)
    parser.add_argument("--no-header", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.submission_path:
        cfg.submission_path = args.submission_path

    # Load and clean data
    train_df = pd.read_csv(cfg.train_path)
    dev_df = pd.read_csv(cfg.dev_path)
    test_df = pd.read_csv(cfg.test_path)

    X_train = simple_clean(train_df["text"])
    X_dev = simple_clean(dev_df["text"])
    X_test = simple_clean(test_df["text"])
    y_train = map_labels_to_binary(train_df["label"])
    y_dev = map_labels_to_binary(dev_df["label"])

    pipeline = build_pipeline(char_ngram=args.char, hybrid=args.hybrid,
                              ngram_range=tuple(args.ngram), max_features=args.max_features, C=args.C)

    pipeline.fit(X_train, y_train)

    # Save model
    ensure_dir_for_file(cfg.model_path)
    joblib.dump(pipeline, cfg.model_path)

    # Evaluate on dev
    y_dev_pred = pipeline.predict(X_dev)
    acc, f1_bin, f1_macro, report = evaluate(y_dev, y_dev_pred)
    print("Dev accuracy:", f"{acc:.4f}")
    print("Dev F1 (binary):", f"{f1_bin:.4f}")
    print("Dev F1 (macro):", f"{f1_macro:.4f}")
    print("Dev classification report:\n" + report)

    # Show dev errors
    dev_df = dev_df.copy()
    dev_df["pred"] = y_dev_pred
    wrong = dev_df[dev_df["pred"] != dev_df["label"]]
    print(f"Dev errors: {len(wrong)} (showing up to 6):")
    for idx, row in wrong.head(6).iterrows():
        print("----")
        print("text:", row["text"])
        print("label:", row["label"], "pred:", row["pred"])

    # Predict test and save submission
    test_pred = pipeline.predict(X_test)
    ensure_dir_for_file(cfg.submission_path)
    out_df = pd.DataFrame({"text": test_df["text"], "label": test_pred})
    out_df.to_csv(cfg.submission_path, index=False, header=not args.no_header, encoding="utf8")
    print(f"Wrote submission to {cfg.submission_path}")
    print(f"Saved model to {cfg.model_path}")

if __name__ == "__main__":
    main()
