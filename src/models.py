"""Model definitions: classical ML and deep learning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


@dataclass
class EvalResult:
    name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    history: dict | None = None
    params: dict | None = None


def evaluate_scores(y_true, y_pred, name: str, **extra) -> EvalResult:
    return EvalResult(
        name=name,
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        recall=float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        f1=float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        **extra,
    )


def train_logistic(X_train, y_train, X_test, y_test, max_features: int = 8000) -> EvalResult:
    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))),
            ("clf", LogisticRegression(max_iter=500, C=1.0, random_state=42)),
        ]
    )
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    return evaluate_scores(
        y_test,
        pred,
        name="LogisticRegression+TF-IDF",
        params={"max_features": max_features},
    )


def _encode_labels(y: np.ndarray) -> tuple[np.ndarray, dict]:
    classes = sorted(set(y.tolist()))
    mapping = {c: i for i, c in enumerate(classes)}
    encoded = np.array([mapping[v] for v in y], dtype=np.int32)
    return encoded, mapping


def _vectorize_texts(
    texts_train,
    texts_test,
    max_words: int = 12000,
    max_len: int = 80,
) -> tuple[np.ndarray, np.ndarray, keras.preprocessing.text.Tokenizer]:
    tokenizer = keras.preprocessing.text.Tokenizer(num_words=max_words, oov_token="<OOV>")
    tokenizer.fit_on_texts(texts_train)
    X_train = keras.preprocessing.sequence.pad_sequences(
        tokenizer.texts_to_sequences(texts_train), maxlen=max_len, padding="post"
    )
    X_test = keras.preprocessing.sequence.pad_sequences(
        tokenizer.texts_to_sequences(texts_test), maxlen=max_len, padding="post"
    )
    return X_train, X_test, tokenizer


def build_lstm_model(
    vocab_size: int,
    embedding_dim: int = 128,
    lstm_units: int = 64,
    dense_units: int = 32,
    dropout: float = 0.3,
) -> keras.Model:
    inputs = keras.Input(shape=(None,), dtype="int32")
    x = layers.Embedding(vocab_size, embedding_dim, mask_zero=True)(inputs)
    x = layers.Bidirectional(layers.LSTM(lstm_units, return_sequences=False))(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(dense_units, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_cnn_model(
    vocab_size: int,
    embedding_dim: int = 128,
    filters: int = 128,
    kernel_size: int = 3,
    dense_units: int = 32,
    dropout: float = 0.3,
) -> keras.Model:
    inputs = keras.Input(shape=(None,), dtype="int32")
    x = layers.Embedding(vocab_size, embedding_dim, mask_zero=True)(inputs)
    x = layers.Conv1D(filters, kernel_size, activation="relu", padding="same")(x)
    x = layers.GlobalMaxPooling1D()(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(dense_units, activation="relu")(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_deep_model(
    model_builder,
    X_train_text,
    y_train,
    X_test_text,
    y_test,
    name: str,
    epochs: int = 8,
    batch_size: int = 32,
    max_len: int = 80,
    **model_kwargs: Any,
) -> EvalResult:
    y_tr, label_map = _encode_labels(np.array(y_train))
    y_te = np.array([label_map[v] for v in y_test], dtype=np.int32)
    X_tr, X_te, tokenizer = _vectorize_texts(X_train_text, X_test_text, max_len=max_len)
    vocab_size = min(len(tokenizer.word_index) + 1, 12000)
    model = model_builder(vocab_size=vocab_size, **model_kwargs)
    print(f"  [{name}] Eğitim başlıyor ({epochs} epoch)...", flush=True)
    history = model.fit(
        X_tr,
        y_tr,
        validation_split=0.15,
        epochs=epochs,
        batch_size=batch_size,
        verbose=1,
    )
    prob = model.predict(X_te, verbose=0).reshape(-1)
    pred = (prob >= 0.5).astype(int)
    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    return evaluate_scores(
        y_te,
        pred,
        name=name,
        history=hist,
        params={"epochs": epochs, "batch_size": batch_size, "max_len": max_len, **model_kwargs},
    )


def split_data(texts, labels, groups=None, test_size=0.2):
    """Group-wise split: test grupları eğitimde hiç görülmez (daha gerçekçi)."""
    if groups is not None:
        import numpy as np
        from sklearn.model_selection import GroupShuffleSplit

        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=42)
        idx = np.arange(len(texts))
        train_idx, test_idx = next(gss.split(idx, labels, groups))
        X_train = [texts[i] for i in train_idx]
        X_test = [texts[i] for i in test_idx]
        y_train = [labels[i] for i in train_idx]
        y_test = [labels[i] for i in test_idx]
        return X_train, X_test, y_train, y_test
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=test_size, random_state=42, stratify=labels
    )
    return X_train, X_test, y_train, y_test
