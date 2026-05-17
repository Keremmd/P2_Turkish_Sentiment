"""Main training pipeline and hyperparameter experiments."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import dataset_stats, load_dataset  # noqa: E402
from src.models import (  # noqa: E402
    build_cnn_model,
    build_lstm_model,
    split_data,
    train_deep_model,
    train_logistic,
)

RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def result_to_dict(r) -> dict:
    return {
        "name": r.name,
        "accuracy": r.accuracy,
        "precision": r.precision,
        "recall": r.recall,
        "f1": r.f1,
        "params": r.params,
    }


def plot_training_curves(histories: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for label, hist in histories.items():
        if not hist:
            continue
        axes[0].plot(hist["loss"], label=f"{label} train")
        if "val_loss" in hist:
            axes[0].plot(hist["val_loss"], linestyle="--", label=f"{label} val")
        axes[1].plot(hist["accuracy"], label=f"{label} train")
        if "val_accuracy" in hist:
            axes[1].plot(hist["val_accuracy"], linestyle="--", label=f"{label} val")
    axes[0].set_title("Loss")
    axes[1].set_title("Accuracy")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_comparison_bar(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=df, x="model", y="f1", hue="experiment", ax=ax)
    ax.set_ylabel("Weighted F1")
    ax.set_xlabel("Model")
    ax.set_title("Model Karşılaştırması")
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_baseline(X_train, y_train, X_test, y_test) -> list:
    return [train_logistic(X_train, y_train, X_test, y_test)]


def run_deep_models(X_train, y_train, X_test, y_test) -> list:
    results = []
    results.append(
        train_deep_model(
            build_lstm_model,
            X_train,
            y_train,
            X_test,
            y_test,
            name="BiLSTM",
            epochs=6,
            lstm_units=64,
            dropout=0.3,
        )
    )
    results.append(
        train_deep_model(
            build_cnn_model,
            X_train,
            y_train,
            X_test,
            y_test,
            name="TextCNN",
            epochs=6,
            filters=128,
            dropout=0.3,
        )
    )
    return results


def run_hyperparameter_grid(X_train, y_train, X_test, y_test) -> pd.DataFrame:
    """Ek1: epoch, batch, lstm_units, dropout grid."""
    rows = []
    configs = [
        {"epochs": 4, "batch_size": 32, "lstm_units": 32, "dropout": 0.2},
        {"epochs": 6, "batch_size": 32, "lstm_units": 64, "dropout": 0.3},
        {"epochs": 8, "batch_size": 16, "lstm_units": 96, "dropout": 0.4},
        {"epochs": 10, "batch_size": 16, "lstm_units": 128, "dropout": 0.5},
    ]
    for i, cfg in enumerate(configs):
        r = train_deep_model(
            build_lstm_model,
            X_train,
            y_train,
            X_test,
            y_test,
            name=f"BiLSTM_cfg{i+1}",
            **cfg,
        )
        row = {
            "experiment": f"cfg_{i+1}",
            "model": "BiLSTM",
            "epochs": cfg["epochs"],
            "batch_size": cfg["batch_size"],
            "lstm_units": cfg["lstm_units"],
            "dropout": cfg["dropout"],
            "accuracy": r.accuracy,
            "f1": r.f1,
            "final_train_loss": r.history["loss"][-1] if r.history else None,
            "final_val_loss": r.history.get("val_loss", [None])[-1] if r.history else None,
        }
        rows.append(row)
        if r.history:
            plot_training_curves(
                {f"cfg_{i+1}": r.history},
                FIGURES_DIR / f"hyperparam_cfg_{i+1}.png",
            )
    return pd.DataFrame(rows)


def main() -> None:
    import warnings

    warnings.filterwarnings("ignore", category=UserWarning, module="keras")
    sns.set_theme(style="whitegrid")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Veri seti yükleniyor...", flush=True)
    df = load_dataset()
    stats = dataset_stats(df)
    save_json(stats, RESULTS_DIR / "dataset_stats.json")

    texts = df["text"].tolist()
    labels = df["label"].tolist()
    groups = df["group_id"].tolist() if "group_id" in df.columns else None
    X_train, X_test, y_train, y_test = split_data(texts, labels, groups=groups)

    split_info = {
        "train": len(X_train),
        "test": len(X_test),
        "split": "80/20 group-wise (unseen templates in test)",
    }
    save_json(split_info, RESULTS_DIR / "split_info.json")

    all_results = []
    print("\n[1/3] TF-IDF + Lojistik Regresyon...", flush=True)
    all_results.extend(run_baseline(X_train, y_train, X_test, y_test))
    print("\n[2/3] BiLSTM ve TextCNN (bu adım 2-5 dk sürebilir)...", flush=True)
    deep = run_deep_models(X_train, y_train, X_test, y_test)
    all_results.extend(deep)

    summary = [result_to_dict(r) for r in all_results]
    save_json(summary, RESULTS_DIR / "model_comparison.json")

    comp_df = pd.DataFrame(summary)
    comp_df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    histories = {r.name: r.history for r in deep if r.history}
    plot_training_curves(histories, FIGURES_DIR / "baseline_training_curves.png")

    print("\n[3/3] Hiperparametre taraması (4 BiLSTM deneyi)...", flush=True)
    hp_df = run_hyperparameter_grid(X_train, y_train, X_test, y_test)
    hp_df.to_csv(RESULTS_DIR / "hyperparameter_results.csv", index=False)

    hp_plot = hp_df.copy()
    hp_plot["model"] = "BiLSTM"
    plot_comparison_bar(hp_plot, FIGURES_DIR / "hyperparameter_f1.png")

    # Loss vs epochs chart for report
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(hp_df["epochs"], hp_df["f1"], marker="o", label="F1")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("F1 Score")
    ax.set_title("Epoch Sayısına Göre Başarım")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "epoch_vs_f1.png", dpi=150)
    plt.close(fig)

    best = hp_df.sort_values("f1", ascending=False).iloc[0].to_dict()
    save_json({"best_hyperparameters": best}, RESULTS_DIR / "best_hyperparameters.json")

    print("=== Dataset ===")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("\n=== Model Comparison ===")
    print(comp_df.to_string(index=False))
    print("\n=== Best Hyperparameters ===")
    print(json.dumps(best, ensure_ascii=False, indent=2))
    print(f"\nResults saved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
