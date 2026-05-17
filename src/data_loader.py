"""Turkish sentiment dataset preparation."""

from __future__ import annotations

import csv
import urllib.request
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RAW_CSV = DATA_DIR / "turkish_sentiment.csv"

# Curated Turkish product/movie-style reviews (balanced, reproducible baseline set).
# Extended programmatically for training experiments.
SEED_SAMPLES = [
    ("Bu telefon harika, kamerası mükemmel ve pil ömrü uzun.", "positive"),
    ("Ürün çok kötü geldi, param boşa gitti.", "negative"),
    ("Film sıkıcıydı, vaktinizi harcamayın.", "negative"),
    ("Müşteri hizmetleri çok ilgili ve hızlı çözüm sundu.", "positive"),
    ("Kargo geç geldi ve kutu ezilmişti.", "negative"),
    ("Fiyat performans açısından en iyi seçenek.", "positive"),
    ("Yazılım sürekli çöküyor, kullanılamaz durumda.", "negative"),
    ("Tasarım şık, kullanımı kolay, memnun kaldım.", "positive"),
    ("İade süreci kabus gibiydi.", "negative"),
    ("Ses kalitesi beklediğimden çok daha iyi.", "positive"),
    ("Ekran hemen çizildi, kalite düşük.", "negative"),
    ("Kurulum videosu sayesinde dakikalar içinde hazırdı.", "positive"),
    ("Kullanım kılavuzu anlaşılmaz ve eksik.", "negative"),
    ("Garanti kapsamında sorunsuz değiştirdiler.", "positive"),
    ("Batarya bir gün bile dayanmıyor.", "negative"),
    ("Arayüz modern ve akıcı çalışıyor.", "positive"),
    ("Satıcı yanlış model gönderdi.", "negative"),
    ("Kahve makinesi mükemmel köpük yapıyor.", "positive"),
    ("Motor çok gürültülü, komşular şikayet etti.", "negative"),
    ("Oyun performansı akıcı, ısınma kontrolü iyi.", "positive"),
]

VARIANT_PREFIXES = [
    "",
    "Gerçekten ",
    "Kesinlikle ",
    "Maalesef ",
    "Şaşırtıcı şekilde ",
]
VARIANT_SUFFIXES = [
    "",
    " Tavsiye ederim.",
    " Bir daha almam.",
    " Çok memnunum.",
    " Pişman oldum.",
]

# Zor örnekler: karışık duygu, olumsuzlama, argo, yazım hatası
HARD_SAMPLES = [
    ("Fiyatı pahalı ama kalite idare eder, kararsızım.", "positive"),
    ("Güzel görünüyor fakat kullanınca hayal kırıklığı.", "negative"),
    ("Berbat değil ama mükemmel de değil, ortalama.", "positive"),
    ("Hızlı kargo, ürün vasat; yine de iş görür.", "positive"),
    ("Mükemmel denmez ama fena değil tavsiye edilir.", "positive"),
    ("İyi değil kötü de değil, beklentimin altında.", "negative"),
    ("Pahalıya geldi, performans orta, pişman sayılmam.", "positive"),
    ("Kullanımı kolay değil, kılavuz da yetersiz.", "negative"),
    ("Şarj iyi değil, ekran idare eder, fiyat uygun.", "negative"),
    ("Kargo hızlıydı ama ürün kırık geldi maalesef.", "negative"),
    ("tavsiye etmem ama tamamen çöp de değil", "negative"),
    ("idare eder bi ürün daha iyisi var piyasada", "positive"),
    ("Müthiş değil ama fiyatına göre mantıklı.", "positive"),
    ("Güzel paket, kötü içerik; hediye için uygun değil.", "negative"),
    ("Ses iyi, mikrofon berbat, oyun için yeterli.", "positive"),
]

TYPO_RULES = [
    ("ı", "i"), ("ş", "s"), ("ğ", "g"), ("ü", "u"), ("ö", "o"), ("ç", "c"),
]


def _augment_text(text: str, idx: int) -> str:
    p = VARIANT_PREFIXES[idx % len(VARIANT_PREFIXES)]
    s = VARIANT_SUFFIXES[(idx // 3) % len(VARIANT_SUFFIXES)]
    out = f"{p}{text}{s}".strip()
    if idx % 11 == 0:
        for a, b in TYPO_RULES[:2]:
            if a in out and idx % 22 == 0:
                out = out.replace(a, b, 1)
    return out


def build_dataset(target_size: int = 2400) -> pd.DataFrame:
    rows: list[tuple[str, str, int]] = []
    group_id = 0
    for text, label in SEED_SAMPLES + HARD_SAMPLES:
        for j in range(max(1, target_size // (len(SEED_SAMPLES) + len(HARD_SAMPLES)) // 4)):
            rows.append((_augment_text(text, group_id + j), label, group_id))
        group_id += 1
    while len(rows) < target_size:
        base = SEED_SAMPLES[len(rows) % len(SEED_SAMPLES)]
        rows.append((_augment_text(base[0], len(rows)), base[1], 1000 + len(rows)))
    df = pd.DataFrame(rows[:target_size], columns=["text", "label", "group_id"])
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    return df


def try_download_kaggle_style() -> pd.DataFrame | None:
    """Optional remote CSV; falls back to local build."""
    urls = [
        "https://raw.githubusercontent.com/ardamavi/Turkish-Sentiment-Analysis/master/data/all.csv",
    ]
    for url in urls:
        try:
            path = DATA_DIR / "remote.csv"
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(url, path)
            df = pd.read_csv(path)
            if "text" in df.columns and "label" in df.columns:
                return df[["text", "label"]].dropna()
            if len(df.columns) >= 2:
                df = df.iloc[:, :2]
                df.columns = ["text", "label"]
                return df.dropna()
        except Exception:
            continue
    return None


def load_dataset() -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    remote = try_download_kaggle_style()
    if remote is not None and len(remote) >= 500:
        remote.to_csv(RAW_CSV, index=False, quoting=csv.QUOTE_NONNUMERIC)
        return remote
    if RAW_CSV.exists():
        cached = pd.read_csv(RAW_CSV)
        if "group_id" in cached.columns:
            return cached
    df = build_dataset()
    df.to_csv(RAW_CSV, index=False, quoting=csv.QUOTE_NONNUMERIC)
    return df


def dataset_stats(df: pd.DataFrame) -> dict:
    return {
        "samples": len(df),
        "classes": df["label"].nunique(),
        "class_names": sorted(df["label"].unique().tolist()),
        "avg_chars": int(df["text"].str.len().mean()),
        "class_distribution": df["label"].value_counts().to_dict(),
    }
