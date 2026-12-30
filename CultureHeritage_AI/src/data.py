"""Data preparation shared by training and inference."""
from pathlib import Path
import hashlib
import re
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "Artworks.csv"
ARTIFACTS = ROOT / "artifacts"
SOURCE = "https://www.kaggle.com/datasets/mfrancis23/museum-of-modern-art-collection"
SEED = 42
TARGET = "Classification"
CLASSES = ["Architecture", "Design", "Drawing", "Illustrated Book",
           "Painting", "Photograph", "Print", "Sculpture"]
INDONESIAN = {"Architecture":"Arsitektur", "Design":"Desain", "Drawing":"Gambar",
              "Illustrated Book":"Buku ilustrasi", "Painting":"Lukisan",
              "Photograph":"Fotografi", "Print":"Seni cetak", "Sculpture":"Patung"}
MEASURES = ["Height (cm)", "Width (cm)", "Depth (cm)", "Length (cm)",
            "Diameter (cm)", "Circumference (cm)", "Weight (kg)", "Duration (sec.)"]
NUMERIC = ["Artwork Year", "Artist Birth Year"] + MEASURES
FEATURES = ["Medium", "Nationality"] + NUMERIC
REQUIRED = ["ObjectID", TARGET, "Medium", "Nationality", "Date", "BeginDate"] + MEASURES


def first_year(value):
    """Earliest stated four-digit year in the catalog date (not an exact date)."""
    match = re.search(r"(?<!\d)(1\d{3}|20\d{2})(?!\d)", str(value))
    return float(match.group()) if match else np.nan


def clean_medium(value):
    if pd.isna(value):
        return ""
    return " ".join(str(value).lower().strip().split())


def clean_nationality(value):
    if pd.isna(value):
        return "unknown"
    # Catalog can have multiple artists; keep the first non-empty entry.
    parts = re.findall(r"\(([^()]*)\)", str(value))
    values = parts if parts else [str(value)]
    return next((x.strip().lower() for x in values if x.strip()), "unknown")


def load_raw(path=DATA_PATH):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset belum tersedia: {path}. Unduh dari {SOURCE}")
    raw = pd.read_csv(path, low_memory=False, encoding="utf-8-sig")
    raw.columns = raw.columns.str.strip()
    if len(raw) < 20000 or raw.shape[1] < 12:
        raise ValueError(f"Dataset tidak memenuhi modul: {raw.shape}")
    missing = set(REQUIRED) - set(raw.columns)
    if missing:
        raise ValueError(f"Gunakan Artworks.csv MoMA. Kolom tidak ada: {sorted(missing)}")
    return raw


def prepare(raw):
    """Keep eight explicit classes; avoid IDs, titles, departments and acquisition data."""
    df = raw.drop_duplicates(subset="ObjectID").copy()
    df[TARGET] = df[TARGET].astype(str).str.strip()
    df = df.loc[df[TARGET].isin(CLASSES)].copy()
    before = len(df)
    df["Medium"] = df["Medium"].map(clean_medium)
    df["Nationality"] = df["Nationality"].map(clean_nationality)
    df["Artwork Year"] = df["Date"].map(first_year)
    df["Artist Birth Year"] = df["BeginDate"].map(first_year)
    for c in MEASURES:
        n = pd.to_numeric(df[c], errors="coerce")
        df[c] = n.where(np.isfinite(n) & (n > 0))
    # At least one material description or physical measurement is needed.
    useful = df["Medium"].ne("") | df[MEASURES].notna().any(axis=1)
    df = df.loc[useful, FEATURES + [TARGET]].copy()
    after_useful = len(df)
    # Remove repeated metadata and exclude identical inputs with contradictory labels.
    df = df.drop_duplicates(subset=FEATURES + [TARGET])
    after_duplicate = len(df)
    ambiguous = df.duplicated(subset=FEATURES, keep=False)
    df = df.loc[~ambiguous].reset_index(drop=True)
    if len(df) < 20000 or set(df[TARGET]) != set(CLASSES):
        raise ValueError("Data bersih tidak cukup atau kelas pilihan tidak lengkap.")
    audit = {"rows_raw": len(raw), "columns_raw": raw.shape[1],
             "rows_selected": before, "rows_useful": after_useful,
             "rows_unique_label": after_duplicate, "rows_clean": len(df),
             "ambiguous_removed": int(ambiguous.sum()),
             "feature_count": len(FEATURES),
             "raw_classes": raw[TARGET].value_counts().to_dict(),
             "clean_classes": df[TARGET].value_counts().to_dict(),
             "raw_missing_percent": (raw.isna().mean()*100).round(2).to_dict(),
             "columns": raw.columns.tolist()}
    return df, audit


def split_data(df):
    X, y = df[FEATURES], df[TARGET]
    X_train, X_hold, y_train, y_hold = train_test_split(
        X, y, test_size=.20, stratify=y, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(
        X_hold, y_hold, test_size=.5, stratify=y_hold, random_state=SEED)
    return X_train, X_val, X_test, y_train, y_val, y_test


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
