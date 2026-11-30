"""Загрузка оригинальных данных UCI, очистка и единое разбиение."""
from pathlib import Path
import hashlib
import io
import json
import zipfile
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def load_data(task):
    name = "dry_bean" if task == "classification" else "auto_mpg"
    path = DATA / "raw" / f"{name}.zip"
    if not path.is_file():
        raise FileNotFoundError(f"Отсутствует архив датасета: {path.relative_to(ROOT)}")
    content = path.read_bytes()
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    if hashlib.sha256(content).hexdigest() != manifest[name]["sha256"]:
        raise ValueError(f"Контрольная сумма архива {path.name} отличается от сохранённой")
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        if task == "classification":
            member = next(n for n in archive.namelist() if n.endswith(".xlsx"))
            df = pd.read_excel(io.BytesIO(archive.read(member)))
            target = "Class"
        else:
            member = next(n for n in archive.namelist() if n.split("/")[-1] == "auto-mpg.data")
            columns = ["mpg", "cylinders", "displacement", "horsepower", "weight",
                       "acceleration", "model_year", "origin", "car_name"]
            df = pd.read_csv(io.BytesIO(archive.read(member)), sep=r"\s+", names=columns, na_values="?")
            target = "mpg"
    original = len(df)
    duplicates = int(df.duplicated().sum())
    # Remove exact duplicate observations BEFORE splitting; never delete based on test quality.
    df = df.drop_duplicates().reset_index(drop=True)
    if task == "classification":
        conflicts = df.groupby(list(df.columns.drop(target)))[target].nunique()
        if (conflicts > 1).any():
            raise ValueError("Найдены одинаковые признаки с противоречивыми классами")
    X = df.drop(columns=[target] + (["car_name"] if task == "regression" else []))
    y = df[target]
    indices = np.arange(len(df))
    train, test = train_test_split(indices, test_size=.2, random_state=42,
                                   stratify=y if task == "classification" else None)
    return {"X_train": X.iloc[train], "X_test": X.iloc[test],
            "y_train": y.iloc[train], "y_test": y.iloc[test],
            "train_indices": train, "test_indices": test,
            "audit": {"original_rows": original, "duplicates_removed": duplicates,
                      "clean_rows": len(df), "features": X.shape[1],
                      "missing_train": X.iloc[train].isna().sum().to_dict()}}
