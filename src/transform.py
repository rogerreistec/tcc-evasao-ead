from __future__ import annotations

import pandas as pd


NUMERIC_COLUMNS_CANDIDATES = [
    "QT_MAT",
    "QT_SIT_TRANCADA",
    "QT_SIT_DESVINCULADO",
    "QT_CONC",
    "QT_ING",
    "QT_VG_TOTAL",
]

REQUIRED_NUMERIC_COLUMNS = [
    "QT_MAT",
    "QT_SIT_TRANCADA",
    "QT_SIT_DESVINCULADO",
    "QT_CONC",
]

OPTIONAL_NUMERIC_COLUMNS = [
    "QT_ING",
    "QT_VG_TOTAL",
]

EAD_MODALITY_CODES = ["2"]


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(col).strip().upper() for col in df.columns]
    return df


def coerce_numeric_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    return df


def filter_ead(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "TP_MODALIDADE_ENSINO" in df.columns:
        modalidade = df["TP_MODALIDADE_ENSINO"].astype(str)
        return df[modalidade.isin(EAD_MODALITY_CODES)]
    return df


def ensure_required_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in REQUIRED_NUMERIC_COLUMNS + OPTIONAL_NUMERIC_COLUMNS:
        if col not in df.columns:
            df[col] = 0
    return df


def prepare_base(df: pd.DataFrame, year: int | None = None) -> pd.DataFrame:
    df = normalize_columns(df)
    df = coerce_numeric_columns(df, NUMERIC_COLUMNS_CANDIDATES)
    df = filter_ead(df)
    df = ensure_required_columns(df)

    if year is not None:
        df["NU_ANO_CENSO"] = year

    return df
