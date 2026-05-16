from __future__ import annotations

import numpy as np
import pandas as pd


def safe_divide(numerator: pd.Series, denominator: pd.Series, fill_value: float = 0.0) -> pd.Series:
    """
    Divide two series safely, avoiding division by zero.
    
    Args:
        numerator: Series to be divided
        denominator: Series to divide by
        fill_value: Value to use when denominator is zero (default: 0.0)
    
    Returns:
        Result series with safe division handling
    """
    denominator = denominator.replace(0, np.nan)
    result = numerator / denominator
    return result.fillna(fill_value)


def add_evasion_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add evasion-related features to dataframe.
    
    Calculates:
    - QT_EVASAO: Total number of evaded students (trancada + desvinculado)
    - TAXA_EVASAO: Evasion rate (evasao / matriculas)
    - TAXA_CONCLUSAO: Completion rate (concluinte / matriculas)
    - TAXA_INGRESSO: Ingress rate (ingresso / matriculas)
    
    Args:
        df: Input dataframe
    
    Returns:
        Dataframe with added features
    """
    df = df.copy()

    qt_mat = df.get("QT_MAT", 0)
    qt_trancada = df.get("QT_SIT_TRANCADA", 0)
    qt_desvinculado = df.get("QT_SIT_DESVINCULADO", 0)
    qt_conc = df.get("QT_CONC", 0)
    qt_ing = df.get("QT_ING", 0)

    df["QT_EVASAO"] = qt_trancada + qt_desvinculado
    df["TAXA_EVASAO"] = safe_divide(df["QT_EVASAO"], qt_mat, fill_value=0.0)
    df["TAXA_CONCLUSAO"] = safe_divide(qt_conc, qt_mat, fill_value=0.0)
    df["TAXA_INGRESSO"] = safe_divide(qt_ing, qt_mat, fill_value=0.0)

    return df


def build_binary_target(df: pd.DataFrame, threshold: float = 0.20) -> pd.DataFrame:
    """
    Build binary target variable for classification.
    
    Args:
        df: Input dataframe with TAXA_EVASAO column
        threshold: Threshold for high evasion risk (default: 0.20)
    
    Returns:
        Dataframe with ALTO_RISCO_EVASAO binary column
    """
    df = df.copy()
    if "TAXA_EVASAO" not in df.columns:
        raise ValueError("TAXA_EVASAO column not found in dataframe")
    
    df["ALTO_RISCO_EVASAO"] = (df["TAXA_EVASAO"] >= threshold).astype(int)
    return df

