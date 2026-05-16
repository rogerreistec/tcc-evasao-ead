import pandas as pd

from src.features import add_evasion_features, build_binary_target


def test_add_evasion_features():
    df = pd.DataFrame(
        {
            "QT_MAT": [100],
            "QT_SIT_TRANCADA": [10],
            "QT_SIT_DESVINCULADO": [5],
            "QT_CONC": [20],
        }
    )

    result = add_evasion_features(df)

    assert result.loc[0, "QT_EVASAO"] == 15
    assert result.loc[0, "TAXA_EVASAO"] == 0.15
    assert result.loc[0, "TAXA_CONCLUSAO"] == 0.20


def test_build_binary_target():
    df = pd.DataFrame({"TAXA_EVASAO": [0.10, 0.25]})
    result = build_binary_target(df, threshold=0.20)
    assert result["ALTO_RISCO_EVASAO"].tolist() == [0, 1]
