import pandas as pd

from src.transform import prepare_base


def test_prepare_base_filters_ead_and_sets_year():
    df = pd.DataFrame(
        {
            "tp_modalidade_ensino": [1, 2],
            "qt_mat": [50, 100],
            "qt_sit_trancada": [2, 8],
            "qt_sit_desvinculado": [1, 4],
        }
    )

    result = prepare_base(df, year=2024)

    assert len(result) == 1
    assert result.iloc[0]["QT_MAT"] == 100
    assert result.iloc[0]["NU_ANO_CENSO"] == 2024
