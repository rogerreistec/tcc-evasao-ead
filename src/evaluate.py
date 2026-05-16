from __future__ import annotations

import pandas as pd


def report_to_dataframe(report: dict) -> pd.DataFrame:
    return pd.DataFrame(report).transpose()


def summarize_reports(results) -> pd.DataFrame:
    rows = []
    for result in results:
        weighted_avg = result.report.get("weighted avg", {})
        rows.append(
            {
                "modelo": result.model_name,
                "precision": weighted_avg.get("precision", 0),
                "recall": weighted_avg.get("recall", 0),
                "f1_score": weighted_avg.get("f1-score", 0),
            }
        )
    return pd.DataFrame(rows).sort_values(by="f1_score", ascending=False)
