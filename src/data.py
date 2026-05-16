from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import RAW_DIR
from .extract import load_course_file_from_zip
from .features import add_evasion_features
from .transform import prepare_base


def resolve_path(path: Path | str) -> Path:
    return Path(path).expanduser().resolve()


def discover_zip_files(root_dir: Path | str = RAW_DIR, years: list[int] | None = None) -> dict[int, Path]:
    root_dir = resolve_path(root_dir)
    if not root_dir.exists():
        raise FileNotFoundError(f"Diretório de dados não existe: {root_dir}")

    if years is None:
        years = [2020, 2021, 2022, 2023, 2024, 2025, 2026]

    mapping: dict[int, Path] = {}
    for zip_file in root_dir.glob("*.zip"):
        name = zip_file.name
        for year in years:
            if str(year) in name:
                mapping[year] = zip_file
                break

    return dict(sorted(mapping.items()))


def load_year_from_zip(zip_path: Path | str, year: int) -> pd.DataFrame:
    zip_path = resolve_path(zip_path)
    df = load_course_file_from_zip(zip_path)
    df = prepare_base(df, year=year)
    df = add_evasion_features(df)
    return df


def build_dataset(selected_years: list[int], zip_map: dict[int, Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for year in selected_years:
        if year not in zip_map:
            raise KeyError(f"Ano selecionado não encontrado no mapa de arquivos: {year}")
        frames.append(load_year_from_zip(zip_map[year], year))

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True)


__all__ = [
    "discover_zip_files",
    "load_year_from_zip",
    "build_dataset",
]