from __future__ import annotations

from pathlib import Path
import zipfile
import pandas as pd

from .config import CSV_CANDIDATES, ZIP_CSV_ENCODING_FALLBACKS


def resolve_path(path: Path | str) -> Path:
    return Path(path).expanduser().resolve()


def list_zip_members(zip_path: Path | str) -> list[str]:
    zip_path = resolve_path(zip_path)
    if not zip_path.exists():
        raise FileNotFoundError(f"Arquivo ZIP não encontrado: {zip_path}")
    if zip_path.suffix.lower() != ".zip":
        raise ValueError(f"Extensão inválida para arquivo ZIP: {zip_path.name}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        return zf.namelist()


def is_csv_member(name: str) -> bool:
    return name.lower().endswith(".csv")


def find_candidate_csv(zip_path: Path | str, contains: str = "curso") -> str | None:
    zip_path = resolve_path(zip_path)
    contains = contains.lower().strip()
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()

    candidates = [name for name in members if is_csv_member(name) and contains in name.lower()]
    if candidates:
        return sorted(candidates, key=lambda path: len(path))[0]

    generic_candidates = [name for name in members if is_csv_member(name)]
    if generic_candidates:
        return sorted(generic_candidates, key=lambda path: len(path))[0]

    return None


def read_csv_from_zip(
    zip_path: Path | str,
    member_name: str,
    sep: str = ";",
    low_memory: bool = False,
) -> pd.DataFrame:
    zip_path = resolve_path(zip_path)
    if not member_name:
        raise ValueError("Nome do membro CSV não pode ser vazio.")

    last_error: Exception | None = None
    for encoding in ZIP_CSV_ENCODING_FALLBACKS:
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                with zf.open(member_name) as file:
                    return pd.read_csv(
                        file,
                        sep=sep,
                        encoding=encoding,
                        low_memory=low_memory,
                    )
        except UnicodeDecodeError as error:
            last_error = error
            continue
        except Exception as error:
            raise RuntimeError(f"Falha ao ler {member_name} em {zip_path.name}: {error}") from error

    raise UnicodeDecodeError(
        "utf-8",
        b"",
        0,
        1,
        f"Não foi possível decodificar {member_name} em {zip_path.name} com encodings {ZIP_CSV_ENCODING_FALLBACKS}",
    ) from last_error


def load_course_file_from_zip(zip_path: Path | str) -> pd.DataFrame:
    zip_path = resolve_path(zip_path)
    member = None
    for candidate in CSV_CANDIDATES:
        member = find_candidate_csv(zip_path, contains=candidate)
        if member:
            break

    if not member:
        raise FileNotFoundError(
            f"Nenhum arquivo CSV válido encontrado em {zip_path}. "
            f"Procure por arquivos contendo {CSV_CANDIDATES} ou com extensão .csv."
        )

    return read_csv_from_zip(zip_path, member_name=member)
