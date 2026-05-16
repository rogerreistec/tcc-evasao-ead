from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"

DEFAULT_EVASION_THRESHOLD = 0.20
DEFAULT_ZIP_YEARS = [2020, 2021, 2022, 2023, 2024, 2025, 2026]
CSV_CANDIDATES = ["curso", "curso_ies", "cursos"]
ZIP_CSV_ENCODING_FALLBACKS = ["latin1", "utf-8", "utf-16"]
ZIP_FILE_EXTENSIONS = [".zip"]
