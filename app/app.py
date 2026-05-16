from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import DEFAULT_EVASION_THRESHOLD, RAW_DIR
from src.data import build_dataset, discover_zip_files
from src.features import add_evasion_features, build_binary_target


# =========================================================
# CONFIGURAÇÃO GERAL
# =========================================================
st.set_page_config(
    page_title="TCC - Evasão de Alunos no EAD",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

TARGET_YEARS = [2020, 2021, 2022, 2023, 2024]

ASSETS_DIR = ROOT_DIR / "app" / "assets"
SIDEBAR_LOGO_PATH = ASSETS_DIR / "sidebar_logo.png"
HEADER_LOGO_PATH = ASSETS_DIR / "header_logo.png"

PROCESSED_DIR = ROOT_DIR / "data" / "processed"
PROCESSED_PARQUET = PROCESSED_DIR / "evasao_ead.parquet"


# =========================================================
# HELPERS
# =========================================================
def find_first_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def format_count(value: int | float) -> str:
    try:
        return f"{int(value):,}".replace(",", ".")
    except Exception:
        return str(value)


def safe_numeric(series: pd.Series, fill_value: float = 0.0) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(fill_value)


def plot_chart(fig) -> None:
    st.plotly_chart(fig, config={"displayModeBar": False})


def ensure_features(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    if df.empty:
        return df

    df = df.copy()

    if "TAXA_EVASAO" not in df.columns:
        df = add_evasion_features(df)

    if "ALTO_RISCO_EVASAO" not in df.columns:
        df = build_binary_target(df, threshold=threshold)

    return df


# =========================================================
# IDENTIDADE VISUAL
# =========================================================
def render_sidebar_logo() -> None:
    if SIDEBAR_LOGO_PATH.exists():
        st.image(str(SIDEBAR_LOGO_PATH), width=100)
        return

    st.markdown(
        """
        <div style="
            width:92px;
            height:92px;
            border-radius:24px;
            background:linear-gradient(135deg,#0f4c81,#1ca26a);
            display:flex;
            align-items:center;
            justify-content:center;
            margin:8px auto 18px auto;
            box-shadow:0 12px 28px rgba(0,0,0,.18);
            font-size:2rem;">
            🎓📊
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_header_logo() -> None:
    if HEADER_LOGO_PATH.exists():
        st.image(str(HEADER_LOGO_PATH), width=135)
        return

    st.markdown(
        """
        <div style="
            width:130px;
            height:130px;
            border-radius:30px;
            background:linear-gradient(135deg,#0f4c81,#1ca26a);
            display:flex;
            align-items:center;
            justify-content:center;
            box-shadow:0 18px 40px rgba(0,0,0,.18);
            font-size:3rem;">
            🎓📈
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    col_logo, col_text = st.columns([1, 6], gap="medium")

    with col_logo:
        render_header_logo()

    with col_text:
        st.markdown(
            """
            <h1 style="margin:0; font-size:2.35rem; line-height:1.1;">
                TCC - Evasão de Alunos no EAD
            </h1>
            <p style="margin-top:10px; color:#4b5563; font-size:1.05rem; max-width:950px;">
                Painel analítico para estudo da evasão no ensino superior a distância no Brasil,
                com série histórica, análise por UF, ranking de cursos e leitura metodológica.
            </p>
            """,
            unsafe_allow_html=True,
        )


# =========================================================
# DESCOBERTA E CARGA DOS DADOS
# =========================================================
def discover_raw_years() -> dict[int, str]:
    try:
        return discover_zip_files(root_dir=RAW_DIR, years=TARGET_YEARS)
    except Exception:
        return {}


@st.cache_data(show_spinner=True)
def load_processed_dataset(threshold: float) -> pd.DataFrame:
    if not PROCESSED_PARQUET.exists():
        return pd.DataFrame()

    df = pd.read_parquet(PROCESSED_PARQUET)
    return ensure_features(df, threshold)


@st.cache_data(show_spinner=True)
def load_raw_dataset(selected_years: list[int], threshold: float) -> pd.DataFrame:
    zip_map = discover_raw_years()

    if not zip_map:
        return pd.DataFrame()

    years_to_load = [year for year in selected_years if year in zip_map]
    if not years_to_load:
        return pd.DataFrame()

    df = build_dataset(years_to_load, zip_map)
    return ensure_features(df, threshold)


def get_available_years() -> list[int]:
    raw_years = sorted(discover_raw_years().keys())
    if raw_years:
        return raw_years

    if PROCESSED_PARQUET.exists():
        try:
            df = pd.read_parquet(PROCESSED_PARQUET, columns=["NU_ANO_CENSO"])
            return sorted(df["NU_ANO_CENSO"].dropna().astype(int).unique().tolist())
        except Exception:
            return []

    return []


def load_data(selected_years: list[int], threshold: float) -> pd.DataFrame:
    processed_df = load_processed_dataset(threshold)

    if not processed_df.empty:
        if "NU_ANO_CENSO" in processed_df.columns:
            processed_df = processed_df[
                processed_df["NU_ANO_CENSO"].astype(int).isin(selected_years)
            ]
        return processed_df

    return load_raw_dataset(selected_years, threshold)


# =========================================================
# SIDEBAR
# =========================================================
def render_sidebar() -> tuple[list[int], float, str]:
    with st.sidebar:
        render_sidebar_logo()

        st.header("⚙️ Configurações")

        available_years = get_available_years()
        missing_years = [year for year in TARGET_YEARS if year not in available_years]

        st.markdown("### 📅 Anos disponíveis")
        if available_years:
            st.success(", ".join(str(year) for year in available_years))
        else:
            st.warning("Nenhum ano encontrado.")

        if missing_years:
            st.markdown("### ⚠️ Anos faltando")
            st.write(", ".join(str(year) for year in missing_years))

        if not available_years:
            st.info(
                "Na nuvem, os arquivos brutos grandes do INEP não são enviados pelo GitHub. "
                "Para publicar o app com dados, gere uma base leve em "
                "`data/processed/evasao_ead.parquet` e envie ao GitHub se o arquivo ficar pequeno."
            )
            st.stop()

        if 2024 in available_years:
            default_years = [2024]
        else:
            default_years = [available_years[-1]]

        selected_years = st.multiselect(
            "Selecione os anos para análise",
            options=available_years,
            default=default_years,
            help="O app suporta 2020–2024, mas abre com apenas um ano para ficar leve.",
        )

        if not selected_years:
            st.warning("Selecione pelo menos um ano.")
            st.stop()

        page = st.radio(
            "Página",
            [
                "Visão geral",
                "Mapa por UF",
                "Top cursos",
                "Distribuição",
                "Dimensões",
                "Metodologia",
            ],
            index=0,
            help="Apenas a página escolhida é renderizada. Isso deixa o app mais leve na nuvem.",
        )

        threshold = st.slider(
            "Limiar de alto risco de evasão",
            min_value=0.05,
            max_value=0.80,
            value=float(DEFAULT_EVASION_THRESHOLD),
            step=0.01,
        )

        st.divider()
        st.caption("Versão leve para GitHub + Streamlit Cloud")

    return selected_years, threshold, page


# =========================================================
# MÉTRICAS E ACHADOS
# =========================================================
def render_metrics(df: pd.DataFrame, threshold: float) -> None:
    cols = st.columns(4)

    cols[0].metric("📚 Registros", format_count(len(df)))
    cols[1].metric("⚠️ Evasão Média", f"{df['TAXA_EVASAO'].mean():.2%}")
    cols[2].metric("✅ Conclusão Média", f"{df['TAXA_CONCLUSAO'].mean():.2%}")
    cols[3].metric(
        "🔴 Alto Risco",
        f"{df['ALTO_RISCO_EVASAO'].mean():.2%}",
        help=f"Cursos com evasão acima de {threshold:.0%}",
    )


def render_key_findings(df: pd.DataFrame) -> None:
    st.subheader("🔍 Principais achados")

    findings = []

    if "NU_ANO_CENSO" in df.columns:
        by_year = (
            df.groupby("NU_ANO_CENSO", as_index=False)["TAXA_EVASAO"]
            .mean()
            .sort_values("NU_ANO_CENSO")
        )

        if len(by_year) >= 2:
            start_year = int(by_year.iloc[0]["NU_ANO_CENSO"])
            end_year = int(by_year.iloc[-1]["NU_ANO_CENSO"])
            start_value = float(by_year.iloc[0]["TAXA_EVASAO"])
            end_value = float(by_year.iloc[-1]["TAXA_EVASAO"])
            delta = end_value - start_value
            direction = "aumentou" if delta > 0 else "reduziu"

            findings.append(
                f"A evasão média {direction} {abs(delta):.2%} entre {start_year} e {end_year}."
            )

    if "SG_UF" in df.columns:
        by_uf = (
            df.groupby("SG_UF", as_index=False)["TAXA_EVASAO"]
            .mean()
            .sort_values("TAXA_EVASAO", ascending=False)
        )

        if not by_uf.empty:
            row = by_uf.iloc[0]
            findings.append(
                f"A UF com maior evasão média no recorte atual é {row['SG_UF']} ({row['TAXA_EVASAO']:.2%})."
            )

    course_col = find_first_column(df, ["NO_CURSO", "NO_CURSO_IES"])
    if course_col:
        by_course = (
            df.groupby(course_col, as_index=False)["TAXA_EVASAO"]
            .mean()
            .sort_values("TAXA_EVASAO", ascending=False)
            .head(1)
        )

        if not by_course.empty:
            row = by_course.iloc[0]
            findings.append(
                f"O curso com maior evasão média no recorte atual é {row[course_col]} ({row['TAXA_EVASAO']:.2%})."
            )

    if not findings:
        findings.append("O painel permite observar padrões relevantes de evasão nos anos selecionados.")

    for item in findings:
        st.markdown(f"- {item}")


# =========================================================
# PÁGINA: VISÃO GERAL
# =========================================================
def render_by_year(df: pd.DataFrame) -> None:
    if "NU_ANO_CENSO" not in df.columns:
        return

    st.subheader("📊 Evolução da Evasão por Ano")

    by_year = (
        df.groupby("NU_ANO_CENSO", as_index=False)
        .agg(
            Média=("TAXA_EVASAO", "mean"),
            Mediana=("TAXA_EVASAO", "median"),
            Mínima=("TAXA_EVASAO", "min"),
            Máxima=("TAXA_EVASAO", "max"),
            Cursos=("TAXA_EVASAO", "count"),
        )
        .rename(columns={"NU_ANO_CENSO": "Ano"})
    )

    fig = px.line(
        by_year,
        x="Ano",
        y=["Média", "Mediana"],
        markers=True,
        title="Evolução da evasão média e mediana",
    )
    fig.update_layout(height=420, hovermode="x unified", yaxis_tickformat=".0%")

    plot_chart(fig)
    st.dataframe(by_year, width="stretch", height=240)


def render_overview(df: pd.DataFrame, threshold: float) -> None:
    render_metrics(df, threshold)
    st.divider()
    render_key_findings(df)
    st.divider()
    render_by_year(df)


# =========================================================
# PÁGINA: MAPA POR UF
# =========================================================
def render_uf_page(df: pd.DataFrame) -> None:
    if "SG_UF" not in df.columns:
        st.warning("A coluna SG_UF não está disponível nesta base.")
        return

    st.subheader("🗺️ Mapa de calor simplificado por UF")

    by_uf = (
        df.groupby("SG_UF", as_index=False)
        .agg(
            media_evasao=("TAXA_EVASAO", "mean"),
            mediana_evasao=("TAXA_EVASAO", "median"),
            cursos=("TAXA_EVASAO", "count"),
        )
        .sort_values("media_evasao", ascending=False)
    )

    fig = px.bar(
        by_uf,
        x="SG_UF",
        y="media_evasao",
        color="media_evasao",
        color_continuous_scale="Reds",
        title="Taxa média de evasão por UF",
        labels={
            "SG_UF": "UF",
            "media_evasao": "Taxa média de evasão",
        },
    )
    fig.update_layout(height=430, showlegend=False, yaxis_tickformat=".0%")
    plot_chart(fig)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 🔺 Top 5 UFs com maior evasão")
        st.dataframe(
            by_uf.head(5).rename(
                columns={
                    "SG_UF": "UF",
                    "media_evasao": "Média",
                    "mediana_evasao": "Mediana",
                    "cursos": "Cursos",
                }
            ),
            width="stretch",
            height=220,
        )

    with col2:
        st.markdown("#### 🟢 Top 5 UFs com menor evasão")
        st.dataframe(
            by_uf.tail(5)
            .sort_values("media_evasao")
            .rename(
                columns={
                    "SG_UF": "UF",
                    "media_evasao": "Média",
                    "mediana_evasao": "Mediana",
                    "cursos": "Cursos",
                }
            ),
            width="stretch",
            height=220,
        )

    st.info(
        "Como interpretar: UFs com maior evasão média indicam regiões que merecem atenção. "
        "Compare média, mediana e quantidade de cursos para evitar conclusões precipitadas."
    )


# =========================================================
# PÁGINA: TOP CURSOS
# =========================================================
def render_top_courses(df: pd.DataFrame) -> None:
    course_col = find_first_column(df, ["NO_CURSO", "NO_CURSO_IES"])
    if not course_col:
        st.warning("Nenhuma coluna de nome de curso foi encontrada.")
        return

    required_cols = {"QT_MAT", "QT_EVASAO"}
    if not required_cols.issubset(df.columns):
        st.warning("As colunas QT_MAT e QT_EVASAO são necessárias para o ranking de cursos.")
        return

    st.subheader("🏆 Cursos com maior taxa de evasão")

    top = (
        df.groupby(course_col, as_index=False)
        .agg(
            matriculas=("QT_MAT", "sum"),
            evasoes=("QT_EVASAO", "sum"),
            registros=("TAXA_EVASAO", "count"),
        )
    )

    top["matriculas"] = safe_numeric(top["matriculas"], 0)
    top["evasoes"] = safe_numeric(top["evasoes"], 0)

    denominator = top["matriculas"].replace(0, pd.NA)
    top["taxa_evasao"] = safe_numeric(top["evasoes"] / denominator, 0)

    top = top.sort_values("taxa_evasao", ascending=False).head(20)

    fig = px.bar(
        top.sort_values("taxa_evasao"),
        x="taxa_evasao",
        y=course_col,
        orientation="h",
        color="taxa_evasao",
        color_continuous_scale="Reds",
        title="Top 20 cursos por taxa de evasão",
        labels={
            "taxa_evasao": "Taxa de evasão",
            course_col: "Curso",
        },
    )
    fig.update_layout(height=650, showlegend=False, xaxis_tickformat=".0%")
    plot_chart(fig)

    display_df = top.rename(
        columns={
            course_col: "Curso",
            "matriculas": "Matrículas",
            "evasoes": "Evasões",
            "registros": "Registros",
            "taxa_evasao": "Taxa de evasão",
        }
    )

    st.dataframe(display_df, width="stretch", height=420)


# =========================================================
# PÁGINA: DISTRIBUIÇÃO
# =========================================================
def render_distribution(df: pd.DataFrame) -> None:
    st.subheader("📈 Distribuição por faixas de evasão")

    dist_df = df.copy()

    bins = [0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0]
    labels = [
        "0–10%",
        "10–20%",
        "20–30%",
        "30–40%",
        "40–50%",
        "50–60%",
        "60–70%",
        "70–80%",
        "80–90%",
        "90–100%",
    ]

    dist_df["FAIXA_EVASAO"] = pd.cut(
        dist_df["TAXA_EVASAO"].clip(lower=0, upper=1),
        bins=bins,
        labels=labels,
        include_lowest=True,
    )

    if "NU_ANO_CENSO" in dist_df.columns:
        grouped = (
            dist_df.groupby(["NU_ANO_CENSO", "FAIXA_EVASAO"], observed=False)
            .size()
            .reset_index(name="Quantidade")
        )

        fig = px.bar(
            grouped,
            x="FAIXA_EVASAO",
            y="Quantidade",
            color="NU_ANO_CENSO",
            barmode="group",
            title="Quantidade de cursos por faixa de evasão",
            labels={"FAIXA_EVASAO": "Faixa de evasão"},
        )
    else:
        grouped = (
            dist_df.groupby("FAIXA_EVASAO", observed=False)
            .size()
            .reset_index(name="Quantidade")
        )

        fig = px.bar(
            grouped,
            x="FAIXA_EVASAO",
            y="Quantidade",
            title="Quantidade de cursos por faixa de evasão",
            labels={"FAIXA_EVASAO": "Faixa de evasão"},
        )

    fig.update_layout(height=430)
    plot_chart(fig)

    st.dataframe(grouped, width="stretch", height=300)


# =========================================================
# PÁGINA: DIMENSÕES
# =========================================================
def render_dimension_chart(
    df: pd.DataFrame,
    column: str,
    title: str,
    subtitle: str,
) -> None:
    if column not in df.columns:
        st.info(f"A coluna {column} não está disponível.")
        return

    st.subheader(title)
    st.caption(subtitle)

    if "NU_ANO_CENSO" in df.columns:
        grouped = (
            df.groupby(["NU_ANO_CENSO", column], as_index=False)["TAXA_EVASAO"]
            .mean()
        )

        fig = px.bar(
            grouped,
            x=column,
            y="TAXA_EVASAO",
            color="NU_ANO_CENSO",
            barmode="group",
            title=title,
        )
    else:
        grouped = (
            df.groupby(column, as_index=False)["TAXA_EVASAO"]
            .mean()
            .sort_values("TAXA_EVASAO", ascending=False)
        )

        fig = px.bar(
            grouped,
            x=column,
            y="TAXA_EVASAO",
            color="TAXA_EVASAO",
            color_continuous_scale="Reds",
            title=title,
        )

    fig.update_layout(height=430, yaxis_tickformat=".0%")
    plot_chart(fig)


def render_dimensions(df: pd.DataFrame) -> None:
    st.subheader("🧭 Análises por dimensão")

    options: dict[str, tuple[list[str], str, str]] = {
        "Rede de ensino": (
            ["TP_REDE", "NO_REDE"],
            "🏫 Taxa de evasão por rede de ensino",
            "Comparação entre instituições públicas e privadas.",
        ),
        "Região": (
            ["NO_REGIAO", "SG_REGIAO"],
            "🗺️ Taxa de evasão por região",
            "Comparação por grande região geográfica.",
        ),
        "Organização acadêmica": (
            ["NO_ORGANIZACAO_ACADEMICA", "TP_ORGANIZACAO_ACADEMICA"],
            "🏛️ Taxa de evasão por organização acadêmica",
            "Universidades, centros universitários, faculdades e institutos.",
        ),
        "Grau acadêmico": (
            ["NO_GRAU_ACADEMICO", "TP_GRAU_ACADEMICO"],
            "🎓 Taxa de evasão por grau acadêmico",
            "Comparação entre bacharelado, licenciatura e tecnólogo.",
        ),
    }

    selected = st.selectbox("Selecione a dimensão", list(options.keys()))
    candidates, title, subtitle = options[selected]

    column = find_first_column(df, candidates)
    if not column:
        st.info("Esta dimensão não está disponível na base carregada.")
        return

    render_dimension_chart(df, column, title, subtitle)


# =========================================================
# METODOLOGIA
# =========================================================
def render_methodology() -> None:
    st.subheader("🧭 Metodologia")
    st.markdown(
        """
**Fonte de dados:** Microdados do Censo da Educação Superior — INEP.

**Período planejado:** 2020 a 2024.

**Unidade de análise:** cursos de graduação na modalidade EaD.

**Métrica principal:** taxa de evasão calculada a partir das variáveis de matrícula, conclusão e desvinculação.

**Leitura dos indicadores:**
- A média mostra o comportamento geral dos cursos.
- A mediana reduz o efeito de valores extremos.
- A análise por UF permite observar diferenças territoriais.
- O ranking de cursos ajuda a identificar áreas com maior criticidade.

**Limitação:** esta análise é agregada por curso e instituição. Ela não mede a probabilidade individual de evasão de um aluno específico.
        """
    )

    st.divider()
    st.caption(
        "Autores: Roger Marcio Reis da Silva e equipe · TCC — Ciência de Dados · Univesp · 2026"
    )


# =========================================================
# MAIN
# =========================================================
def main() -> None:
    render_header()
    st.divider()

    selected_years, threshold, page = render_sidebar()

    try:
        df = load_data(selected_years, threshold)
    except Exception as exc:
        st.error("❌ Erro ao carregar os dados.")
        st.exception(exc)
        st.stop()

    if df.empty:
        st.error("❌ Nenhum dado foi carregado.")
        st.info(
            "No ambiente local, coloque os ZIPs em `data/raw/`. "
            "Na nuvem, use uma base leve em `data/processed/evasao_ead.parquet`."
        )
        st.stop()

    st.success(f"✅ Dados carregados com sucesso: {format_count(len(df))} registros")

    if page == "Visão geral":
        render_overview(df, threshold)

    elif page == "Mapa por UF":
        render_uf_page(df)

    elif page == "Top cursos":
        render_top_courses(df)

    elif page == "Distribuição":
        render_distribution(df)

    elif page == "Dimensões":
        render_dimensions(df)

    elif page == "Metodologia":
        render_methodology()


if __name__ == "__main__":
    main()