from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import DEFAULT_EVASION_THRESHOLD, DEFAULT_ZIP_YEARS, RAW_DIR
from src.data import build_dataset, discover_zip_files
from src.features import add_evasion_features, build_binary_target

st.set_page_config(
    page_title="TCC - Evasão EAD",
    page_icon="🎓",
    layout="wide",
)

ASSETS_DIR = ROOT_DIR / "app" / "assets"
SIDEBAR_LOGO_PATH = ASSETS_DIR / "sidebar_logo.png"
HEADER_LOGO_PATH = ASSETS_DIR / "header_logo.png"

MAX_ROWS_FOR_FULL_MODE = 350_000
MAX_ROWS_FOR_TRAINING = 120_000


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


def safe_to_numeric(series: pd.Series, fill_value: float = 0.0) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(fill_value)


# =========================================================
# IDENTIDADE VISUAL
# =========================================================
def render_sidebar_logo() -> None:
    if SIDEBAR_LOGO_PATH.exists():
        st.image(str(SIDEBAR_LOGO_PATH), width=96)
    else:
        st.markdown(
            """
<div style='display:flex; align-items:center; justify-content:center; margin:8px 0 16px 0;'>
  <div style='width:88px; height:88px; border-radius:22px; background:linear-gradient(135deg, #1f5bb8 0%, #1ca26a 100%);
              display:flex; align-items:center; justify-content:center; box-shadow:0 12px 28px rgba(0,0,0,0.18);'>
    <span style='font-size:2rem;'>🎓📈</span>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )


def render_header_logo_block() -> None:
    if HEADER_LOGO_PATH.exists():
        st.image(str(HEADER_LOGO_PATH), width=150)
        return

    st.markdown(
        """
<div style="width:140px; height:140px; min-width:140px; border-radius:28px;
            background:linear-gradient(135deg, #1f5bb8 0%, #1ca26a 100%);
            display:flex; align-items:center; justify-content:center;
            box-shadow:0 20px 45px rgba(0,0,0,0.18);">
  <svg width="84" height="84" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
    <rect x="4" y="5" width="16" height="11" rx="2" fill="#ffffff" opacity="0.16"/>
    <path d="M7 9.5H17" stroke="#ffffff" stroke-width="1.4" stroke-linecap="round"/>
    <path d="M7 12H12" stroke="#ffffff" stroke-width="1.8" stroke-linecap="round"/>
    <path d="M7 14.5H13" stroke="#ffffff" stroke-width="1.8" stroke-linecap="round"/>
    <path d="M7.5 16L10.5 12.5L13.5 15.5L16.5 11.5" stroke="#ffffff" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M5 17.5C5 16.7 5.7 16 6.5 16H17.5C18.3 16 19 16.7 19 17.5V18.8C19 19.6 18.3 20.3 17.5 20.3H6.5C5.7 20.3 5 19.6 5 18.8V17.5Z" fill="#ffffff" opacity="0.10"/>
  </svg>
</div>
""",
        unsafe_allow_html=True,
    )


def render_header() -> None:
    col_logo, col_text = st.columns([1, 6], gap="medium")

    with col_logo:
        render_header_logo_block()

    with col_text:
        st.markdown(
            """
<h1 style="margin:0; font-size:2.4rem; line-height:1.05;">
TCC - Evasão de Alunos no EAD
</h1>
<p style="margin:10px 0 0; color:#4b5563; font-size:1.05rem; max-width:900px;">
Painel analítico para estudo da evasão no ensino superior a distância no Brasil, com série histórica,
mapa por estado, comparativos temáticos e modelagem preditiva opcional sob demanda.
</p>
""",
            unsafe_allow_html=True,
        )


# =========================================================
# DADOS
# =========================================================
@st.cache_data(show_spinner=True)
def load_data(selected_years: list[int], threshold: float) -> pd.DataFrame:
    zip_map = discover_zip_files(root_dir=RAW_DIR, years=DEFAULT_ZIP_YEARS)
    df = build_dataset(selected_years, zip_map)

    if df.empty:
        return df

    if "TAXA_EVASAO" not in df.columns:
        df = add_evasion_features(df)

    if "ALTO_RISCO_EVASAO" not in df.columns:
        df = build_binary_target(df, threshold=threshold)

    return df


def load_br_geojson() -> Any:
    candidates = [
        ASSETS_DIR / "br_states.geojson",
        ROOT_DIR / "data" / "br_states.geojson",
    ]
    for candidate in candidates:
        if candidate.exists():
            try:
                return json.loads(candidate.read_text(encoding="utf-8"))
            except Exception:
                continue
    return None


# =========================================================
# SIDEBAR
# =========================================================
def render_sidebar() -> tuple[list[int], float, str]:
    with st.sidebar:
        render_sidebar_logo()
        st.header("⚙️ Configurações")

        try:
            zip_map = discover_zip_files(root_dir=RAW_DIR, years=DEFAULT_ZIP_YEARS)
        except FileNotFoundError as exc:
            st.error(f"❌ Não foi possível acessar o diretório de dados: {exc}")
            st.stop()

        available_years = sorted(zip_map.keys())
        missing_years = [year for year in DEFAULT_ZIP_YEARS if year not in available_years]

        st.markdown("### 📅 Anos disponíveis")
        st.write(available_years or "Nenhum ano encontrado")

        if missing_years:
            st.markdown("### ⚠️ Anos faltando")
            st.write(missing_years)

        if not available_years:
            st.error("❌ Nenhum arquivo ZIP válido encontrado em data/raw/.")
            st.stop()

        desired_years = [2020, 2021, 2022, 2023, 2024]
        available_default = [y for y in desired_years if y in available_years]

        if 2024 in available_default:
            default = [2024]
        elif available_default:
            default = [available_default[-1]]
        else:
            default = [available_years[-1]]

        selected_years = st.multiselect(
            "Selecione os anos para análise",
            options=available_years,
            default=default,
            help="O app suporta 2020–2024. Para estabilidade, ele abre com o ano mais recente por padrão.",
        )

        if not selected_years:
            st.warning("⚠️ Selecione pelo menos um ano para continuar.")
            st.stop()

        mode = st.radio(
            "Modo de análise",
            ["Leve", "Completo"],
            index=0,
            help="Modo leve é mais estável. Modo completo libera todas as dimensões e pode consumir mais memória.",
        )

        threshold = st.slider(
            "Limiar de alto risco de evasão",
            min_value=0.05,
            max_value=0.80,
            value=float(DEFAULT_EVASION_THRESHOLD),
            step=0.01,
            help="Cursos com evasão igual ou acima deste valor serão classificados como alto risco.",
        )

        st.divider()
        st.caption("Painel final — série histórica 2020–2024")

    return selected_years, threshold, mode


# =========================================================
# KPIS E INSIGHTS
# =========================================================
def render_metrics(df: pd.DataFrame, threshold: float) -> None:
    col1, col2, col3, col4 = st.columns(4, gap="large")

    with col1:
        st.metric("📚 Total de Registros", format_count(len(df)))

    with col2:
        st.metric("⚠️ Taxa Média de Evasão", f"{df['TAXA_EVASAO'].mean():.2%}")

    with col3:
        st.metric("✅ Taxa Média de Conclusão", f"{df['TAXA_CONCLUSAO'].mean():.2%}")

    with col4:
        st.metric(
            "🔴 % Cursos Alto Risco",
            f"{df['ALTO_RISCO_EVASAO'].mean():.2%}",
            help=f"Percentual de cursos com evasão ≥ {threshold:.0%}",
        )


def render_key_findings(df: pd.DataFrame) -> None:
    st.subheader("🔍 Principais achados")

    messages: list[str] = []

    if "NU_ANO_CENSO" in df.columns:
        by_year = (
            df.groupby("NU_ANO_CENSO", as_index=False)["TAXA_EVASAO"]
            .mean()
            .sort_values("NU_ANO_CENSO")
        )

        if len(by_year) >= 2:
            start_year = int(by_year["NU_ANO_CENSO"].iloc[0])
            end_year = int(by_year["NU_ANO_CENSO"].iloc[-1])
            ev_start = float(by_year["TAXA_EVASAO"].iloc[0])
            ev_end = float(by_year["TAXA_EVASAO"].iloc[-1])
            delta = ev_end - ev_start
            direction = "aumentou" if delta > 0 else "reduziu"

            messages.append(
                f"A taxa média de evasão {direction} {abs(delta):.2%} entre {start_year} e {end_year}."
            )

    if "SG_UF" in df.columns:
        by_uf = (
            df.groupby("SG_UF", as_index=False)["TAXA_EVASAO"]
            .mean()
            .sort_values("TAXA_EVASAO", ascending=False)
        )
        if not by_uf.empty:
            worst = by_uf.iloc[0]
            messages.append(
                f"A UF com maior evasão média no recorte atual é {worst['SG_UF']} ({worst['TAXA_EVASAO']:.2%})."
            )

    course_col = find_first_column(df, ["NO_CURSO", "NO_CURSO_IES"])
    if course_col:
        top_course = (
            df.groupby(course_col, as_index=False)["TAXA_EVASAO"]
            .mean()
            .sort_values("TAXA_EVASAO", ascending=False)
            .head(1)
        )
        if not top_course.empty:
            messages.append(
                f"O curso com maior evasão média no recorte atual é {top_course.iloc[0][course_col]} ({top_course.iloc[0]['TAXA_EVASAO']:.2%})."
            )

    if not messages:
        messages.append("A análise já permite identificar padrões consistentes de evasão no período selecionado.")

    st.markdown(
        "<div style='background:#111827; color:#f8fafc; padding:18px; border-radius:18px; margin-bottom:18px;'>"
        "<ul style='margin:0; padding-left:18px;'>"
        + "".join(f"<li>{message}</li>" for message in messages)
        + "</ul></div>",
        unsafe_allow_html=True,
    )


# =========================================================
# VISÃO GERAL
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
        title="Evolução da evasão média e mediana ao longo do tempo",
    )
    fig.update_layout(hovermode="x unified", height=430)

    st.plotly_chart(fig, config={"displayModeBar": False})
    st.dataframe(by_year, width="stretch", height=260)


def render_distribution(df: pd.DataFrame) -> None:
    st.subheader("📈 Distribuição das Taxas de Evasão")

    bins = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    labels = ["0–10%", "10–20%", "20–30%", "30–40%", "40–50%", "50–60%", "60–70%", "70–80%", "80–90%", "90–100%"]

    dist_df = df.copy()
    dist_df["FAIXA_EVASAO"] = pd.cut(
        dist_df["TAXA_EVASAO"].clip(lower=0, upper=1),
        bins=bins,
        labels=labels,
        include_lowest=True,
    )

    grouped = (
        dist_df.groupby(["NU_ANO_CENSO", "FAIXA_EVASAO"], observed=False)
        .size()
        .reset_index(name="QTD")
    )

    fig = px.bar(
        grouped,
        x="FAIXA_EVASAO",
        y="QTD",
        color="NU_ANO_CENSO",
        barmode="group",
        title="Distribuição dos cursos por faixa de evasão",
    )
    fig.update_layout(height=430)

    st.plotly_chart(fig, config={"displayModeBar": False})


def render_top_courses(df: pd.DataFrame) -> None:
    course_col = find_first_column(df, ["NO_CURSO", "NO_CURSO_IES"])
    if not course_col:
        return

    st.subheader("🏆 Cursos com Maior Taxa de Evasão (Top 20)")

    top = (
        df.groupby(course_col, as_index=False)
        .agg(QT_MAT=("QT_MAT", "sum"), QT_EVASAO=("QT_EVASAO", "sum"))
    )

    taxa = top["QT_EVASAO"] / top["QT_MAT"].replace(0, pd.NA)
    top["TAXA_EVASAO"] = pd.to_numeric(taxa, errors="coerce").fillna(0.0)

    top["QT_MAT"] = safe_to_numeric(top["QT_MAT"], 0.0).astype(int)
    top["QT_EVASAO"] = safe_to_numeric(top["QT_EVASAO"], 0.0).astype(int)

    top = (
        top.sort_values("TAXA_EVASAO", ascending=False)
        .head(20)
        .reset_index(drop=True)
    )

    st.dataframe(top, width="stretch", height=430)


def render_by_uf(df: pd.DataFrame) -> None:
    if "SG_UF" not in df.columns:
        return

    st.subheader("🗺️ Top 15 UFs por Taxa Média de Evasão")

    by_uf = (
        df.groupby("SG_UF", as_index=False)["TAXA_EVASAO"]
        .mean()
        .sort_values("TAXA_EVASAO", ascending=False)
        .head(15)
    )

    fig = px.bar(
        by_uf,
        x="SG_UF",
        y="TAXA_EVASAO",
        color="TAXA_EVASAO",
        color_continuous_scale="Reds",
        title="Top 15 UFs por taxa média de evasão",
    )
    fig.update_layout(height=430, showlegend=False)

    st.plotly_chart(fig, config={"displayModeBar": False})


# =========================================================
# MAPA POR UF
# =========================================================
def render_uf_map_fallback(by_uf: pd.DataFrame) -> None:
    st.warning("⚠️ GeoJSON de estados não encontrado localmente. Usando fallback analítico por UF.")

    fig = px.bar(
        by_uf.sort_values("mean_evasion", ascending=True),
        x="mean_evasion",
        y="SG_UF",
        orientation="h",
        color="mean_evasion",
        color_continuous_scale="Inferno",
        labels={"mean_evasion": "Taxa média de evasão", "SG_UF": "UF"},
        hover_data={
            "mean_evasion": ":.2%",
            "median_evasion": ":.2%",
            "courses": True,
            "ies": True,
        },
        title="Heatmap por UF (fallback sem GeoJSON)",
    )
    fig.update_layout(height=540, showlegend=False, xaxis_tickformat=".0%")
    st.plotly_chart(fig, config={"displayModeBar": False})


def render_uf_map_summary(by_uf: pd.DataFrame) -> None:
    top_max = by_uf.head(5)
    top_min = by_uf.tail(5).iloc[::-1]

    st.markdown("#### Resumo por UF")
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("**Top 5 estados com maior evasão**")
        for _, row in top_max.iterrows():
            ies_label = int(row["ies"]) if pd.notna(row["ies"]) else "N/D"
            st.markdown(
                f"- **{row['SG_UF']}**: {row['mean_evasion']:.2%} (mediana {row['median_evasion']:.2%}, {int(row['courses']):,} cursos, {ies_label} IES)"
            )

    with col2:
        st.markdown("**Top 5 estados com menor evasão**")
        for _, row in top_min.iterrows():
            ies_label = int(row["ies"]) if pd.notna(row["ies"]) else "N/D"
            st.markdown(
                f"- **{row['SG_UF']}**: {row['mean_evasion']:.2%} (mediana {row['median_evasion']:.2%}, {int(row['courses']):,} cursos, {ies_label} IES)"
            )

    st.markdown(
        "<div style='background:#111827; color:#f8fafc; padding:14px; border-radius:14px; margin-top:14px;'>"
        "<strong>Como interpretar:</strong> valores mais altos indicam estados com maior risco médio de evasão. "
        "Compare média e mediana para identificar dispersão e use o número de cursos para entender a escala do problema.</div>",
        unsafe_allow_html=True,
    )


def render_uf_map(df: pd.DataFrame) -> None:
    if "SG_UF" not in df.columns:
        return

    st.subheader("🗺️ Mapa de Calor por Estado (UF)")

    by_uf = (
        df.groupby("SG_UF", as_index=False)
        .agg(
            mean_evasion=("TAXA_EVASAO", "mean"),
            median_evasion=("TAXA_EVASAO", "median"),
            courses=("TAXA_EVASAO", "count"),
        )
    )

    ies_col = find_first_column(df, ["NO_IES", "CO_IES"])
    if ies_col:
        ies = (
            df.groupby("SG_UF", as_index=False)[ies_col]
            .nunique()
            .rename(columns={ies_col: "ies"})
        )
        by_uf = by_uf.merge(ies, on="SG_UF", how="left")
    else:
        by_uf["ies"] = pd.NA

    if by_uf.empty:
        st.warning("Nenhum registro por UF encontrado para os anos selecionados.")
        return

    by_uf["mean_evasion"] = safe_to_numeric(by_uf["mean_evasion"], 0.0)
    by_uf["median_evasion"] = safe_to_numeric(by_uf["median_evasion"], 0.0)
    by_uf["courses"] = safe_to_numeric(by_uf["courses"], 0.0).astype(int)
    by_uf["ies"] = safe_to_numeric(by_uf["ies"], 0.0).astype(int)

    by_uf = by_uf.sort_values("mean_evasion", ascending=False).reset_index(drop=True)

    geojson = load_br_geojson()
    map_rendered = False

    if geojson is not None:
        try:
            fig = px.choropleth(
                by_uf,
                geojson=geojson,
                locations="SG_UF",
                color="mean_evasion",
                featureidkey="properties.sigla",
                projection="mercator",
                color_continuous_scale="Inferno",
                labels={"mean_evasion": "Taxa média de evasão"},
                hover_data={
                    "SG_UF": True,
                    "mean_evasion": ":.2%",
                    "median_evasion": ":.2%",
                    "courses": True,
                    "ies": True,
                },
                title="Mapa de evasão média por UF",
            )
            fig.update_geos(fitbounds="locations", visible=False)
            fig.update_layout(height=540, margin={"r": 0, "t": 40, "l": 0, "b": 0})
            st.plotly_chart(fig, config={"displayModeBar": False})
            map_rendered = True
        except Exception:
            map_rendered = False

    if not map_rendered:
        render_uf_map_fallback(by_uf)

    st.markdown("#### Detalhes por UF")
    display_df = by_uf.copy()
    display_df["mean_evasion"] = display_df["mean_evasion"].map("{:.2%}".format)
    display_df["median_evasion"] = display_df["median_evasion"].map("{:.2%}".format)
    display_df["courses"] = display_df["courses"].astype(int)
    display_df["ies"] = display_df["ies"].replace(0, "N/D")

    st.dataframe(display_df, width="stretch", height=320)
    render_uf_map_summary(by_uf)


# =========================================================
# DIMENSÕES ANALÍTICAS
# =========================================================
def _group_bar_chart(
    df: pd.DataFrame,
    column: str,
    title: str,
    subtitle: str,
    label_map: dict[Any, str] | None = None,
) -> None:
    if column not in df.columns or "NU_ANO_CENSO" not in df.columns:
        st.info(f"Não há dados suficientes para {title.lower()}.")
        return

    plot_df = df.copy()
    if label_map:
        plot_df[column] = plot_df[column].map(label_map).fillna(plot_df[column])

    grouped = (
        plot_df.groupby(["NU_ANO_CENSO", column], as_index=False)["TAXA_EVASAO"]
        .mean()
    )

    st.subheader(title)
    st.caption(subtitle)

    fig = px.bar(
        grouped,
        x=column,
        y="TAXA_EVASAO",
        color="NU_ANO_CENSO",
        barmode="group",
        title=title,
    )
    fig.update_layout(height=430, yaxis_tickformat=".0%")
    st.plotly_chart(fig, config={"displayModeBar": False})


def render_network(df: pd.DataFrame) -> None:
    col = find_first_column(df, ["TP_REDE", "NO_REDE"])
    if not col:
        st.info("Não há coluna de rede de ensino disponível.")
        return

    label_map = {
        "1": "Pública",
        "2": "Privada",
        1: "Pública",
        2: "Privada",
    }
    _group_bar_chart(
        df,
        col,
        "🏫 Taxa de Evasão por Rede de Ensino",
        "Comparativo entre instituições públicas e privadas.",
        label_map=label_map if col == "TP_REDE" else None,
    )


def render_region(df: pd.DataFrame) -> None:
    col = find_first_column(df, ["NO_REGIAO", "SG_REGIAO"])
    if not col:
        st.info("Não há coluna de região disponível.")
        return

    _group_bar_chart(
        df,
        col,
        "🗺️ Taxa de Evasão por Região do Brasil",
        "Média da taxa de evasão por grande região geográfica.",
    )


def render_organization(df: pd.DataFrame) -> None:
    col = find_first_column(df, ["NO_ORGANIZACAO_ACADEMICA", "TP_ORGANIZACAO_ACADEMICA"])
    if not col:
        st.info("Não há coluna de organização acadêmica disponível.")
        return

    _group_bar_chart(
        df,
        col,
        "🏛️ Taxa de Evasão por Tipo de Organização Acadêmica",
        "Universidades, centros universitários, faculdades e institutos federais.",
    )


def render_degree(df: pd.DataFrame) -> None:
    col = find_first_column(df, ["NO_GRAU_ACADEMICO", "TP_GRAU_ACADEMICO"])
    if not col:
        st.info("Não há coluna de grau acadêmico disponível.")
        return

    _group_bar_chart(
        df,
        col,
        "🎓 Taxa de Evasão por Grau Acadêmico",
        "Comparativo entre bacharelado, licenciatura e tecnólogo.",
    )


def render_financial_support(df: pd.DataFrame) -> None:
    if "NU_ANO_CENSO" not in df.columns:
        return

    st.subheader("💰 Taxa de Evasão por Apoio Financeiro")

    possible_cols = [c for c in ["IN_FINANCIAMENTO_ESTUDANTIL", "IN_PROUNI"] if c in df.columns]
    if not possible_cols:
        st.info("Não há colunas suficientes de apoio financeiro nesta base.")
        return

    frames = []
    for col in possible_cols:
        label = "FIES" if "FINANCIAMENTO" in col else "ProUni"
        tmp = df.copy()
        tmp["Programa"] = label
        tmp["Situação"] = tmp[col].apply(lambda x: "Com apoio" if str(x) in {"1", "1.0"} else "Sem apoio")
        grouped = (
            tmp.groupby(["NU_ANO_CENSO", "Programa", "Situação"], as_index=False)["TAXA_EVASAO"]
            .mean()
        )
        frames.append(grouped)

    plot_df = pd.concat(frames, ignore_index=True)

    fig = px.bar(
        plot_df,
        x="Programa",
        y="TAXA_EVASAO",
        color="Situação",
        barmode="group",
        facet_col="NU_ANO_CENSO",
        title="Taxa de evasão por apoio financeiro (FIES / ProUni)",
    )
    fig.update_layout(height=460, yaxis_tickformat=".0%")
    st.plotly_chart(fig, config={"displayModeBar": False})


# =========================================================
# MODELAGEM
# =========================================================
def select_training_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    ignore_columns = {"ALTO_RISCO_EVASAO", "TAXA_EVASAO"}
    feature_columns = [col for col in df.columns if col not in ignore_columns]
    return df[feature_columns].copy(), df["ALTO_RISCO_EVASAO"].copy()


def import_training_dependencies() -> tuple[Any, ...]:
    try:
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import classification_report
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
    except ImportError as exc:
        raise RuntimeError(
            "Scikit-learn não está instalado. Instale com `pip install scikit-learn`."
        ) from exc

    return (
        ColumnTransformer,
        SimpleImputer,
        StandardScaler,
        OneHotEncoder,
        LogisticRegression,
        RandomForestClassifier,
        train_test_split,
        classification_report,
        Pipeline,
    )


def build_training_pipeline(X: pd.DataFrame) -> Any:
    (
        ColumnTransformer,
        SimpleImputer,
        StandardScaler,
        OneHotEncoder,
        _,
        _,
        _,
        _,
        Pipeline,
    ) = import_training_dependencies()

    numeric_columns = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = [col for col in X.columns if col not in numeric_columns]

    numeric_transformer = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        [
            ("num", numeric_transformer, numeric_columns),
            ("cat", categorical_transformer, categorical_columns),
        ]
    )


def train_models(df: pd.DataFrame) -> list[dict[str, Any]]:
    (
        _,
        _,
        _,
        _,
        LogisticRegression,
        RandomForestClassifier,
        train_test_split,
        classification_report,
        Pipeline,
    ) = import_training_dependencies()

    X, y = select_training_data(df)
    if X.empty:
        raise ValueError("Nenhuma coluna de recurso disponível para treino.")

    if y.nunique() < 2:
        raise ValueError("É necessário pelo menos duas classes diferentes no alvo.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_training_pipeline(X)

    models = {
        "Regressão Logística": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced",
        ),
    }

    results: list[dict[str, Any]] = []
    for model_name, estimator in models.items():
        pipeline = Pipeline(
            [
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        report = classification_report(y_test, predictions, output_dict=True, zero_division=0)

        results.append(
            {
                "model_name": model_name,
                "accuracy": report.get("accuracy", 0.0),
                "precision": report.get("1", {}).get("precision", 0.0),
                "recall": report.get("1", {}).get("recall", 0.0),
                "f1_score": report.get("1", {}).get("f1-score", 0.0),
                "report": report,
            }
        )

    return results


def render_training_section(df: pd.DataFrame) -> None:
    st.subheader("🤖 Modelagem Preditiva (opcional)")
    st.warning("O treino pode ser pesado. Use uma amostra reduzida para testes rápidos.")

    max_sample = len(df)
    min_sample = 1 if len(df) < 1000 else 1000
    default_sample = min(len(df), 20_000)

    sample_size = st.slider(
        "Amostra de registros para treino",
        min_value=min_sample,
        max_value=max_sample,
        value=default_sample,
        step=1000 if max_sample >= 1000 else 1,
        help="Diminuir a amostra reduz o tempo de treino.",
    )

    if st.button("Treinar modelos"):
        df_sample = df.sample(n=sample_size, random_state=42) if sample_size < len(df) else df.copy()

        with st.spinner("Treinando modelos..."):
            try:
                results = train_models(df_sample)
            except Exception as exc:
                st.error("❌ Falha ao treinar modelos. O app continua funcional.")
                st.exception(exc)
                return

        st.success("✅ Treino concluído")
        for result in results:
            st.markdown(f"### {result['model_name']}")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Acurácia", f"{result['accuracy']:.2%}")
            c2.metric("Precisão", f"{result['precision']:.2%}")
            c3.metric("Recall", f"{result['recall']:.2%}")
            c4.metric("F1 Score", f"{result['f1_score']:.2%}")


# =========================================================
# METODOLOGIA E RODAPÉ
# =========================================================
def render_how_to_read() -> None:
    st.subheader("📘 Como interpretar")
    st.markdown(
        "- **Taxa média de evasão** mostra o comportamento médio dos cursos no recorte escolhido.\n"
        "- **Mediana** reduz o impacto de valores extremos.\n"
        "- **Mapa por UF** destaca desigualdades territoriais.\n"
        "- **Top cursos** mostra áreas com maior criticidade.\n"
        "- **Modelagem preditiva** é opcional e só roda quando você clicar no botão."
    )


def render_methodology() -> None:
    st.markdown("---")
    st.subheader("🧭 Metodologia")
    st.markdown(
        """
**Fonte de dados:** Microdados do Censo da Educação Superior (INEP), anos de 2020 a 2024.

**Unidade de análise:** cursos da modalidade EaD.

**Métrica central:** taxa de evasão calculada a partir das variáveis de situação de matrícula.

**Objetivo:** identificar padrões temporais, territoriais e institucionais de evasão, além de permitir uma modelagem preditiva exploratória.

**Importante:** este painel é orientado à análise agregada e não substitui investigação causal.
        """
    )


def render_footer() -> None:
    st.markdown("---")
    st.caption(
        "Autores: Roger Marcio Reis da Silva e equipe · Trabalho de Conclusão de Curso — Ciência de Dados · Univesp · 2026"
    )
    st.caption("Fonte: Microdados do Censo da Educação Superior — INEP (2020, 2021, 2022, 2023 e 2024)")


# =========================================================
# MAIN
# =========================================================
def main() -> None:
    render_header()
    selected_years, threshold, mode = render_sidebar()

    try:
        df = load_data(selected_years, threshold)
    except Exception as exc:
        st.error(f"❌ Erro ao carregar ou processar os dados: {exc}")
        st.stop()

    if df.empty:
        st.error("❌ Nenhum dado foi carregado. Verifique os arquivos ZIP em data/raw/.")
        st.stop()

    if mode == "Completo" and len(df) > MAX_ROWS_FOR_FULL_MODE:
        st.warning(
            f"⚠️ O modo completo com {format_count(len(df))} registros pode travar o app. "
            "Use menos anos ou volte para o modo leve."
        )

    st.success("✅ Dados carregados com sucesso")
    st.divider()

    render_metrics(df, threshold)
    st.divider()
    render_key_findings(df)
    st.divider()

    if mode == "Leve":
        render_by_year(df)
        st.divider()
        render_by_uf(df)
        st.divider()
        render_top_courses(df)
        st.divider()
        render_how_to_read()
    else:
        tabs = st.tabs(
            [
                "📊 Visão geral",
                "🗺️ Mapa por UF",
                "🏫 Rede",
                "🗺️ Região",
                "🏛️ Organização",
                "🎓 Grau",
                "💰 Apoio",
                "📈 Distribuição",
                "🏆 Top cursos",
            ]
        )

        with tabs[0]:
            render_by_year(df)
            st.divider()
            render_by_uf(df)
            st.divider()
            render_how_to_read()

        with tabs[1]:
            render_uf_map(df)

        with tabs[2]:
            render_network(df)

        with tabs[3]:
            render_region(df)

        with tabs[4]:
            render_organization(df)

        with tabs[5]:
            render_degree(df)

        with tabs[6]:
            render_financial_support(df)

        with tabs[7]:
            render_distribution(df)

        with tabs[8]:
            render_top_courses(df)

    st.divider()

    if len(df) <= MAX_ROWS_FOR_TRAINING:
        render_training_section(df)
    else:
        st.subheader("🤖 Modelagem Preditiva (opcional)")
        st.info(
            "Modelagem temporariamente ocultada porque o volume atual de dados está alto. "
            "Selecione menos anos para liberar o treino com segurança."
        )

    render_methodology()
    render_footer()


if __name__ == "__main__":
    main()