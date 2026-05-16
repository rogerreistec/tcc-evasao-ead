# TCC - Evasão de Alunos no EAD

Projeto inicial em **Python + Streamlit + Pandas** para análise de evasão no ensino superior EAD a partir dos microdados do Censo da Educação Superior.

## Stack principal

- Python
- Pandas
- Streamlit
- Scikit-learn
- Plotly
- PyArrow

## Estrutura

```text
tcc-evasao-ead/
├── app/
│   ├── app.py
│   ├── pages/
│   └── components/
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── notebooks/
├── src/
│   ├── extract.py
│   ├── transform.py
│   ├── features.py
│   ├── train.py
│   └── evaluate.py
├── models/
├── tests/
├── requirements.txt
├── .gitignore
└── README.md
```

## Objetivo inicial

A versão 1 do projeto trabalha com análise **agregada por curso/ano/modalidade**, usando como sinal inicial de evasão:

- `QT_SIT_TRANCADA`
- `QT_SIT_DESVINCULADO`

Taxa inicial:

```python
taxa_evasao = (QT_SIT_TRANCADA + QT_SIT_DESVINCULADO) / QT_MAT
```

## Como rodar no VS Code

### 1) Criar ambiente virtual
No terminal:

```bash
python -m venv .venv
```

### 2) Ativar ambiente virtual
Linux/macOS:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3) Instalar dependências

```bash
pip install -r requirements.txt
```

### 4) Rodar app

```bash
streamlit run app/app.py
```

## Fluxo recomendado

1. Colocar os ZIPs do INEP em `data/raw/`
2. Rodar as funções de exploração e transformação
3. Salvar a base tratada em `data/processed/`
4. Abrir o dashboard Streamlit
5. Treinar modelos de classificação

## GitHub

### Inicializar repositório

```bash
git init
git add .
git commit -m "chore: estrutura inicial do TCC"
```

### Conectar ao GitHub

```bash
git branch -M main
git remote add origin <URL_DO_SEU_REPOSITORIO>
git push -u origin main
```

## Próximos passos

- conectar leitura real dos ZIPs do Censo
- validar dicionário de dados
- padronizar variáveis por ano
- criar target de evasão
- comparar Regressão Logística e Random Forest
- adicionar interpretabilidade na fase 2

