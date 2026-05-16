# AGENTS.md

## Objetivo do projeto
Este projeto implementa uma aplicação Streamlit para análise exploratória, modelagem preditiva e explicabilidade sobre evasão no ensino superior EaD no Brasil, com base nos microdados do Censo da Educação Superior do INEP.

## Escopo atual
- Fonte principal: microdados INEP 2023 e 2024
- Unidade analítica: curso por polo
- Modalidade: EaD
- Stack principal:
  - Python
  - Streamlit
  - Pandas
  - Plotly
  - Scikit-learn
  - PyArrow
- Possível expansão:
  - XGBoost
  - SHAP

## Regras obrigatórias
- Sempre usar `pathlib` para caminhos
- Nunca usar caminhos absolutos
- Garantir compatibilidade com Linux e Windows
- Não quebrar o app existente
- Fazer mudanças pequenas e seguras por etapa
- Antes de alterar arquivos, listar exatamente quais arquivos serão modificados
- Sempre preferir código claro, modular e explicável
- Manter separação entre:
  - leitura de dados
  - transformação
  - feature engineering
  - treinamento
  - avaliação
  - interface Streamlit

## Regras para edição
- Mostrar arquivos completos alterados, não apenas diffs parciais
- Não remover funcionalidades existentes sem justificar
- Não criar dependências desnecessárias
- Se houver risco de quebra, propor primeiro e editar depois
- Validar sempre com testes ou instruções objetivas de teste

## Convenções do projeto
- `src/config.py`: constantes e diretórios
- `src/extract.py`: leitura dos ZIPs e descoberta de CSVs
- `src/transform.py`: normalização e filtro EAD
- `src/features.py`: cálculo de taxas e target
- `src/data.py`: pipeline orquestrador da base
- `src/train.py`: treino de modelos
- `src/evaluate.py`: métricas e relatórios
- `app/app.py`: dashboard principal

## Prioridades técnicas
1. Robustez da leitura dos microdados
2. Clareza arquitetural
3. Mensagens de erro úteis
4. Performance aceitável no Streamlit
5. Portabilidade entre sistemas
6. Boa experiência visual para apresentação do TCC

## Como responder neste projeto
Ao receber uma solicitação:
1. Resuma rapidamente o que será feito
2. Liste os arquivos que serão alterados
3. Implemente em etapas pequenas
4. Mostre como testar
5. Preserve compatibilidade multi-plataforma
