# Tech Challenge — Fase 2

Projeto acadêmico de classificação binária para estimar a probabilidade de uma sessão de navegação em um e-commerce resultar em compra.

## Status

Etapa inicial: definição do problema, análise exploratória e planejamento da organização do código. A estrutura abaixo é proposta; os módulos serão implementados conforme o projeto avançar.

## Dataset

**Online Shoppers Purchasing Intention Dataset**, obtido via Kaggle. A versão utilizada é a 1, baixado em 07 de novembro de 2026.

- 12.330 sessões de navegação.
- Target: `Revenue`.
- Classe positiva (`1`): sessão com compra — 1.908 sessões (15,47%).
- Classe negativa (`0`): sessão sem compra — 10.422 sessões (84,53%).

O nome `Revenue` representa um indicador de compra, não o valor monetário da transação. Coloque o CSV em `data/raw/online_shoppers_intention.csv`, preservando o arquivo original.

## Avaliação

A métrica principal será **Average Precision (AP)**, calculada a partir das probabilidades da classe positiva. Precision, recall, F1, ROC-AUC, acurácia e matriz de confusão serão avaliações complementares.

Um classificador que sempre prevê ausência de compra alcança 84,53% de acurácia nesta base, o que limita seu uso como critério principal. A prevalência da classe positiva é uma referência para interpretar a AP.

O limiar inicial será 0,50. Ajustes de limiar e seleção de modelos devem utilizar somente treinamento e validação. O teste será reservado para a avaliação final. O protocolo inicial prevê separação estratificada e semente 42, sujeito à revisão após verificar duplicatas e a viabilidade de avaliação temporal.

## Limitações iniciais

Os atributos descrevem informações acumuladas na sessão. O dataset não demonstra, por si só, a capacidade de prever compras no início ou durante uma visita. Uma aplicação em tempo real exigiria atributos disponíveis até o instante da previsão.

`PageValues` será excluída inicialmente até esclarecer sua origem e disponibilidade temporal. Essa precaução não constitui confirmação de vazamento de dados.

## Ambiente

Ambiente planejado: Python 3.12, gerenciado com `uv`. Recrie o ambiente com:

```bash
uv sync --locked
```

No editor, selecione o kernel correspondente ao Python de `.venv`. O registro de um kernel com nome próprio é opcional:

```bash
uv run python -m ipykernel install --user --name tech-challenge-fase2 --display-name "Python — Tech Challenge Fase 2"
```

## Organização proposta

| Caminho | Finalidade |
|---|---|
| `notebooks/01_eda.ipynb` | Problema, target, qualidade dos dados, EDA e métricas |
| `notebooks/02_baseline.ipynb` | Modelo de referência e avaliação inicial |
| `notebooks/03_experimentos.ipynb` | Comparação e seleção de modelos em validação |
| `src/` | Implementação reutilizável do fluxo de dados e modelagem |
| `data/raw/` | Dataset original |
| `data/processed/` | Dados derivados e partições |
| `models/` | Pipeline treinado e metadados |
| `results/` | Métricas, tabelas e figuras selecionadas |
| `tests/` | Testes de validações e comportamentos relevantes |
| `docs/arquitetura.md` | Responsabilidades dos módulos |
| `docs/decisoes.md` | Decisões, justificativas e pendências |

Execute o EDA antes do baseline e dos experimentos. Transformações que aprendem parâmetros devem ser ajustadas somente no treinamento, dentro de um pipeline e de cada fold de validação.