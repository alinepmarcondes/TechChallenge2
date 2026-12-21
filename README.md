# Tech Challenge — Fase 2

O projeto investiga se os dados de navegação de uma sessão de e-commerce permitem estimar a probabilidade de compra. A análise compara regressão logística e Random Forest nas mesmas partições de dados.

O **Random Forest** obteve a maior Average Precision (AP) na validação cruzada, com média de **0,3728**. No [teste final](#avaliação-final), a AP foi de **0,3810**. Com o limiar de 0,50, o modelo identificou 22 das 381 compras.

O DVC versiona os dados e organiza o pipeline, o MLflow registra os experimentos e o modelo escolhido, e o Docker Compose permite reproduzir o ambiente.

## Vídeo da entrega

[**Assistir à demonstração do projeto no Google Drive**](https://drive.google.com/file/d/1IUn6hYkq4yfITDyX3lgdec7Yq7YU6I6x/view?usp=sharing)

Apresentação de aproximadamente 4min25s, organizada pelo método STAR, com o contexto do problema, as decisões de implementação, a demonstração do pipeline e os resultados obtidos.

## Sumário

- [Vídeo da entrega](#vídeo-da-entrega)
- [Como reproduzir o projeto](#como-reproduzir-o-projeto)
- [Dados](#dados)
- [Protocolo de avaliação](#protocolo-de-avaliação)
- [Organização e responsabilidades](#organização-e-responsabilidades)
- [Ambiente de desenvolvimento local](#ambiente-de-desenvolvimento-local)
- [DVC e armazenamento S3](#dvc-e-armazenamento-s3)
- [MLflow Tracking e Model Registry](#mlflow-tracking-e-model-registry)
- [Avaliação final](#avaliação-final)
- [Docker](#docker)
- [Testes e qualidade](#testes-e-qualidade)
- [Versionamento e decisões técnicas](#versionamento-e-decisões-técnicas)
- [Limitações](#limitações)

## Como reproduzir o projeto

A execução requer Git, Bash, Docker em execução, Docker Compose v2 ou superior, acesso à internet e a porta 15000 livre.

Clone o repositório e entre na pasta do projeto:

```bash
git clone https://github.com/alinepmarcondes/TechChallenge2.git
cd TechChallenge2
```

Os comandos de reprodução abaixo são alternativas e devem ser executados na raiz do repositório.

**Para treinar e comparar os modelos:**

```bash
bash scripts/reproduzir_projeto.sh
```

**Para incluir a avaliação no conjunto de teste:**

```bash
bash scripts/reproduzir_projeto.sh --avaliar-final
```

As duas opções executam Python, uv, DVC e MLflow nos containers. A reprodução dispensa contas na AWS e no Kaggle. A primeira execução pode levar alguns minutos para baixar as imagens e as dependências.

### Etapas da execução

1. O script prepara uma pasta temporária com o código e os metadados do DVC, sem o remoto S3, os resultados do clone ou o cache local.
2. O container baixa o [ZIP público da UCI](https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip) e verifica o SHA-256 do CSV antes de gravá-lo. Se o conteúdo mudar, a execução para antes do treinamento.
3. O DVC prepara as partições, treina o modelo e repete o pipeline para verificar o uso do cache.
4. O script compara os dois modelos nos mesmos folds, registra o vencedor no MLflow e recria o servidor. Em seguida, recupera o modelo pelo alias `champion`, faz cinco previsões e executa os testes automatizados.
5. Com `--avaliar-final`, o script também aplica o modelo selecionado ao conjunto de teste e salva as métricas em `results/avaliacao_final.json`.

### Como conferir o resultado

Os resultados ficam disponíveis no [MLflow](http://127.0.0.1:15000), em **Experiments → online-shoppers**. Cada execução do script gera um treino pelo DVC e dois treinos para a comparação. A opção `--avaliar-final` acrescenta a execução `avaliacao_final`. Em **Models → online-shoppers-purchase**, o alias `champion` identifica a versão selecionada.

O terminal mostra o caminho da pasta temporária onde ficam os resultados. Os seguintes arquivos do repositório contêm os resultados de referência:

- [Comparação dos modelos](results/comparacao/comparacao.csv)
- [Registro do modelo escolhido](results/registro_modelo.json)
- [Métricas do teste final](results/avaliacao_final.json)

O script preserva os arquivos do repositório. O volume `aline-avaliador_mlflow_data` mantém o histórico do MLflow entre execuções. Cada novo registro cria uma versão do modelo.

O comando abaixo interrompe o servidor e mantém o histórico:

```bash
docker compose -p aline-avaliador stop mlflow
```

### Origem dos dados e reprodutibilidade

O projeto utiliza o download público da UCI porque o bucket S3 do AWS Academy é privado e as credenciais do laboratório expiram. O CSV da UCI é idêntico ao utilizado no desenvolvimento. O script confere o SHA-256 antes do treino e interrompe a execução se o arquivo for diferente.

A validação do fluxo com `--avaliar-final` ocorreu em um clone limpo, sem credenciais AWS, dados locais, cache do DVC ou histórico do MLflow. Os 64 testes passaram. As partições, o modelo Random Forest e o relatório final foram idênticos aos da execução de referência no Docker. As métricas de cada fold também coincidiram para os dois modelos.

## Dados

O estudo utiliza a versão 1 do **Online Shoppers Purchasing Intention Dataset**, obtida pelo Kaggle em 7 de novembro de 2026. O CSV da [versão 1 publicada por Akash Patel](https://www.kaggle.com/datasets/imakash3011/online-shoppers-purchasing-intention-dataset/versions/1) e o da [UCI](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) têm o mesmo SHA-256 do arquivo usado no projeto.

**Referência bibliográfica** — Sakar, C. e Kastro, Y. (2018). [Online Shoppers Purchasing Intention Dataset](https://doi.org/10.24432/C5F88Q). UCI Machine Learning Repository. [Licença CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Cada linha representa uma sessão. A variável-alvo `Revenue` indica se houve compra (1) ou não (0).

| Classe | Significado | Sessões | Proporção |
|---|---|---:|---:|
| 0 | Sem compra | 10.422 | 84,53% |
| 1 | Com compra | 1.908 | 15,47% |
| Total | Sessões | 12.330 | 100% |

O pipeline espera o CSV neste caminho:

```text
data/raw/online_shoppers_intention.csv
```

SHA-256 do CSV usado no projeto:

```text
b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9
```

Para conferir uma cópia do arquivo no Linux:

```bash
sha256sum data/raw/online_shoppers_intention.csv
```

### Análise exploratória

A análise exploratória identificou 76 grupos de sessões com os mesmos valores nos atributos selecionados. Dentro de cada grupo, todas as sessões tiveram o mesmo desfecho de compra. Os atributos selecionados não apresentaram valores ausentes ou inválidos.

A divisão preservou todas as sessões e manteve os perfis idênticos na mesma partição. Essa regra se aplica tanto à separação entre desenvolvimento e teste quanto à validação cruzada.

### Atributos e pré-processamento

| Grupo | Colunas |
|---|---|
| Numéricas | Administrative, Administrative_Duration, Informational, Informational_Duration, ProductRelated, ProductRelated_Duration, BounceRates, ExitRates, SpecialDay |
| Categóricas | Month, OperatingSystems, Browser, Region, TrafficType, VisitorType |
| Booleana | Weekend |
| Target | Revenue |
| Excluída inicialmente | PageValues |

Os códigos numéricos de navegador, região, sistema operacional e tráfego são tratados como categorias.

O pré-processador do Scikit-Learn aplica imputação, escala das numéricas, codificação das categóricas e conversão booleana. Ele integra o Pipeline do estimador e é ajustado somente nos dados de treino de cada fold.

A variável `PageValues` ficou fora dos dois modelos devido à incerteza sobre sua disponibilidade no momento da previsão. Essa escolha reduz o risco de usar informações posteriores à compra.

## Protocolo de avaliação

Como apenas 15,47% das sessões terminaram em compra, um classificador que sempre previsse ausência de compra teria 84,53% de acurácia. Por isso, o estudo utiliza a **Average Precision (AP)** para comparar a capacidade dos modelos de colocar as sessões com compra entre as de maior probabilidade prevista. No conjunto de desenvolvimento, uma pontuação constante resulta em AP de aproximadamente 0,1548.

| Partição | Sessões | Compras |
|---|---:|---:|
| Desenvolvimento | 9.864 | 1.527 |
| Teste final | 2.466 | 381 |

O conjunto de teste final reúne cerca de 20% das sessões. Como a base contém perfis repetidos, o código usa a primeira divisão do `StratifiedGroupKFold` com cinco folds e semente 42. Para bases sem repetições, utiliza `train_test_split` com estratificação.

A comparação dos dois candidatos utiliza os mesmos cinco folds do conjunto de desenvolvimento. O MLflow registra os hashes do dataset e dos índices de cada divisão. O limiar de 0,50 foi definido antes da avaliação no conjunto de teste.

### Resultados e escolha

| Modelo | AP média em validação | Desvio padrão |
|---|---:|---:|
| Regressão logística | 0,3198 | 0,0193 |
| Random Forest | **0,3728** | 0,0264 |

O Random Forest foi selecionado por apresentar a maior AP média. O ganho sobre a regressão logística foi de 0,0531 ponto de AP (16,6%), com maior variação entre os folds.

Configurações iniciais utilizadas:

- Regressão logística com C=1, max_iter=1000 e random_state=42.
- Random Forest com 200 árvores, min_samples_leaf=2, n_jobs=1 e random_state=42.

O Random Forest foi registrado no MLflow como `online-shoppers-purchase`. A primeira versão recebeu o alias `champion`.

O estágio `train` do DVC usa `train.modelo` de `params.yaml`, atualmente definido como `random_forest`. Alterar o alias no Registry não atualiza esse parâmetro automaticamente.

## Organização e responsabilidades

| Caminho | Responsabilidade |
|---|---|
| notebooks/01_eda.ipynb | Exploração, diagnóstico e justificativas metodológicas |
| src/contracts.py | Tipos de partições, folds, métricas e referências de execução |
| src/data_loader.py | Leitura do CSV |
| src/data_validation.py | Contrato dos dados e conversão binária |
| src/preprocessing.py | Construção das transformações do Scikit-Learn |
| src/dataset_split.py | Divisão reproduzível e agrupamento de perfis idênticos |
| src/prepare_data.py | Preparação e persistência das partições |
| src/model_trainer.py | Estimadores e métricas de classificação |
| src/evaluate_final.py | Verificação do modelo congelado e avaliação no teste reservado |
| src/train.py | Validação cruzada, treinamento e persistência |
| src/main.py | CLI integrada a partir do CSV original |
| src/tracking.py | Parâmetros, métricas, artefatos e modelo no MLflow |
| src/compare_models.py | Comparação dos candidatos nos mesmos folds |
| src/register_model.py | Seleção pela AP média e registro com alias |
| tests/ | Testes dos módulos e da integração |
| scripts/reproduzir_projeto.sh | Entrada para avaliação com dados públicos |
| scripts/baixar_dataset.py | Download da UCI e verificação SHA-256 |
| scripts/validar_integracao.sh | Pipeline Docker, DVC, MLflow e testes |
| scripts/validar_docker.sh | Build, treinamento em container e verificação de persistência |
| dvc.yaml e dvc.lock | Definição e estado versionado do pipeline |
| params.yaml | Escolha do algoritmo no estágio de treinamento |
| data/raw/ e data/processed/ | CSV original e partições |
| models/ e results/ | Modelos, relatórios e comparação |
| mlflow-data/ | Banco e artefatos do servidor MLflow local |

## Ambiente de desenvolvimento local

Pré-requisitos:

- Git e uv instalados.
- Python 3.12, conforme o ambiente do projeto.
- Docker disponível para a execução em container.
- Credenciais válidas da conta AWS do laboratório para acessar o remoto S3.

A instalação das dependências é feita na raiz do repositório:

```bash
uv sync --locked
```

O `uv.lock` fixa as versões das dependências de execução e desenvolvimento.

Para registrar o kernel opcional dos notebooks:

```bash
uv run python -m ipykernel install --user   --name tech-challenge-fase2   --display-name "Python — Tech Challenge Fase 2"
```

### Configuração

As variáveis do tracking são:

```dotenv
MLFLOW_TRACKING_URI=http://127.0.0.1:5000
MLFLOW_EXPERIMENT_NAME=online-shoppers
```

O módulo de tracking lê essas variáveis do processo e usa os valores acima como padrão. Para configurar explicitamente o terminal:

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
export MLFLOW_EXPERIMENT_NAME=online-shoppers
```

O arquivo `.env.example` mostra as variáveis disponíveis. O código lê o ambiente do processo, por isso é preciso exportar as variáveis no terminal ou usar um carregador de `.env`.

As credenciais da AWS devem permanecer fora do repositório e da imagem Docker.

## DVC e armazenamento S3

O remoto padrão storage utiliza:

```text
s3://aline-techchallenge-fase2-dvc-2026/tech-challenge-fase2
```

A região configurada é us-east-1. O exemplo usa o perfil isolado `aline-academy`.

### Autenticação e recuperação

Com a sessão do Learner Lab ativa, as credenciais ficam disponíveis em **AWS Details → AWS CLI → Show**. O arquivo `~/.aws/credentials-aline` segue este formato:

```ini
[aline-academy]
aws_access_key_id=VALOR_DO_LABORATORIO
aws_secret_access_key=VALOR_DO_LABORATORIO
aws_session_token=VALOR_DO_LABORATORIO
```

O perfil separado preserva as demais configurações locais. As credenciais são temporárias e precisam ser atualizadas quando expirarem ou forem substituídas.

Em um clone novo:

```bash
uv sync --locked
export AWS_SHARED_CREDENTIALS_FILE="$HOME/.aws/credentials-aline"
export AWS_CONFIG_FILE="$HOME/.aws/config-aline"
uv run dvc remote modify --local storage profile aline-academy
uv run dvc pull
```

O .dvc/config versionado contém o endereço do remoto. O .dvc/config.local contém a seleção do perfil local e permanece fora do Git.

A recuperação do snapshot final foi validada em um clone limpo, sem cache local: `uv run --locked dvc pull` recuperou os seis artefatos declarados no `dvc.lock`, e `uv run --locked dvc status` confirmou que os dados e pipelines estão atualizados.

As [instruções de reprodução](#como-reproduzir-o-projeto) permitem executar o projeto sem acesso ao bucket.

### Estágios

| Estágio | Entradas principais | Saídas |
|---|---|---|
| preprocess | CSV original, validação e lógica de split | desenvolvimento.joblib, teste.joblib e split.json em data/processed/ |
| train | Desenvolvimento, metadados do split, algoritmo e código | baseline.joblib e metricas.json em models/dvc/ |

As partições preservam os atributos originais, o target, os tipos e os índices. split.json registra o hash do CSV, a semente, os atributos, as posições e as contagens das partições.

### Executar e enviar

O estágio `train` com tracking requer o servidor MLflow ativo, conforme descrito na próxima seção.

```bash
uv run dvc repro
uv run dvc dag
uv run dvc status
```

Quando as entradas permanecem iguais, o DVC pode reutilizar as saídas do cache. O MLflow só cria uma nova execução quando há treinamento.

Para executar novamente o treinamento e gerar uma nova run:

```bash
uv run dvc repro --force --no-run-cache train
```

Para refazer todos os estágios:

```bash
uv run dvc repro --force --no-run-cache
```

Esses comandos substituem as saídas dos estágios. Para enviar dados e artefatos ao remoto, com credenciais válidas:

```bash
uv run dvc push
uv run dvc status --cloud
```

Após mudanças intencionais no pipeline, o arquivo `dvc.lock` deve ser versionado. Com os dados disponíveis localmente, o fluxo pode ser executado sem uma sessão AWS ativa.

## MLflow Tracking e Model Registry

### Iniciar o servidor

Na raiz do projeto, em um terminal:

```bash
mkdir -p mlflow-data

uv run mlflow server   --host 127.0.0.1   --port 5000   --backend-store-uri sqlite:///mlflow-data/mlflow.db   --artifacts-destination ./mlflow-data/artifacts
```

Enquanto o servidor estiver em execução nesse terminal, a interface do [MLflow](http://127.0.0.1:5000) permite consultar os experimentos em **Model training** e os modelos em **Model registry**.

SQLite guarda os registros de runs e do Registry. A pasta de artefatos armazena os modelos e arquivos associados. A preservação do histórico local depende de ambos.

### Executar o treinamento por CLI

Para executar o fluxo integrado a partir do CSV, usando o baseline de regressão logística:

```bash
uv run python -m src.main   --dados data/raw/online_shoppers_intention.csv   --saida models/baseline
```

O comando a seguir treina o modelo com as partições preparadas e registra o experimento no MLflow:

```bash
uv run python -m src.train   --dados data/processed   --saida models/execucao_mlflow   --modelo logistic_regression   --mlflow
```

Cada execução na mesma pasta substitui seus artefatos locais. Diretórios distintos preservam os resultados de cada execução.

### Comparar candidatos

Com o servidor ativo e as partições disponíveis:

```bash
uv run python -m src.compare_models   --dados data/processed   --saida results/comparacao
```

O comando cria as runs logistic_regression e random_forest no experimento online-shoppers. Gera results/comparacao/comparacao.csv e um diretório com pipeline e relatório para cada candidato.

Ficam registrados:

- Parâmetros do estimador, algoritmo, semente, limiar e estratégias de divisão e validação.
- cv_ap_media, cv_ap_desvio, referencia_ap_constante e AP de cada fold.
- Hashes do dataset e dos folds.
- Metadados de split, posições dos folds e metricas.json.
- Pipeline completo, exemplo de entrada, assinatura, código src e dependências do modelo.
- Arquivos pyproject.toml, uv.lock e dvc.lock disponíveis no início da execução.

O MLflow guarda a cópia do `dvc.lock` disponível no início do treino. Como o DVC atualiza esse arquivo ao concluir os estágios, a versão do Git é a referência para reproduzir o pipeline completo.

### Registrar o escolhido

Após revisar a tabela:

```bash
uv run python -m src.register_model   --comparacao results/comparacao/comparacao.csv   --nome online-shoppers-purchase
```

O comando exige duas execuções concluídas com os mesmos hashes de dataset e folds. Para cada linha, confere a AP média, os hashes e o algoritmo com a execução do MLflow e verifica se o modelo pertence a ela. Uma divergência interrompe o registro antes da promoção. A maior AP média vence e a nova versão recebe o alias `champion`. Em empate, prevalece a primeira linha do CSV, que na comparação padrão corresponde à regressão logística.

O comando salva os dados do registro em `results/registro_modelo.json`. Cada novo registro move o alias `champion` para a versão recém-criada.

### Carregar o modelo registrado

Com o servidor ativo:

```python
import mlflow
import mlflow.sklearn
import pandas as pd

mlflow.set_tracking_uri("http://127.0.0.1:5000")

modelo = mlflow.sklearn.load_model(
    "models:/online-shoppers-purchase@champion"
)

amostra = pd.read_csv(
    "data/raw/online_shoppers_intention.csv",
    nrows=5,
)
probabilidades = modelo.predict_proba(amostra)
coluna_compra = list(modelo.classes_).index(1)
print(probabilidades[:, coluna_compra])
```

O alias aponta para a versão selecionada atualmente. A URI `models:/online-shoppers-purchase/1` permite recuperar a primeira versão.

### Avaliação final

Após a seleção, o Random Forest treinado no Docker foi avaliado nas 2.466 sessões reservadas para teste. A configuração incluiu 200 árvores, no mínimo duas amostras por folha, semente 42 e limiar de 0,50. O arquivo gerado pelo DVC era idêntico ao do candidato vencedor. O [código de avaliação](src/evaluate_final.py) verifica os hashes do modelo, dos dados de teste e dos metadados da divisão antes de calcular as métricas, sem treinar novamente.

| Métrica no teste | Resultado |
|---|---:|
| Average Precision | 0,3810 |
| AP de referência constante | 0,1545 |
| ROC-AUC | 0,7869 |
| Precisão | 57,89% |
| Recall | 5,77% |
| F1 | 0,1050 |
| Acurácia | 84,79% |

| Classe real | Previu sem compra | Previu compra |
|---|---:|---:|
| Sem compra | 2.069 | 16 |
| Compra | 359 | 22 |

Das 38 sessões classificadas como prováveis compras, 22 terminaram em compra. Ao mesmo tempo, 359 das 381 compras passaram despercebidas. Se a prioridade de uma campanha fosse alcançar mais compradores, seria necessário avaliar outros limiares no conjunto de desenvolvimento e validar a escolha em uma nova amostra independente.

**Referência da avaliação final.** Os hashes e resultados publicados correspondem ao treinamento no ambiente Docker. Para reproduzi-los, utilize `bash scripts/reproduzir_projeto.sh --avaliar-final`. Arquivos gerados em outros ambientes podem apresentar diferenças na serialização; a avaliação interrompe a execução se os hashes divergirem. A recuperação do S3 é um fluxo separado e não substitui essa verificação da referência Docker.

## Docker

O Dockerfile utiliza Python 3.12 e uv 0.13.9. As dependências principais são instaladas com uv sync --locked --no-default-groups --no-install-project, e o código é executado a partir de /app.

### Build e ajuda da CLI

```bash
docker build --tag tech-challenge-fase2:baseline .
docker run --rm tech-challenge-fase2:baseline --help
```

### Treinamento com entrada e saída montadas

No Linux, a partir da raiz:

```bash
mkdir -p models/docker/manual

docker run --rm   --user "$(id -u):$(id -g)"   --env HOME=/tmp   --mount "type=bind,source=$(pwd)/data/raw/online_shoppers_intention.csv,target=/app/dataset.csv,readonly"   --mount "type=bind,source=$(pwd)/models/docker/manual,target=/app/artefatos"   tech-challenge-fase2:baseline   --dados /app/dataset.csv   --saida /app/artefatos
```

O CSV é montado como somente leitura. baseline.joblib e metricas.json persistem no computador em models/docker/manual após o container encerrar.

A execução manual reutiliza a mesma pasta e substitui os artefatos anteriores. O UID/GID do usuário evita criar saídas pertencentes ao root no host.

### Validação de integração Docker

```bash
bash scripts/validar_docker.sh
```

Para fornecer outro CSV:

```bash
bash scripts/validar_docker.sh /caminho/online_shoppers_intention.csv
```

O script constrói a imagem, verifica a CLI, executa o treinamento e usa um segundo container para recarregar o pipeline e conferir o hash do dataset e as probabilidades. Cada execução utiliza um diretório próprio em models/docker/.

O .dockerignore restringe o contexto de build a código e arquivos de dependências. Dados e artefatos entram pelas montagens de execução.

### Pipeline DVC e MLflow com Docker Compose

A execução na raiz do projeto requer Docker Compose, a porta 5000 livre e o CSV original disponível localmente.

```bash
bash scripts/validar_integracao.sh
```

Essa opção usa o CSV local e uma pasta temporária com cache DVC vazio. O script executa os dois estágios, compara os modelos, registra o vencedor e verifica se consegue recuperá-lo após recriar o servidor. Os dados e o `dvc.lock` do repositório permanecem intactos.

A interface do [MLflow](http://127.0.0.1:5000) fica disponível no navegador. O pipeline usa http://mlflow:5000 na rede interna. O banco e os artefatos persistem no volume do Compose, separado de mlflow-data/ do computador. O comando abaixo interrompe o servidor e preserva o volume.

```bash
docker compose -p aline-techchallenge2 stop mlflow
```

## Testes e qualidade

```bash
uv run python -m pytest -q
uv run ruff check src tests
uv run ruff format --check src tests
```

Os testes cobrem a integridade do download, a validação e a divisão dos dados, o pré-processamento, o treinamento e a persistência dos modelos. O teste de integração com o MLflow utiliza dados sintéticos e um banco SQLite temporário.

O Ruff verifica a formatação, as importações e a compatibilidade com Python 3.12. O limite de complexidade ciclomática é 10 por função.

## Versionamento e decisões técnicas

O Git mantém o código, as configurações, os relatórios e as referências do DVC. O DVC acompanha o CSV, as partições e os artefatos do treinamento. O histórico do MLflow fica no banco SQLite e no diretório de artefatos, separados do cache do DVC.

| Decisão | Justificativa |
|---|---|
| AP como métrica principal | Avaliar a ordenação da classe compra, minoritária |
| Perfis idênticos agrupados | Evitar compartilhar o mesmo perfil entre treino e avaliação |
| Mesmo split e folds para os candidatos | Comparar resultados sob o mesmo protocolo |
| PageValues excluída | Disponibilidade temporal e construção ainda em investigação |
| Pipeline Scikit-Learn completo | Reproduzir as transformações no treino e na inferência |
| uv e lock versionado | Reproduzir as dependências |
| DVC com S3 | Versionar e recuperar dados e artefatos |
| MLflow local com SQLite | Rastrear runs e manter versões no Registry |
| Alias champion | Identificar a versão escolhida |

## Limitações

Os atributos resumem a sessão de navegação. Para usar o modelo enquanto o cliente ainda navega, seria necessário recalcular os atributos com os dados disponíveis até o instante da previsão.

O estudo comparou dois modelos com uma divisão estratificada dos dados. Ainda seria preciso testar o desempenho em períodos futuros e estimar o custo dos falsos positivos e negativos antes de recomendar uma ação comercial.
