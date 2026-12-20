# Tech Challenge — Fase 2

Projeto acadêmico de classificação binária para estimar a probabilidade de uma sessão de navegação em um e-commerce resultar em compra.

O projeto aplica práticas de Engenharia de Machine Learning com código modular, ambiente gerenciado por uv, container Docker, versionamento de dados e pipeline com DVC, rastreamento de experimentos e registro de modelos com MLflow.

## Reprodução pelo avaliador

Na raiz do clone, com Git, Bash, Docker em execução, Docker Compose v2 ou superior, internet e a porta local 15000 livre, execute um único comando.

```bash
bash scripts/reproduzir_projeto.sh
```

O script usa Python, uv, DVC e MLflow dentro dos containers. Dispensa instalações locais dessas ferramentas, contas AWS ou Kaggle e arquivos de credenciais. A primeira execução pode levar alguns minutos para baixar as imagens e dependências.

1. O script prepara uma pasta temporária com o código e os metadados do DVC, sem o remoto S3, os resultados do clone ou o cache local.
2. O container baixa o [ZIP público da UCI](https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip) e verifica o SHA-256 do CSV antes de gravá-lo. Se o conteúdo mudar, a execução para antes do treinamento.
3. O DVC prepara as partições e treina o modelo. Uma segunda execução verifica o reaproveitamento do cache. O conjunto de teste permanece reservado.
4. Os candidatos usam os mesmos folds. O MLflow registra o vencedor, o script recria o servidor e testa cinco previsões com o alias `champion`. Por fim, executa o pytest.

### Como conferir o resultado

Abra [MLflow do avaliador](http://127.0.0.1:15000). Em **Experiments → online-shoppers**, confira as três execuções do treinamento DVC e da comparação. Em **Models → online-shoppers-purchase**, verifique o alias `champion`. Na referência Docker, o Random Forest obteve AP média de 0,3728 e a regressão logística, 0,3198.

Na pasta temporária indicada no início, consulte `results/comparacao/comparacao.csv`, `results/registro_modelo.json` e `models/dvc/metricas.json`. Copie os arquivos de interesse antes de o sistema limpar a pasta temporária. O clone permanece intacto. O volume `aline-avaliador_mlflow_data` preserva o histórico entre execuções. Cada repetição cria novas runs e uma nova versão do vencedor.

Para interromper o servidor e manter o histórico, rode na raiz do clone:

```bash
docker compose -p aline-avaliador stop mlflow
```

Se a porta 15000 estiver ocupada, libere-a antes de repetir. Se a UCI estiver indisponível, tente novamente mais tarde. Em caso de divergência no hash, investigue a origem antes de mudar a referência.

### Por que usar a UCI na avaliação?

O laboratório educacional usa credenciais temporárias e o bucket é privado. A UCI fornece o mesmo CSV, byte a byte, com uma URL pública e licença de redistribuição. A verificação de integridade fixa a versão usada nos experimentos. O professor pode acompanhar o treinamento desde o dado bruto e gerar um histórico próprio no MLflow, mesmo depois do encerramento do laboratório. Os identificadores das execuções serão novos. O S3 continua disponível para a equipe de desenvolvimento recuperar os artefatos versionados.

### Evidência de reprodução

Em um clone local limpo, sem credenciais AWS, CSV, cache DVC ou volume MLflow prévio do avaliador, o comando passou nos 62 testes. O CSV, as partições, o split e o Random Forest coincidiram byte a byte com a referência Docker. As métricas dos cinco folds coincidiram nos dois candidatos. O servidor foi recriado e o modelo registrado gerou previsões para cinco sessões. Essa verificação preservou o conjunto de teste final.

## Estado atual

| Componente | Situação |
|---|---|
| EDA, target e estratégia de avaliação | Implementados |
| Ingestão, validação e pré-processamento | Implementados |
| Treinamento modular, CLI e testes | Implementados |
| Docker e validação de persistência de artefatos | Execução validada |
| Dataset e artefatos no DVC com remoto S3 | Envio e sincronização validados |
| Pipeline DVC de preparação e treinamento | Implementado |
| MLflow Tracking e comparação de candidatos | Executados |
| Model Registry | Random Forest registrado, versão 1, alias champion |
| Integração de Docker, DVC e MLflow | Validada com CSV local, cache vazio e persistência do Registry |
| Reprodução pelo avaliador | Download público verificado e MLflow local via Docker Compose |
| Avaliação final no conjunto de teste | Pendente |
| Vídeo STAR e revisão final da entrega | Pendentes |

## Dataset e problema

**Online Shoppers Purchasing Intention Dataset**, obtido via Kaggle. A versão utilizada é a 1, baixada em 07 de novembro de 2026.

Fonte pública equivalente, sem alterações no CSV: Sakar, C. e Kastro, Y. (2018). [Online Shoppers Purchasing Intention Dataset](https://doi.org/10.24432/C5F88Q). UCI Machine Learning Repository. [Licença CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Página do dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset).

Cada linha representa uma sessão de navegação. O target é Revenue, convertido para 0/1.

| Classe | Significado | Sessões | Proporção |
|---|---|---:|---:|
| 0 | Sem compra | 10.422 | 84,53% |
| 1 | Com compra | 1.908 | 15,47% |
| Total | Sessões | 12.330 | 100% |

Revenue indica a ocorrência de compra. O objetivo é prever essa ocorrência a partir dos atributos de navegação e contexto.

O CSV original deve estar em:

```text
data/raw/online_shoppers_intention.csv
```

SHA-256 observado na execução de referência:

```text
b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9
```

Para conferir uma cópia do arquivo no Linux:

```bash
sha256sum data/raw/online_shoppers_intention.csv
```

### Diagnóstico do EDA

- Ausências nos atributos selecionados para o baseline — 0.
- Perfis de atributos repetidos — 76 grupos.
- Perfis idênticos com resultados de compra divergentes — 0.
- Valores inválidos identificados nos atributos do baseline — nenhum.

As sessões foram preservadas. Os perfis idênticos ficam na mesma partição, tanto no split de desenvolvimento/teste quanto na validação cruzada.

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

PageValues foi excluída inicialmente até esclarecer sua construção e disponibilidade no momento da previsão. Essa decisão conservadora faz parte do protocolo dos dois candidatos.

## Protocolo de avaliação

A métrica principal é **Average Precision (AP)**, calculada com as probabilidades da classe compra. Precision, recall, F1, ROC-AUC, acurácia e matriz de confusão estão disponíveis na função de avaliação para uso na avaliação final.

Um classificador que sempre prevê ausência de compra alcança 84,53% de acurácia na base completa. Por isso, a seleção dos candidatos usa AP. A referência de AP de uma pontuação constante no desenvolvimento é aproximadamente 0,1548.

| Partição | Sessões | Compras |
|---|---:|---:|
| Desenvolvimento | 9.864 | 1.527 |
| Teste final | 2.466 | 381 |

O split reserva aproximadamente 20% para teste, com semente 42. Havendo perfis repetidos, o primeiro fold de StratifiedGroupKFold com cinco folds define o teste. Na ausência de repetições, a função utiliza train_test_split estratificado.

Dentro do desenvolvimento, a comparação materializa cinco folds uma única vez para ambos os candidatos. O hash das posições dos folds e o hash do dataset são registrados no MLflow.

O limiar inicial é 0,50. A seleção apresentada usa exclusivamente validação no desenvolvimento. A comparação não carrega a partição de teste.

### Resultados e escolha

| Modelo | AP média em validação | Desvio padrão |
|---|---:|---:|
| Regressão logística | 0,3198 | 0,0193 |
| Random Forest | **0,3728** | 0,0264 |

O Random Forest foi selecionado pela maior AP média entre os dois candidatos avaliados. O ganho absoluto foi de aproximadamente 0,0531, equivalente a cerca de 16,6% sobre a regressão logística. Apresentou maior variação entre os folds. O desvio reportado descreve essa variação.

Configurações iniciais utilizadas:

- Regressão logística com C=1, max_iter=1000 e random_state=42.
- Random Forest com 200 árvores, min_samples_leaf=2, n_jobs=1 e random_state=42.

O pipeline selecionado está registrado no MLflow como **online-shoppers-purchase**, **versão 1**, com alias **champion**. O registro foi originado da run random_forest, com critério maior_cv_ap_media.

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

A documentação de execução e as decisões principais estão centralizadas neste README.

## Ambiente de desenvolvimento local

Pré-requisitos:

- Git e uv instalados.
- Python 3.12, conforme o ambiente do projeto.
- Docker disponível para a execução em container.
- Credenciais válidas da conta AWS do laboratório para acessar o remoto S3.

Após clonar o repositório, entre na pasta raiz e execute:

```bash
uv sync --locked
```

As dependências principais incluem as bibliotecas utilizadas pelo fluxo, como pandas, NumPy, Scikit-Learn, joblib, DVC com suporte S3 e MLflow. Ferramentas de desenvolvimento incluem pytest, Ruff e ipykernel. As versões resolvidas estão no uv.lock.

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

O .env.example serve como referência de configuração. A implementação de tracking descrita aqui utiliza o ambiente do processo. A criação de um arquivo .env, por si só, exige um carregador para disponibilizar seus valores ao Python.

Credenciais AWS permanecem no arquivo local ~/.aws/credentials-aline e são usadas pelo DVC. Elas não devem ser commitadas nem incorporadas à imagem Docker.

## DVC e armazenamento S3

O remoto padrão storage utiliza:

```text
s3://aline-techchallenge-fase2-dvc-2026/tech-challenge-fase2
```

A região configurada é us-east-1. O exemplo usa o perfil isolado `aline-academy`.

### Autenticação e recuperação

No Learner Lab, inicie a sessão e obtenha as credenciais em AWS Details → AWS CLI → Show. Configure o arquivo `~/.aws/credentials-aline`:

```ini
[aline-academy]
aws_access_key_id=VALOR_DO_LABORATORIO
aws_secret_access_key=VALOR_DO_LABORATORIO
aws_session_token=VALOR_DO_LABORATORIO
```

Preserve outros perfis existentes. As credenciais são temporárias e precisam ser atualizadas quando expirarem ou forem substituídas.

Em um clone novo:

```bash
uv sync --locked
export AWS_SHARED_CREDENTIALS_FILE="$HOME/.aws/credentials-aline"
export AWS_CONFIG_FILE="$HOME/.aws/config-aline"
uv run dvc remote modify --local storage profile aline-academy
uv run dvc pull
```

O .dvc/config versionado contém o endereço do remoto. O .dvc/config.local contém a seleção do perfil local e permanece fora do Git.

Para reproduzir sem acesso ao bucket, siga a seção [Reprodução pelo avaliador](#reprodução-pelo-avaliador).

### Estágios

| Estágio | Entradas principais | Saídas |
|---|---|---|
| preprocess | CSV original, validação e lógica de split | desenvolvimento.joblib, teste.joblib e split.json em data/processed/ |
| train | Desenvolvimento, metadados do split, algoritmo e código | baseline.joblib e metricas.json em models/dvc/ |

As partições preservam os atributos originais, o target, os tipos e os índices. split.json registra o hash do CSV, a semente, os atributos, as posições e as contagens das partições.

### Executar e enviar

Inicie o servidor MLflow descrito na próxima seção antes de executar o estágio train com tracking.

```bash
uv run dvc repro
uv run dvc dag
uv run dvc status
```

Uma segunda execução sem mudanças deve reconhecer os estágios como atualizados. O DVC pode recuperar resultados do cache. Nesses casos, uma nova run MLflow é criada somente se o treinamento for efetivamente executado.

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

Versione o dvc.lock após mudanças intencionais no pipeline. O fluxo local com dados disponíveis pode executar sem uma sessão AWS ativa.

## MLflow Tracking e Model Registry

### Iniciar o servidor

Na raiz do projeto, em um terminal:

```bash
mkdir -p mlflow-data

uv run mlflow server   --host 127.0.0.1   --port 5000   --backend-store-uri sqlite:///mlflow-data/mlflow.db   --artifacts-destination ./mlflow-data/artifacts
```

Mantenha esse terminal aberto e acesse http://127.0.0.1:5000. Use a opção Model training para consultar os experimentos e o Model registry.

SQLite guarda os registros de runs e do Registry. A pasta de artefatos armazena os modelos e arquivos associados. Preserve ambos para manter o histórico local.

### Executar o treinamento por CLI

Para executar o fluxo integrado a partir do CSV, usando o baseline de regressão logística:

```bash
uv run python -m src.main   --dados data/raw/online_shoppers_intention.csv   --saida models/baseline
```

A CLI integrada preserva a execução usada na validação Docker. Para ativar explicitamente o tracking a partir das partições preparadas:

```bash
uv run python -m src.train   --dados data/processed   --saida models/execucao_mlflow   --modelo logistic_regression   --mlflow
```

Cada execução na mesma pasta substitui seus artefatos locais. Use diretórios distintos para preservar execuções.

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

O dvc.lock copiado durante o treinamento representa o estado disponível naquele momento. O DVC atualiza o lock ao concluir os estágios. O commit final e o dvc.lock final são as referências para reproduzir o pipeline.

### Registrar o escolhido

Após revisar a tabela:

```bash
uv run python -m src.register_model   --comparacao results/comparacao/comparacao.csv   --nome online-shoppers-purchase
```

O comando exige duas execuções concluídas com os mesmos hashes de dataset e folds. Para cada linha, confere a AP média, os hashes e o algoritmo com a execução do MLflow e verifica se o modelo pertence a ela. Uma divergência interrompe o registro antes da promoção. A maior AP média vence e a nova versão recebe o alias `champion`. Em empate, prevalece a primeira linha do CSV, que na comparação padrão corresponde à regressão logística.

O resultado é salvo em results/registro_modelo.json. Reexecutar o registro cria outra versão e move o alias. A versão 1 registrada na execução documentada corresponde ao Random Forest.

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

O alias aponta para a versão selecionada atualmente. Para recuperar uma versão específica, use models:/online-shoppers-purchase/1.

### Avaliação final

Quando as decisões de modelagem estiverem encerradas, a avaliação no teste pode ser executada em uma saída separada:

```bash
uv run python -m src.train   --dados data/processed   --saida models/avaliacao_final   --modelo random_forest   --mlflow   --avaliar-teste
```

O relatório passa a incluir metricas_teste. Essa execução ajusta um novo pipeline do algoritmo escolhido no desenvolvimento. O comando de registro continua selecionando as runs do CSV de comparação. Registre e documente deliberadamente qualquer nova versão que passe a ser a referência final.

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

Com Docker Compose disponível, a porta 5000 livre e o CSV original recuperado no computador, execute na raiz do projeto

```bash
bash scripts/validar_integracao.sh
```

O script mostra a pasta temporária da execução. Ele copia as entradas para essa pasta e usa um cache DVC vazio. O download do S3 fica a cargo do computador. As credenciais AWS ficam fora dos containers. O treinamento preserva o dvc.lock e os resultados da pasta original.

O script executa preprocess e train, repete o pipeline para conferir o reaproveitamento das saídas, compara os candidatos e registra o vencedor. Depois recria o servidor, recupera o champion, testa cinco previsões e executa o pytest. Cada repetição adiciona runs e uma versão ao Registry do projeto Compose aline-techchallenge2.

Consulte [MLflow](http://127.0.0.1:5000) no navegador. O pipeline usa http://mlflow:5000 na rede interna. O banco e os artefatos persistem no volume do Compose, separado de mlflow-data/ do computador. Para parar o servidor preservando o volume, execute

```bash
docker compose -p aline-techchallenge2 stop mlflow
```

## Testes e qualidade

```bash
uv run python -m pytest -q
uv run ruff check src tests
uv run ruff format --check src tests
```

A suíte inclui leitura, validação do contrato, conversão binária, pré-processamento, divisão dos dados, treinamento, persistência e integração MLflow.

O treinamento coordena a validação cruzada e a gravação dos resultados. O módulo de tracking recebe o pipeline treinado e registra os artefatos. A validação de dados separa estrutura, tipos, intervalos e categorias. O pré-processamento mantém a ordem dos transformadores numérico, categórico e booleano.

O Ruff verifica complexidade ciclomática com limite 10 por função, imports, padrões de erro e sintaxe do Python 3.12. Na revisão de funções, a referência de 20 linhas considera a implementação, excluindo assinatura, docstring, comentários isolados e linhas vazias.

O teste MLflow usa SQLite temporário e dados sintéticos. Verifica runs, folds compartilhados, seleção, alias e inferência pelo Registry, além da compatibilidade da chamada de treinamento sem servidor.

## Recuperação em outro clone com acesso autorizado ao S3

1. Instale o ambiente com uv sync --locked.
2. Configure autorização válida para o remoto e execute dvc pull.
3. Inicie o servidor MLflow local.
4. Execute dvc repro. Para gerar novas runs quando houver cache, execute dvc repro --force --no-run-cache train.
5. Execute src.compare_models e revise a tabela.
6. Execute src.register_model e confira o alias.
7. Execute a suíte de testes e a validação Docker.

O dvc pull recupera somente os artefatos acompanhados pelo DVC. O banco e os artefatos do servidor MLflow local exigem preservação própria ou novas execuções para reconstruir o histórico.

## Versionamento e decisões

Versionar código, testes, notebook revisado, README, Dockerfile, scripts, arquivos de configuração, pyproject.toml, uv.lock, params.yaml, dvc.yaml, dvc.lock e os metadados .dvc.

Manter fora do Git o ambiente virtual, credenciais, .env local, .dvc/config.local, cache DVC, banco MLflow e artefatos binários. Tabelas e relatórios selecionados podem ser versionados para documentar resultados.

Para evitar a falha de descoberta encontrada na configuração inicial do DVC, o CSV original é ignorado com uma regra específica, como /data/raw/*.csv. Os metadados .dvc e seus diretórios devem permanecer acessíveis ao versionamento.

Principais decisões:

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

## Limitações e pendências de entrega

Os atributos resumem informações acumuladas ao longo da sessão. Uma aplicação durante a navegação exige atributos calculados apenas até o instante da previsão. A avaliação atual também não demonstra generalização temporal para períodos futuros.

A escolha foi feita entre dois candidatos com configurações iniciais. A utilidade de negócio depende da ação associada à previsão e dos custos dos erros. Os resultados apresentados correspondem à validação cruzada no desenvolvimento.

Antes da entrega, concluir a avaliação final, confirmar a URL original do Kaggle e acrescentar o link do vídeo STAR de até cinco minutos.
