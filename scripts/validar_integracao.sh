#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
csv=data/raw/online_shoppers_intention.csv
docker compose version >/dev/null
docker info >/dev/null
case "${1:-}" in
  --uci|--uci-final)
    export COMPOSE_PROJECT_NAME="${AVALIACAO_PROJETO:-aline-avaliador}" MLFLOW_HOST_PORT="${AVALIACAO_PORTA:-15000}"
    entradas=()
    ;;
  "")
    export COMPOSE_PROJECT_NAME=aline-techchallenge2 MLFLOW_HOST_PORT=5000
    test -s "$csv" || { echo "Use bash scripts/reproduzir_projeto.sh para baixar da UCI."; exit 1; }
    entradas=("$csv" .dvc/config)
    ;;
  *) echo "Uso: bash scripts/validar_integracao.sh [--uci]" >&2; exit 2 ;;
esac
work=$(mktemp -d "$HOME/aline-pipeline.XXXXXXXX")
echo "Execução isolada em $work"
# Copia apenas entradas do pipeline, sem o cache, credenciais ou resultados locais.
tar -cf - Dockerfile .dockerignore compose.yaml pyproject.toml uv.lock dvc.lock dvc.yaml \
  params.yaml .dvcignore "$csv.dvc" scripts/baixar_dataset.py src/*.py tests/*.py ${entradas[@]+"${entradas[@]}"} | tar -xf - -C "$work"
cd "$work"
mkdir -p .dvc
touch .dvc/config
compose() { docker compose -f compose.yaml "$@"; }
pipeline() { compose run --rm -T --no-deps pipeline "$@"; }
compose build pipeline mlflow
pipeline git init -q
if [[ "${1:-}" == --uci* ]]; then
    echo "Recuperando o dataset da UCI..."
    pipeline python scripts/baixar_dataset.py
fi
compose up -d --wait mlflow
pipeline dvc repro
cp models/dvc/metricas.json primeira-run.json
pipeline dvc repro
cmp primeira-run.json models/dvc/metricas.json
pipeline dvc status
pipeline python -m src.compare_models
pipeline python -m src.register_model
compose up -d --force-recreate --wait mlflow
pipeline python - <<'PY'
import json
from pathlib import Path
import mlflow
import numpy as np
import pandas as pd

client = mlflow.MlflowClient()
report = json.loads(Path("models/dvc/metricas.json").read_text())
run = client.get_run(report["mlflow"]["run_id"])
assert run.info.status == "FINISHED"
assert run.data.params["modelo"] == report["modelo"]
assert np.isclose(run.data.metrics["cv_ap_media"], report["validacao"]["average_precision_media"])
assert "metricas_teste" not in report
registry = json.loads(Path("results/registro_modelo.json").read_text())
name = registry["nome"]
version = client.get_model_version_by_alias(name, "champion")
assert str(version.version) == str(registry["versao"])
assert version.run_id == registry["run_id"]
model = mlflow.sklearn.load_model(f"models:/{name}@champion")
sample = pd.read_csv("data/raw/online_shoppers_intention.csv", nrows=5)
prob = model.predict_proba(sample)
assert prob.shape == (5, 2) and np.allclose(prob.sum(axis=1), 1)
print("Run DVC", run.info.run_id, "AP", run.data.metrics["cv_ap_media"])
print("Champion recuperado após recriar o servidor", prob[:, 1])
PY
pipeline python -m pytest -q
if [[ "${1:-}" == --uci-final ]]; then
    pipeline python -m src.evaluate_final
fi
echo "Validação concluída. MLflow em http://127.0.0.1:$MLFLOW_HOST_PORT"
echo "Resultados em $work/results"
