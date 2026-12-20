#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
csv=data/raw/online_shoppers_intention.csv
test -s "$csv" || { echo "Recupere o CSV com uv run --locked dvc pull $csv.dvc"; exit 1; }
work=$(mktemp -d /tmp/aline-pipeline.XXXXXXXX)
echo "Execução isolada em $work"
# Copia apenas entradas do pipeline, sem o cache, credenciais ou resultados locais.
tar -cf - Dockerfile .dockerignore compose.yaml pyproject.toml uv.lock dvc.lock dvc.yaml \
  params.yaml .dvc/config .dvcignore "$csv" "$csv.dvc" src/*.py tests/*.py | tar -xf - -C "$work"
cd "$work"
git init -q
export COMPOSE_PROJECT_NAME=aline-techchallenge2
compose() { docker compose -f compose.yaml "$@"; }
pipeline() { compose run --rm -T --no-deps pipeline "$@"; }
compose build pipeline mlflow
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
