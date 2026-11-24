#!/usr/bin/env bash
# Executar com bash scripts/validar_docker.sh [caminho_csv].
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

DATA_FILE="${1:-data/raw/online_shoppers_intention.csv}"
IMAGE_NAME="tech-challenge-fase2:baseline"

command -v docker >/dev/null || {
    echo "Docker não encontrado. Instale e inicie o Docker antes de executar." >&2
    exit 1
}
docker info >/dev/null

for required in Dockerfile .dockerignore pyproject.toml uv.lock src/main.py "$DATA_FILE"; do
    if [[ ! -f "$required" ]]; then
        echo "Arquivo necessário ausente: $required" >&2
        exit 1
    fi
done

DATA_ABSOLUTE="$(realpath -- "$DATA_FILE")"
mkdir -p models/docker
OUTPUT_DIR="$(mktemp -d "$PROJECT_ROOT/models/docker/execucao-XXXXXXXX")"

docker build --tag "$IMAGE_NAME" .
docker run --rm "$IMAGE_NAME" --help

# O UID/GID do usuário permite editar os artefatos no host após o treinamento.
# A montagem da entrada é somente leitura.
docker run --rm \
    --user "$(id -u):$(id -g)" \
    --env HOME=/tmp \
    --mount "type=bind,source=$DATA_ABSOLUTE,target=/app/dataset.csv,readonly" \
    --mount "type=bind,source=$OUTPUT_DIR,target=/app/artefatos" \
    "$IMAGE_NAME" \
    --dados /app/dataset.csv \
    --saida /app/artefatos

test -s "$OUTPUT_DIR/baseline.joblib"
test -s "$OUTPUT_DIR/metricas.json"

# Um segundo container recarrega o arquivo que persistiu após o primeiro encerrar.
docker run --rm -i \
    --user "$(id -u):$(id -g)" \
    --env HOME=/tmp \
    --mount "type=bind,source=$DATA_ABSOLUTE,target=/app/dataset.csv,readonly" \
    --mount "type=bind,source=$OUTPUT_DIR,target=/app/artefatos,readonly" \
    --entrypoint python \
    "$IMAGE_NAME" - <<'PY'
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

dados_path = Path("/app/dataset.csv")
relatorio = json.loads(Path("/app/artefatos/metricas.json").read_text())
assert relatorio["dataset_sha256"] == hashlib.sha256(dados_path.read_bytes()).hexdigest()
assert len(relatorio["validacao"]["average_precision_por_fold"]) == 5
assert np.isfinite(relatorio["validacao"]["average_precision_por_fold"]).all()

modelo = joblib.load("/app/artefatos/baseline.joblib")
amostra = pd.read_csv(dados_path, nrows=5)
probabilidades = modelo.predict_proba(amostra[relatorio["atributos"]])
assert probabilidades.shape == (len(amostra), 2)
assert np.isfinite(probabilidades).all()
assert ((probabilidades >= 0) & (probabilidades <= 1)).all()
np.testing.assert_allclose(probabilidades.sum(axis=1), 1)
print("Artefatos recarregados, hash do dataset conferido e probabilidades válidas.")
print(f"AP média em validação: {relatorio['validacao']['average_precision_media']:.4f}")
PY

printf '\nValidação concluída. Artefatos persistidos em %s\n' "$OUTPUT_DIR"