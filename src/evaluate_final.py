"""Avaliação do Random Forest congelado após seleção no desenvolvimento."""

import hashlib
import json
from pathlib import Path
from typing import TypedDict

import joblib
import mlflow

from .data_validation import TARGET
from .model_trainer import LIMIAR, avaliar_baseline
from .tracking import configurar_tracking

MODELO = Path("models/dvc/baseline.joblib")
TESTE = Path("data/processed/teste.joblib")
SPLIT = Path("data/processed/split.json")
REFERENCIAS = {
    MODELO: "afdb32d96506f1e4e962503db2df0d8df792ca6038c7919e8eb9323657870bdc",
    TESTE: "b3395acfdd5bf5f0eaf864e56c4b88806e44d0b07ace351ea7908b11c279f958",
    SPLIT: "29031dada74c8c3650f4885ceb548b3e7458cbeb4303b46afcf04dfec3b153e8",
}


def validar_referencias() -> None:
    """Interrompe antes de desserializar arquivos diferentes da referência Docker."""
    if LIMIAR != 0.5:
        raise ValueError("O protocolo final fixa o limiar em 0,50.")
    for arquivo, esperado in REFERENCIAS.items():
        if hashlib.sha256(arquivo.read_bytes()).hexdigest() != esperado:
            raise ValueError(
                f"SHA-256 divergente em {arquivo}. Use a referência Docker."
            )


class ResultadoFinal(TypedDict):
    """Evidências suficientes para identificar a avaliação."""

    modelo: str
    limiar: float
    dataset_sha256: str
    sha256: dict[str, str]
    teste: dict[str, int]
    metricas_teste: dict[str, float | list[list[int]]]


def avaliar() -> ResultadoFinal:
    """Aplica o modelo congelado sem ajuste ou seleção de parâmetros."""
    validar_referencias()
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    teste = joblib.load(TESTE)
    modelo = joblib.load(MODELO)
    metricas = avaliar_baseline(modelo, teste[split["atributos"]], teste[TARGET])
    return {
        "modelo": "random_forest",
        "limiar": LIMIAR,
        "dataset_sha256": split["dataset_sha256"],
        "sha256": {str(k): v for k, v in REFERENCIAS.items()},
        "teste": split["particoes"]["teste"],
        "metricas_teste": metricas,
    }


def main() -> None:
    """Salva o resultado e registra a avaliação separadamente das runs de seleção."""
    configurar_tracking()
    with mlflow.start_run(run_name="avaliacao_final"):
        resultado = avaliar()
        destino = Path("results/avaliacao_final.json")
        destino.parent.mkdir(exist_ok=True)
        destino.write_text(json.dumps(resultado, indent=2) + "\n", encoding="utf-8")
        mlflow.log_params({"modelo": resultado["modelo"], "limiar": LIMIAR})
        mlflow.set_tag("modelo_sha256", REFERENCIAS[MODELO])
        mlflow.set_tag("dataset_sha256", resultado["dataset_sha256"])
        mlflow.log_metrics(
            {
                k: v
                for k, v in resultado["metricas_teste"].items()
                if isinstance(v, float)
            }
        )
        mlflow.log_artifact(str(destino))
        print(destino.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
