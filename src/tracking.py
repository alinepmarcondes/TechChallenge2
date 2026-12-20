"""Registro explícito das runs e do pipeline completo no MLflow."""

import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature


def configurar_tracking() -> None:
    """Aplica a URI e o experimento configurados no ambiente."""
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "online-shoppers"))


def identidade_folds(folds: tuple[str, list]) -> tuple[str, dict]:
    """Gera a identificação dos folds pelas posições no desenvolvimento."""
    conteudo = {
        "estrategia": folds[0],
        "particoes": [
            {"treino": treino.tolist(), "validacao": validacao.tolist()}
            for treino, validacao in folds[1]
        ],
    }
    texto = json.dumps(conteudo, sort_keys=True)
    return hashlib.sha256(texto.encode()).hexdigest(), conteudo


def registrar_resultados(relatorio: dict, saida: Path) -> None:
    """Registra parâmetros, AP de validação e o relatório completo."""
    mlflow.log_params(relatorio["parametros_modelo"])
    mlflow.log_params(
        {
            "modelo": relatorio["modelo"],
            "semente": relatorio["semente"],
            "estrategia_split": relatorio["estrategia_split"],
            "estrategia_cv": relatorio["validacao"]["estrategia"],
            "limiar": relatorio["limiar"],
        }
    )
    validacao = relatorio["validacao"]
    mlflow.log_metrics(
        {
            "cv_ap_media": validacao["average_precision_media"],
            "cv_ap_desvio": validacao["average_precision_desvio"],
            "referencia_ap_constante": validacao["referencia_ap_constante"],
        }
    )
    for fold, ap in enumerate(validacao["average_precision_por_fold"], start=1):
        mlflow.log_metric(f"cv_ap_fold_{fold}", ap)
    if "metricas_teste" in relatorio:
        mlflow.log_metrics(
            {
                f"teste_{nome}": valor
                for nome, valor in relatorio["metricas_teste"].items()
                if isinstance(valor, (float, int))
            }
        )


def executar_com_tracking(
    desenvolvimento: pd.DataFrame,
    metadados: dict,
    saida: Path,
    teste: pd.DataFrame | None,
    modelo: str,
    folds: tuple[str, list] | None,
) -> dict:
    """Envolve treinamento e logging em uma única run."""
    from .train import _treinar, criar_folds

    configurar_tracking()
    X = desenvolvimento.loc[:, metadados["atributos"]]
    y = desenvolvimento["Revenue"]
    folds = folds or criar_folds(X, y, metadados["semente"])
    folds_hash, folds_dict = identidade_folds(folds)
    with mlflow.start_run(run_name=modelo) as run:
        mlflow.set_tags(
            {
                "dataset_sha256": metadados["dataset_sha256"],
                "folds_sha256": folds_hash,
                "selecao": "average_precision_validacao_cruzada",
            }
        )
        mlflow.log_dict(metadados, "dados/split.json")
        mlflow.log_dict(folds_dict, "dados/folds.json")
        relatorio = _treinar(desenvolvimento, metadados, saida, teste, modelo, folds)
        registrar_resultados(relatorio, saida)
        pipeline = joblib.load(saida / "baseline.joblib")
        exemplo = X.head(5)
        info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="pipeline",
            serialization_format="cloudpickle",
            pyfunc_predict_fn="predict_proba",
            signature=infer_signature(exemplo, pipeline.predict_proba(exemplo)),
            input_example=exemplo,
            code_paths=[str(Path(__file__).resolve().parent)],
            pip_requirements=[
                f"{nome}=={version(nome)}"
                for nome in ["scikit-learn", "pandas", "numpy", "joblib", "cloudpickle"]
            ],
        )
        for arquivo in ["pyproject.toml", "uv.lock", "dvc.lock"]:
            if Path(arquivo).is_file():
                mlflow.log_artifact(arquivo, artifact_path="reproducao")
        relatorio["mlflow"] = {
            "run_id": run.info.run_id,
            "model_uri": info.model_uri,
            "folds_sha256": folds_hash,
        }
        (saida / "metricas.json").write_text(
            json.dumps(relatorio, indent=2) + "\n", encoding="utf-8"
        )
        mlflow.log_artifact(str(saida / "metricas.json"), artifact_path="relatorios")
    return relatorio
