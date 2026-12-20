"""Registro explícito das runs e do pipeline completo no MLflow."""

import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.pipeline import Pipeline

from .contracts import Execucao, Folds, Metadados, Relatorio


def configurar_tracking() -> None:
    """Aplica a URI e o experimento configurados no ambiente."""
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "online-shoppers"))


def identidade_folds(folds: Folds) -> tuple[str, dict[str, object]]:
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


def _registrar_parametros(relatorio: Relatorio) -> None:
    """Registra parâmetros do estimador e da avaliação."""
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


def _registrar_metricas(relatorio: Relatorio) -> None:
    """Registra AP por fold e métricas finais quando disponíveis."""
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


def iniciar_run(modelo: str) -> mlflow.ActiveRun:
    """Abre a execução que acompanha o ciclo de treino."""
    configurar_tracking()
    return mlflow.start_run(run_name=modelo)


def _registrar_pipeline(pipeline: Pipeline, exemplo: pd.DataFrame) -> str:
    """Salva o estimador com assinatura de probabilidades e dependências."""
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
    return info.model_uri


def registrar_execucao(
    run_id: str,
    pipeline: Pipeline,
    exemplo: pd.DataFrame,
    metadados: Metadados,
    folds: Folds,
    relatorio: Relatorio,
) -> Execucao:
    """Associa resultados, partições e modelo à mesma execução."""
    folds_hash, folds_dict = identidade_folds(folds)
    mlflow.set_tags(
        {
            "dataset_sha256": metadados["dataset_sha256"],
            "folds_sha256": folds_hash,
            "selecao": "average_precision_validacao_cruzada",
        }
    )
    mlflow.log_dict(metadados, "dados/split.json")
    mlflow.log_dict(folds_dict, "dados/folds.json")
    _registrar_parametros(relatorio)
    _registrar_metricas(relatorio)
    uri = _registrar_pipeline(pipeline, exemplo)
    for arquivo in ["pyproject.toml", "uv.lock", "dvc.lock"]:
        if Path(arquivo).is_file():
            mlflow.log_artifact(arquivo, artifact_path="reproducao")
    return {"run_id": run_id, "model_uri": uri, "folds_sha256": folds_hash}


def registrar_relatorio(caminho: Path) -> None:
    """Anexa o relatório final com os identificadores da execução."""
    mlflow.log_artifact(str(caminho), artifact_path="relatorios")
