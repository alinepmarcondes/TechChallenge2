"""Registra a versão escolhida a partir de uma comparação concluída."""

import argparse
import json
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient

from .tracking import configurar_tracking


def registrar(comparacao: Path, nome: str, saida: Path) -> dict:
    """Seleciona a maior AP média e registra o pipeline associado."""
    tabela = pd.read_csv(comparacao)
    if len(tabela) != 2 or tabela["modelo"].nunique() != 2:
        raise ValueError("A comparação deve conter duas runs de modelos diferentes.")
    for coluna in ["dataset_sha256", "folds_sha256"]:
        if tabela[coluna].nunique(dropna=False) != 1:
            raise ValueError(f"Runs com {coluna} diferentes.")
    if not tabela["cv_ap_media"].between(0, 1).all():
        raise ValueError("A comparação contém AP inválida.")
    escolhido = tabela.sort_values("cv_ap_media", ascending=False, kind="stable").iloc[
        0
    ]
    configurar_tracking()
    client = MlflowClient()
    run = client.get_run(escolhido["run_id"])
    if run.info.status != "FINISHED":
        raise ValueError("A run escolhida precisa estar concluída.")
    if abs(run.data.metrics["cv_ap_media"] - escolhido["cv_ap_media"]) > 1e-10:
        raise ValueError("A AP do CSV diverge da run.")
    versao = mlflow.register_model(escolhido["model_uri"], nome)
    client.set_model_version_tag(nome, versao.version, "criterio", "maior_cv_ap_media")
    client.set_registered_model_alias(nome, "champion", versao.version)
    resultado = {
        "nome": nome,
        "versao": versao.version,
        "alias": "champion",
        "modelo": escolhido["modelo"],
        "run_id": escolhido["run_id"],
        "model_uri": escolhido["model_uri"],
        "cv_ap_media": float(escolhido["cv_ap_media"]),
        "dataset_sha256": escolhido["dataset_sha256"],
    }
    saida.parent.mkdir(parents=True, exist_ok=True)
    saida.write_text(json.dumps(resultado, indent=2) + "\n", encoding="utf-8")
    return resultado


def main() -> None:
    """Registra o vencedor quando a comparação tiver sido revisada."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--comparacao", type=Path, default=Path("results/comparacao/comparacao.csv")
    )
    parser.add_argument("--nome", default="online-shoppers-purchase")
    parser.add_argument(
        "--saida", type=Path, default=Path("results/registro_modelo.json")
    )
    args = parser.parse_args()
    print(json.dumps(registrar(args.comparacao, args.nome, args.saida), indent=2))


if __name__ == "__main__":
    main()
