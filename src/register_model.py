"""Registra a versão escolhida a partir de uma comparação concluída."""

import argparse
import json
import math
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient

from .tracking import configurar_tracking


def _selecionar(tabela: pd.DataFrame) -> pd.Series:
    """Valida a comparabilidade e preserva a ordem em empates."""
    for campo in ("dataset_sha256", "folds_sha256", "modelo", "model_uri", "run_id"):
        if (
            campo not in tabela
            or tabela[campo].fillna("").astype(str).str.strip().eq("").any()
        ):
            raise ValueError(f"Campo ausente: {campo}")
    if len(tabela) != 2 or tabela["modelo"].nunique() != 2:
        raise ValueError("A comparação deve conter duas runs de modelos diferentes.")
    for coluna in ["dataset_sha256", "folds_sha256"]:
        if tabela[coluna].nunique(dropna=False) != 1:
            raise ValueError(f"Runs com {coluna} diferentes.")
    if "cv_ap_media" not in tabela or not tabela["cv_ap_media"].between(0, 1).all():
        raise ValueError("A comparação contém AP inválida.")
    return tabela.sort_values("cv_ap_media", ascending=False, kind="stable").iloc[0]


def _validar_run(client: MlflowClient, escolhido: pd.Series) -> None:
    """Confere a origem do artefato e os dados declarados no CSV."""
    run = client.get_run(escolhido["run_id"])
    if run.info.status != "FINISHED":
        raise ValueError("A run escolhida precisa estar concluída.")
    if not math.isclose(
        run.data.metrics.get("cv_ap_media", math.nan),
        escolhido["cv_ap_media"],
        rel_tol=0,
        abs_tol=1e-10,
    ):
        raise ValueError("A AP do CSV diverge da run.")
    for campo in ("dataset_sha256", "folds_sha256"):
        if run.data.tags.get(campo) != escolhido[campo]:
            raise ValueError(f"Tag divergente: {campo}")
    if run.data.params.get("modelo") != escolhido["modelo"]:
        raise ValueError("Modelo divergente da run.")
    _validar_origem(client, escolhido["model_uri"], run.info.run_id)


def _validar_origem(client: MlflowClient, uri: str, run_id: str) -> None:
    """Exige que o modelo do MLflow tenha sido criado pela run indicada."""
    if (
        not uri.startswith("models:/m-")
        or client.get_logged_model(uri.removeprefix("models:/")).source_run_id != run_id
    ):
        raise ValueError("Artefato não pertence à run.")


def _resultado(escolhido: pd.Series, nome: str, versao: str) -> dict[str, str | float]:
    """Descreve a versão promovida."""
    return {
        "nome": nome,
        "versao": versao,
        "alias": "champion",
        "modelo": escolhido["modelo"],
        "run_id": escolhido["run_id"],
        "model_uri": escolhido["model_uri"],
        "cv_ap_media": float(escolhido["cv_ap_media"]),
        "dataset_sha256": escolhido["dataset_sha256"],
    }


def registrar(comparacao: Path, nome: str, saida: Path) -> dict[str, str | float]:
    """Seleciona a maior AP média e registra o pipeline associado."""
    tabela = pd.read_csv(comparacao)
    escolhido = _selecionar(tabela)
    configurar_tracking()
    client = MlflowClient()
    for _, candidato in tabela.iterrows():
        _validar_run(client, candidato)
    versao = mlflow.register_model(escolhido["model_uri"], nome)
    client.set_model_version_tag(nome, versao.version, "criterio", "maior_cv_ap_media")
    client.set_registered_model_alias(nome, "champion", versao.version)
    resultado = _resultado(escolhido, nome, versao.version)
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
