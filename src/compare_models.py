"""Compara os dois candidatos nos mesmos folds e registra suas runs."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from .train import criar_folds, executar_treinamento


def comparar(dados: Path, saida: Path) -> pd.DataFrame:
    """Executa os dois modelos somente no desenvolvimento."""
    metadados = json.loads((dados / "split.json").read_text(encoding="utf-8"))
    desenvolvimento = joblib.load(dados / "desenvolvimento.joblib")
    folds = criar_folds(
        desenvolvimento.loc[:, metadados["atributos"]],
        desenvolvimento["Revenue"],
        metadados["semente"],
    )
    linhas = []
    for modelo in ["logistic_regression", "random_forest"]:
        relatorio = executar_treinamento(
            desenvolvimento,
            metadados,
            saida / modelo,
            modelo=modelo,
            folds=folds,
            registrar_mlflow=True,
        )
        validacao = relatorio["validacao"]
        linha = {
            "modelo": modelo,
            "cv_ap_media": validacao["average_precision_media"],
            "cv_ap_desvio": validacao["average_precision_desvio"],
            "dataset_sha256": metadados["dataset_sha256"],
            **relatorio["mlflow"],
        }
        linha.update(
            {
                f"fold_{i}": ap
                for i, ap in enumerate(validacao["average_precision_por_fold"], start=1)
            }
        )
        linhas.append(linha)
    tabela = pd.DataFrame(linhas).sort_values(
        "cv_ap_media", ascending=False, kind="stable"
    )
    tabela.to_csv(saida / "comparacao.csv", index=False)
    return tabela


def main() -> None:
    """Recebe as partições e o diretório de resultados."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dados", type=Path, default=Path("data/processed"))
    parser.add_argument("--saida", type=Path, default=Path("results/comparacao"))
    args = parser.parse_args()
    print(comparar(args.dados, args.saida).to_string(index=False))


if __name__ == "__main__":
    main()
