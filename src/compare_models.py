"""Compara os dois candidatos nos mesmos folds e registra suas runs."""

import argparse
from pathlib import Path

import pandas as pd

from .contracts import Relatorio
from .data_validation import TARGET
from .model_trainer import MODELOS
from .train import carregar_desenvolvimento, criar_folds, executar_treinamento


def comparar(dados: Path, saida: Path) -> pd.DataFrame:
    """Executa os dois modelos somente no desenvolvimento."""
    desenvolvimento, metadados = carregar_desenvolvimento(dados)
    folds = criar_folds(
        desenvolvimento.loc[:, metadados["atributos"]],
        desenvolvimento[TARGET],
        metadados["semente"],
    )
    linhas = []
    for modelo in MODELOS:
        relatorio = executar_treinamento(
            desenvolvimento,
            metadados,
            saida / modelo,
            modelo=modelo,
            folds=folds,
            registrar_mlflow=True,
        )
        linhas.append(_linha_comparacao(relatorio))
    return _salvar_comparacao(linhas, saida)


def _salvar_comparacao(
    linhas: list[dict[str, str | float]], saida: Path
) -> pd.DataFrame:
    """Mantém a ordem dos candidatos em caso de empate."""
    tabela = pd.DataFrame(linhas).sort_values(
        "cv_ap_media", ascending=False, kind="stable"
    )
    tabela.to_csv(saida / "comparacao.csv", index=False)
    return tabela


def _linha_comparacao(relatorio: Relatorio) -> dict[str, str | float]:
    """Reúne métricas e referências da execução para o CSV."""
    validacao = relatorio["validacao"]
    linha: dict[str, str | float] = {
        "modelo": relatorio["modelo"],
        "cv_ap_media": validacao["average_precision_media"],
        "cv_ap_desvio": validacao["average_precision_desvio"],
        "dataset_sha256": relatorio["dataset_sha256"],
        **relatorio["mlflow"],
    }
    linha.update(
        {
            f"fold_{i}": ap
            for i, ap in enumerate(validacao["average_precision_por_fold"], start=1)
        }
    )
    return linha


def main() -> None:
    """Recebe as partições e o diretório de resultados."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dados", type=Path, default=Path("data/processed"))
    parser.add_argument("--saida", type=Path, default=Path("results/comparacao"))
    args = parser.parse_args()
    print(comparar(args.dados, args.saida).to_string(index=False))


if __name__ == "__main__":
    main()
