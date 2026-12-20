"""Prepara as partições de desenvolvimento e teste para o pipeline DVC."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .data_loader import carregar_dados
from .data_validation import TARGET, converter_binario, validar_dados
from .dataset_split import FRACAO_TESTE, ORDEM_EDA, SEMENTE, dividir_sessoes


def preparar_particoes(caminho: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Valida o CSV e divide sessões, preservando tipos, índices e ordem."""
    dados = carregar_dados(caminho)
    validar_dados(dados)
    X = dados.loc[:, list(ORDEM_EDA)]
    y = converter_binario(dados[TARGET]).astype("int64")
    dev, teste, estrategia = dividir_sessoes(X, y)
    sessoes = X.assign(**{TARGET: y})
    desenvolvimento = sessoes.iloc[dev].copy()
    teste_final = sessoes.iloc[teste].copy()
    return desenvolvimento, teste_final, _metadados(caminho, y, dev, teste, estrategia)


def _metadados(
    caminho: Path,
    y: pd.Series,
    dev: NDArray[np.intp],
    teste: NDArray[np.intp],
    estrategia: str,
) -> dict:
    """Documenta a origem e as posições exatas de cada partição."""
    return {
        "dataset_sha256": hashlib.sha256(caminho.read_bytes()).hexdigest(),
        "semente": SEMENTE,
        "estrategia_split": estrategia,
        "fracao_teste_planejada": FRACAO_TESTE,
        "atributos": list(ORDEM_EDA),
        "excluidas": ["PageValues"],
        "particoes": {
            "desenvolvimento": {"sessoes": len(dev), "compras": int(y.iloc[dev].sum())},
            "teste": {"sessoes": len(teste), "compras": int(y.iloc[teste].sum())},
        },
        "posicoes": {"desenvolvimento": dev.tolist(), "teste": teste.tolist()},
    }


def salvar_particoes(caminho: Path, saida: Path) -> None:
    """Salva DataFrames sem ajustar imputação, escala ou codificação."""
    desenvolvimento, teste, metadados = preparar_particoes(caminho)
    saida.mkdir(parents=True, exist_ok=True)
    joblib.dump(desenvolvimento, saida / "desenvolvimento.joblib")
    joblib.dump(teste, saida / "teste.joblib")
    (saida / "split.json").write_text(
        json.dumps(metadados, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    """Recebe o CSV original e o diretório de partições pela CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dados", type=Path, required=True)
    parser.add_argument("--saida", type=Path, required=True)
    args = parser.parse_args()
    salvar_particoes(args.dados, args.saida)
    print(f"Partições salvas em {args.saida}")


if __name__ == "__main__":
    main()
