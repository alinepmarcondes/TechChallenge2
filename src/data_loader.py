"""Leitura do CSV de sessões de navegação."""

from pathlib import Path

import pandas as pd


def carregar_dados(caminho: Path) -> pd.DataFrame:
    """Carrega o dataset de sessões a partir de um arquivo CSV.

    Args:
        caminho: Caminho para o arquivo CSV.

    Returns:
        Dados originais, sem tratamento ou exclusão de colunas.

    Raises:
        FileNotFoundError: Se o caminho não apontar para um arquivo.
    """
    if not caminho.is_file():
        raise FileNotFoundError(f"Arquivo de dados não encontrado: {caminho}")

    return pd.read_csv(caminho)
