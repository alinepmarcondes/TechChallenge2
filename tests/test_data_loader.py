"""Testes de leitura de arquivos CSV."""

from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.data_loader import carregar_dados


def test_carregar_csv_preserva_dados(
    tmp_path: Path, dados_validos: pd.DataFrame
) -> None:
    caminho = tmp_path / "sessoes.csv"
    dados_validos.to_csv(caminho, index=False)

    resultado = carregar_dados(caminho)

    assert_frame_equal(resultado, dados_validos)


def test_rejeitar_arquivo_inexistente(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        carregar_dados(tmp_path / "inexistente.csv")
