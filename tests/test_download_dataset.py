"""Testa a recuperação sem rede e sem depender de dados locais."""

import hashlib
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import BadZipFile, ZipFile

import pytest

from scripts import baixar_dataset as uci


def pacote(nome: str, dados: bytes) -> BytesIO:
    """Simula a resposta HTTP da UCI."""
    resposta = BytesIO()
    with ZipFile(resposta, "w") as zipfile:
        zipfile.writestr(nome, dados)
    resposta.seek(0)
    return resposta


def test_download_e_reuso(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    destino = tmp_path / uci.CSV
    dados = b"csv"
    monkeypatch.setattr(uci, "SHA256", hashlib.sha256(dados).hexdigest())
    with patch.object(
        uci, "urlopen", return_value=pacote(uci.CSV.name, dados)
    ) as abrir:
        uci.recuperar(destino)
        uci.recuperar(destino)
    abrir.assert_called_once_with(uci.URL, timeout=60)
    assert destino.read_bytes() == dados


def test_preservar_divergente(tmp_path: Path) -> None:
    destino = tmp_path / "local.csv"
    destino.write_bytes(b"original")
    with (
        patch.object(uci, "urlopen") as abrir,
        pytest.raises(ValueError, match="SHA-256"),
    ):
        uci.recuperar(destino)
    abrir.assert_not_called()
    assert destino.read_bytes() == b"original"


@pytest.mark.parametrize(
    ("resposta", "erro"),
    [
        (BytesIO(b"invalido"), BadZipFile),
        (pacote("../outro.csv", b"x"), ValueError),
        (pacote(uci.CSV.name, b"divergente"), ValueError),
    ],
)
def test_recusar_download(
    tmp_path: Path, resposta: BytesIO, erro: type[Exception]
) -> None:
    with patch.object(uci, "urlopen", return_value=resposta), pytest.raises(erro):
        uci.recuperar(tmp_path / uci.CSV)
    assert not list(tmp_path.iterdir())
