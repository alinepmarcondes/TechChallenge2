"""Garante que o teste reservado só seja usado com o protocolo congelado."""

import hashlib
from pathlib import Path
from unittest.mock import patch

import pytest

from src import evaluate_final as final


def test_rejeitar_limiar_alterado(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(final, "LIMIAR", 0.3)
    with pytest.raises(ValueError, match="limiar"):
        final.validar_referencias()


def test_verificar_antes_de_carregar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    arquivo = tmp_path / "teste.joblib"
    arquivo.write_bytes(b"original")
    monkeypatch.setattr(
        final, "REFERENCIAS", {arquivo: hashlib.sha256(b"original").hexdigest()}
    )
    final.validar_referencias()
    arquivo.write_bytes(b"alterado")
    with (
        patch.object(final.joblib, "load") as carregar,
        pytest.raises(ValueError, match="SHA-256"),
    ):
        final.avaliar()
    carregar.assert_not_called()
