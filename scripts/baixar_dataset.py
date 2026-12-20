"""Recupera a versão pública da UCI sem substituir um CSV local divergente."""

import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

URL = (
    "https://archive.ics.uci.edu/static/public/468/"
    "online+shoppers+purchasing+intention+dataset.zip"
)
CSV = Path("data/raw/online_shoppers_intention.csv")
SHA256 = "b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9"
LIMITE = 5_000_000


def validar(conteudo: bytes) -> None:
    """Exige exatamente a versão usada no treinamento de referência."""
    if hashlib.sha256(conteudo).hexdigest() != SHA256:
        raise ValueError("SHA-256 divergente. Confira a versão do dataset da UCI.")


def baixar() -> bytes:
    """Lê somente o membro esperado, com limites para ZIP e CSV."""
    with urlopen(URL, timeout=60) as resposta:
        arquivo = resposta.read(LIMITE + 1)
    if len(arquivo) > LIMITE:
        raise ValueError("ZIP maior que o limite esperado.")
    with ZipFile(BytesIO(arquivo)) as pacote:
        if pacote.namelist().count(CSV.name) != 1:
            raise ValueError(
                "O ZIP precisa conter exatamente um CSV com o nome esperado."
            )
        with pacote.open(CSV.name) as entrada:
            return entrada.read(LIMITE + 1)


def recuperar(destino: Path = CSV) -> None:
    """Valida antes de gravar e preserva arquivos existentes."""
    if destino.exists():
        validar(destino.read_bytes())
        return
    conteudo = baixar()
    validar(conteudo)
    destino.parent.mkdir(parents=True, exist_ok=True)
    with destino.open("xb") as arquivo:
        arquivo.write(conteudo)


if __name__ == "__main__":
    try:
        recuperar()
    except (OSError, ValueError, BadZipFile) as erro:
        raise SystemExit(
            f"Falha ao recuperar o dataset da UCI ({URL}): {erro}"
        ) from erro
    print("CSV validado por SHA-256", SHA256)
