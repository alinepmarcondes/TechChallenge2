"""CLI de treinamento do baseline a partir do CSV original."""

import argparse
from pathlib import Path

from .prepare_data import preparar_particoes
from .train import executar_treinamento


def main() -> None:
    """Executa preparação e treinamento, preservando os argumentos da CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dados", type=Path, required=True, help="CSV das sessões")
    parser.add_argument("--saida", type=Path, required=True, help="Diretório de saída")
    parser.add_argument(
        "--avaliar-teste",
        action="store_true",
        help="Calcula métricas no teste reservado para a avaliação final",
    )
    args = parser.parse_args()
    desenvolvimento, teste, metadados = preparar_particoes(args.dados)
    executar_treinamento(
        desenvolvimento,
        metadados,
        args.saida,
        teste=teste if args.avaliar_teste else None,
    )
    print(f"Pipeline e relatório salvos em {args.saida}")


if __name__ == "__main__":
    main()
