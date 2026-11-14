"""CLI de treinamento do baseline."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.model_selection import (
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_score,
)

from .data_loader import carregar_dados
from .data_validation import TARGET, converter_binario, validar_dados
from .dataset_split import FRACAO_TESTE, ORDEM_EDA, SEMENTE, dividir_sessoes
from .model_trainer import LIMIAR, avaliar_baseline, treinar_baseline


def main() -> None:
    """Treina o pipeline e salva os artefatos no diretório informado."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dados", type=Path, required=True, help="CSV das sessões")
    parser.add_argument("--saida", type=Path, required=True, help="Diretório de saída")
    parser.add_argument(
        "--avaliar-teste", action="store_true",
        help="Calcula métricas no teste reservado para a avaliação final",
    )
    args = parser.parse_args()

    dados = carregar_dados(args.dados)
    validar_dados(dados)
    X = dados.loc[:, list(ORDEM_EDA)]
    y = converter_binario(dados[TARGET]).astype("int64")
    dev, teste, estrategia = dividir_sessoes(X, y)
    pipeline = treinar_baseline(X.iloc[dev], y.iloc[dev])

    X_dev, y_dev = X.iloc[dev], y.iloc[dev]
    grupos_dev = pd.util.hash_pandas_object(X_dev, index=False)
    if grupos_dev.duplicated().any():
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
        grupos_cv = grupos_dev
    else:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
        grupos_cv = None
    ap = cross_val_score(
        pipeline, X_dev, y_dev, groups=grupos_cv, cv=cv,
        scoring="average_precision", error_score="raise",
    )

    relatorio = {
        "validacao": {
            "estrategia": type(cv).__name__,
            "average_precision_por_fold": ap.tolist(),
            "average_precision_media": float(ap.mean()),
            "average_precision_desvio": float(ap.std()),
            "referencia_ap_constante": float(y_dev.mean()),
        },
        "dataset_sha256": hashlib.sha256(args.dados.read_bytes()).hexdigest(),
        "versoes": {"pandas": pd.__version__, "scikit_learn": sklearn.__version__},
        "semente": SEMENTE,
        "estrategia_split": estrategia,
        "fracao_teste_planejada": FRACAO_TESTE,
        "limiar": LIMIAR,
        "atributos": list(ORDEM_EDA),
        "excluidas": ["PageValues"],
        "parametros_modelo": pipeline.named_steps["modelo"].get_params(),
        "particoes": {
            "desenvolvimento": {"sessoes": len(dev), "compras": int(y.iloc[dev].sum())},
            "teste": {"sessoes": len(teste), "compras": int(y.iloc[teste].sum())},
        },
    }
    if args.avaliar_teste:
        relatorio["metricas_teste"] = avaliar_baseline(
            pipeline, X.iloc[teste], y.iloc[teste]
        )

    args.saida.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, args.saida / "baseline.joblib")
    caminho_relatorio = args.saida / "metricas.json"
    caminho_relatorio.write_text(json.dumps(relatorio, indent=2) + "\n", encoding="utf-8")
    print(f"Pipeline e relatório salvos em {args.saida}")


if __name__ == "__main__":
    main()
