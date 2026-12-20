#!/usr/bin/env bash
# Entrada pública para o avaliador. Não usa configurações locais da AWS.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  "") exec bash scripts/validar_integracao.sh --uci ;;
  --avaliar-final) exec bash scripts/validar_integracao.sh --uci-final ;;
  *) echo "Uso: bash scripts/reproduzir_projeto.sh [--avaliar-final]" >&2; exit 2 ;;
esac
