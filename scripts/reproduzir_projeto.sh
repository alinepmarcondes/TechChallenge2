#!/usr/bin/env bash
# Entrada pública para o avaliador. Não usa configurações locais da AWS.
set -euo pipefail
cd "$(dirname "$0")/.."
exec bash scripts/validar_integracao.sh --uci
