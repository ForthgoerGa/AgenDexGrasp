#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
if [[ -f outputs/tabletop/env.sh ]]; then
    source outputs/tabletop/env.sh
fi
export PYTHONPATH="$(echo "$PWD"/{packages,trusted}/*/src | tr ' ' ':'):${PYTHONPATH:-}"
exec "${PY:-python3}" -B -u experiments/tabletop/viewer.py
