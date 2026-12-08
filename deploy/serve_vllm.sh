#!/usr/bin/env bash
#
# Lance le serveur d'inférence vLLM avec une API compatible OpenAI.
#
# Prérequis (environnement SÉPARÉ du reste du projet, voir docs/notes_techniques.md) :
#   python -m venv ~/venv-vllm
#   source ~/venv-vllm/bin/activate
#   pip install vllm
#
# Utilisation :
#   bash deploy/serve_vllm.sh
#   MODEL_DIR=/chemin/vers/merged_model PORT=8000 bash deploy/serve_vllm.sh

set -euo pipefail

MODEL_DIR="${MODEL_DIR:-$HOME/NexaSupport/outputs/merged_model}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"

if [ ! -d "$MODEL_DIR" ]; then
    echo "Erreur : modèle introuvable dans $MODEL_DIR" >&2
    echo "Lancez d'abord notebooks/03_fusion_export.ipynb, ou passez MODEL_DIR=..." >&2
    exit 1
fi

echo "Modèle   : $MODEL_DIR"
echo "Port     : $PORT"
echo "Contexte : $MAX_MODEL_LEN tokens"
echo

# --dtype bfloat16        : le modèle fusionné est sauvegardé en BF16
# --max-model-len 4096    : au-delà, la KV cache ne tient plus sur 16 Go
# --gpu-memory-utilization: laisse 10 % de VRAM libre pour éviter l'OOM
# --served-model-name     : nom utilisé dans le champ "model" des requêtes
python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_DIR" \
    --served-model-name nexa-support \
    --dtype bfloat16 \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization 0.90 \
    --host 0.0.0.0 \
    --port "$PORT"
