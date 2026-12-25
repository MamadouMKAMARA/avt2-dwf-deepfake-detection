#!/bin/bash
# SLURM — prétraitement AVT²-DWF (S3FD sur GPU + MFCC).
# Run complet DF-TIMIT (1070 clips).
#
# Lancer depuis la racine du dépôt :   sbatch slurm/preprocess.sbatch
# Suivre :                     squeue -u $USER   ;   tail -f logs/avt2-preprocess_<jobid>.out

#SBATCH --job-name=avt2-preprocess
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=gpu             # à adapter à votre cluster
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8           # lecture frames + features
#SBATCH --mem=32G
#SBATCH --time=6:00:00              # run complet ≈ 1h30 sur GPU ; marge

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"   # lancer sbatch depuis la racine du dépôt
mkdir -p logs

PY="${PYTHON:-python}"            # PYTHON=<chemin> pour choisir l'environnement

export DATA_ROOT="${DATA_ROOT:-$PWD/data}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$PWD/outputs}"

echo "Job $SLURM_JOB_ID on $(hostname) — start $(date)"
"$PY" -c "import torch; print('cuda:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no gpu')"

# Dataset + cap paramétrables :
#   sbatch slurm/preprocess.sbatch                                   -> dftimit, tous les clips
#   sbatch --export=ALL,DATA=dfdc slurm/preprocess.sbatch            -> DFDC (labels via metadata.json)
#   sbatch --export=ALL,DATA=dfdc,MAX_CLIPS=2000 slurm/preprocess.sbatch  -> sous-ensemble équilibré
DATA="${DATA:-dftimit}"
MAX_CLIPS="${MAX_CLIPS:-}"
EXTRA=""
[ -n "$MAX_CLIPS" ] && EXTRA="data.max_clips=$MAX_CLIPS"
echo "Preprocessing: data=$DATA ${EXTRA:-(tous les clips)}"
"$PY" scripts/preprocess.py data="$DATA" $EXTRA

echo "End $(date)"
