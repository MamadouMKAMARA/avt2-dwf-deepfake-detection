#!/bin/bash
# SLURM — évaluation test 1:1 (protocole Table II) d'un checkpoint.
# Usage :
#   sbatch --export=ALL,MODEL=avt2_dwf,RUN=avt2_dwf_grouped_imagenet_frozen slurm/evaluate.sbatch
#   (MODEL = même config qu'à l'entraînement ; RUN = run_name du checkpoint ; GROUP doit
#    matcher le split d'entraînement pour retrouver le même test set.)

#SBATCH --job-name=avt2-eval
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=gpu             # à adapter à votre cluster
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"   # lancer sbatch depuis la racine du dépôt
mkdir -p logs

PY="${PYTHON:-python}"            # PYTHON=<chemin> pour choisir l'environnement

export DATA_ROOT="${DATA_ROOT:-$PWD/data}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$PWD/outputs}"

MODEL="${MODEL:-avt2_dwf_small}"
RUN="${RUN:?Définir RUN=<run_name> (dossier sous outputs/checkpoints/)}"
GROUP="${GROUP:-true}"
DATA="${DATA:-dftimit}"     # dataset à évaluer (ex. dfdc pour du CROSS-dataset)
CROSS="${CROSS:-false}"     # true => tout le dataset comme set d'éval (train=val=0, test=1.0)
# Éval CROSS-dataset (modèle entraîné sur A, testé sur tout B) :
#   sbatch --export=ALL,MODEL=avt2_dwf,RUN=avt2_dwf_grouped_imagenet_lr2e-5,DATA=dfdc,GROUP=false,CROSS=true slurm/evaluate.sbatch
RATIOS=""
[ "$CROSS" = "true" ] && RATIOS="data.train_split=0 data.val_split=0 data.test_split=1.0"
echo "Eval: model=$MODEL | run=$RUN | data=$DATA | group=$GROUP | cross=$CROSS | $(date)"

# pretrained=null : le checkpoint fournit déjà tous les poids (pas de re-download ImageNet).
"$PY" scripts/evaluate.py model="$MODEL" +run_name="$RUN" data="$DATA" \
    data.group_split="$GROUP" model.face_transformer.pretrained=null $RATIOS

echo "End $(date)"
