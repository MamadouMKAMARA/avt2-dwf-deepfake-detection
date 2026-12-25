#!/bin/bash
# SLURM — ablations E2/E3 : tableau de jobs variantes x graines (entraînement puis évaluation).
# Indice du tableau = variante * 3 + graine ; variantes : 0 dwf, 1 face_only, 2 audio_only, 3 concat ;
# graines : 0 -> 42, 1 -> 1, 2 -> 2.
#   E2 (3 graines du modèle complet) :  sbatch --array=0-2  ...
#   E3 (les 3 autres variantes)       :  sbatch --array=3-11 ...   (ou 0-11 pour tout refaire)
# Usage (PROCESSED = dossier prétraité ; DATA = dftimit par défaut, fakeavceleb pour E4) :
#   sbatch --array=3-11%4 --export=ALL,PROCESSED=data/processed/dftimit_vrais_h264 slurm/ablation.sbatch
#   sbatch --array=0-11%4 --export=ALL,DATA=fakeavceleb,PROCESSED=data/processed/fakeavceleb slurm/ablation.sbatch
# Test à blanc (rien n'est lancé) :  DRY_RUN=1 SLURM_ARRAY_TASK_ID=4 bash slurm/ablation.sbatch

#SBATCH --job-name=avt2-ablation
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu             # à adapter à votre cluster
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-11%4              # 4 jobs à la fois au plus ; remplacer à l'appel avec --array

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"   # lancer sbatch depuis la racine du dépôt
mkdir -p logs

PY="${PYTHON:-python}"            # PYTHON=<chemin> pour choisir l'environnement

export DATA_ROOT="${DATA_ROOT:-$PWD/data}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$PWD/outputs}"

VARIANTS=(avt2_dwf face_only audio_only concat)
SEEDS=(42 1 2)
TASK="${SLURM_ARRAY_TASK_ID:?Lancer avec sbatch --array=<indices>}"
MODEL="${VARIANTS[$((TASK / 3))]}"
SEED="${SEEDS[$((TASK % 3))]}"

DATA="${DATA:-dftimit}"
PROCESSED="${PROCESSED:?Définir PROCESSED=<dossier prétraité>, ex. data/processed/dftimit_vrais_h264}"
TAG="${TAG:-abl}"
RUN="${TAG}_${DATA}_${MODEL}_s${SEED}"
RUN_CMD="${DRY_RUN:+echo}"   # DRY_RUN=1 : affiche les commandes au lieu de les lancer

echo "Job ${SLURM_JOB_ID:-local} task=$TASK | model=$MODEL seed=$SEED data=$DATA | processed=$PROCESSED | run=$RUN | $(date)"

# Recette de juin inchangée pour toutes les variantes (ImageNet, fine-tuning complet, lr 2e-5, batch 4).
# audio_only ne construit pas l'encodeur visage : le réglage `pretrained` n'y change rien.
$RUN_CMD "$PY" scripts/train.py model="$MODEL" +run_name="$RUN" seed="$SEED" data="$DATA" \
    data.processed_root="$PROCESSED" data.batch_size=4 training.optimizer.lr=2e-5 \
    model.face_transformer.pretrained=imagenet

# Évaluation : mêmes seed et dossier prétraité que l'entraînement (le seed fixe le test). pretrained=null :
# le checkpoint contient tous les poids. Écrit l'intervalle par locuteur et les scores par clip dans le registre.
$RUN_CMD "$PY" scripts/evaluate.py model="$MODEL" +run_name="$RUN" seed="$SEED" data="$DATA" \
    data.processed_root="$PROCESSED" model.face_transformer.pretrained=null

# Règle d'arrêt E3 : audio_only sur DF-TIMIT au-dessus de 0,60 d'AUC test = fuite à chercher
# avant de continuer (voir docs/experiments.md).
echo "End $(date)"
