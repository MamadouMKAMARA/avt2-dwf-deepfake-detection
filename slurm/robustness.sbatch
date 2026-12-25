#!/bin/bash
# SLURM — robustesse E6 : prétraitement de chaque condition (tableau de jobs), puis évaluation d'un checkpoint.
# Deux étapes, choisies par STAGE :
#   1. STAGE=preprocess : un job par condition (indice 0-4), S3FD sur GPU, tous les clips.
#   2. STAGE=evaluate   : un seul job, après la fin de l'étape 1, pour le run RUN.
# Conditions : 0 tous_crf32 (compression), 1 bruit_gauss_s8, 2 bruit_gauss_s16, 3 redim_x0.5, 4 redim_x0.25.
# Usage :
#   jid=$(sbatch --parsable --array=0-4 --export=ALL,STAGE=preprocess slurm/robustness.sbatch)
#   sbatch --dependency=afterok:$jid --array=0 \
#       --export=ALL,STAGE=evaluate,MODEL=avt2_dwf,RUN=<run_name>,SEED=42,REFERENCE=vrais_h264 slurm/robustness.sbatch
#   (la condition REFERENCE, dossier data/processed/dftimit_<REFERENCE>, doit exister : elle vient de E0/E2.)
# Test à blanc (rien n'est lancé) :  DRY_RUN=1 STAGE=preprocess SLURM_ARRAY_TASK_ID=3 bash slurm/robustness.sbatch

#SBATCH --job-name=avt2-robust
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu             # à adapter à votre cluster
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=6:00:00              # prétraitement ≈ 46 min au dernier passage ; évaluation : à mesurer

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"   # lancer sbatch depuis la racine du dépôt
mkdir -p logs

PY="${PYTHON:-python}"            # PYTHON=<chemin> pour choisir l'environnement

export DATA_ROOT="${DATA_ROOT:-$PWD/data}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$PWD/outputs}"

CONDITIONS=(tous_crf32 bruit_gauss_s8 bruit_gauss_s16 redim_x0.5 redim_x0.25)
STAGE="${STAGE:?Définir STAGE=preprocess ou STAGE=evaluate}"
DATA="${DATA:-dftimit}"
RUN_CMD="${DRY_RUN:+echo}"   # DRY_RUN=1 : affiche les commandes au lieu de les lancer

case "$STAGE" in
  preprocess)
    TASK="${SLURM_ARRAY_TASK_ID:?Lancer avec sbatch --array=0-4}"
    COND="${CONDITIONS[$TASK]}"
    echo "Preprocess: data=$DATA condition=$COND | $(date)"
    # Écrit data/processed/<data>_<condition> ; les fichiers sources ne sont jamais modifiés.
    $RUN_CMD "$PY" scripts/preprocess_reencoded.py data="$DATA" +reencode="$COND"
    ;;
  evaluate)
    MODEL="${MODEL:-avt2_dwf}"
    RUN="${RUN:?Définir RUN=<run_name> (dossier sous outputs/checkpoints/)}"
    SEED="${SEED:-42}"                # le seed du run fixe le test : même valeur qu'à l'entraînement
    # REFERENCE : format d'entraînement du run (vrais_h264 pour un modèle aligné ; vide pour un modèle d'origine).
    REFERENCE="${REFERENCE-vrais_h264}"
    LIST="orig${REFERENCE:+,$REFERENCE},$(IFS=,; echo "${CONDITIONS[*]}")"
    echo "Evaluate: model=$MODEL run=$RUN seed=$SEED data=$DATA conditions=$LIST | $(date)"
    # Mêmes clips de test dans toutes les conditions ; écrit results.json et scores.csv sous
    # outputs/format_shortcut/<run>/. Le script s'arrête si les dossiers ne listent pas les mêmes clips.
    $RUN_CMD "$PY" scripts/evaluate_format_shortcut.py model="$MODEL" +run_name="$RUN" seed="$SEED" \
        data="$DATA" "+conditions=[$LIST]" model.face_transformer.pretrained=null
    ;;
  *) echo "STAGE inconnu : $STAGE" >&2; exit 2 ;;
esac
echo "End $(date)"
