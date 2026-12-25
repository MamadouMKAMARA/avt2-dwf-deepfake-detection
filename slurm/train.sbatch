#!/bin/bash
# SLURM — entraînement AVT²-DWF (GPU), reprise sur checkpoint.
# Lancer depuis la racine du dépôt :   sbatch slurm/train.sbatch
# Suivre :                     squeue -u $USER ; tail -f logs/avt2-train_<jobid>.out
#
# Durée limitée : pour enchaîner (chaque segment reprend le dernier checkpoint) :
#   jid=$(sbatch --parsable slurm/train.sbatch)
#   for i in 1 2 3; do jid=$(sbatch --parsable --dependency=afterany:$jid slurm/train.sbatch); done

#SBATCH --job-name=avt2-train
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=gpu             # à adapter à votre cluster
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8           # DataLoader multimodal
#SBATCH --mem=32G
#SBATCH --time=24:00:00             # au-delà : enchaîner (ci-dessus)

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"   # lancer sbatch depuis la racine du dépôt
mkdir -p logs

PY="${PYTHON:-python}"            # PYTHON=<chemin> pour choisir l'environnement

export DATA_ROOT="${DATA_ROOT:-$PWD/data}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$PWD/outputs}"

echo "Job $SLURM_JOB_ID on $(hostname) — start $(date)"
"$PY" -c "import torch; print('cuda:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no gpu')"

# Config / batch / epochs / split / pretraining paramétrables :
#   sbatch slurm/train.sbatch                                          -> small, batch 8, GROUPÉ, from-scratch
#   sbatch --export=ALL,MODEL=avt2_dwf_small,GROUP=false slurm/train.sbatch          -> split LEAKY
#   sbatch --export=ALL,MODEL=avt2_dwf,BATCH=4,PRETRAINED=imagenet,FREEZE=true slurm/train.sbatch
#       -> config papier (ViT-B), backbone visage init ImageNet + GELÉ (Option B)
#   sbatch --export=ALL,MODEL=avt2_dwf,BATCH=4,PRETRAINED=imagenet,FREEZE=false,LR=2e-5 slurm/train.sbatch
#       -> FULL FINE-TUNING (backbone dégelé) : lr bas obligatoire (sinon transfert négatif)
# run_name reflète la variante => checkpoints séparés (pas de collision de reprise).
MODEL="${MODEL:-avt2_dwf_small}"
BATCH="${BATCH:-8}"
EPOCHS="${EPOCHS:-50}"
GROUP="${GROUP:-true}"
PRETRAINED="${PRETRAINED:-null}"   # null | imagenet
FREEZE="${FREEZE:-false}"          # true => gèle le backbone ViT (entraîne pos_embed + DWF + classif + audio)
LR="${LR:-}"                       # vide => lr de la config (1e-4) ; sinon override (ex. 2e-5 en full fine-tuning)
if [ "$GROUP" = "true" ]; then RUN="${MODEL}_grouped"; else RUN="${MODEL}_leaky"; fi
[ "$PRETRAINED" != "null" ] && RUN="${RUN}_${PRETRAINED}"
[ "$FREEZE" = "true" ] && RUN="${RUN}_frozen"
LR_OVERRIDE=""
if [ -n "$LR" ]; then LR_OVERRIDE="training.optimizer.lr=$LR"; RUN="${RUN}_lr${LR}"; fi
echo "Model: $MODEL | batch=$BATCH | epochs=$EPOCHS | group=$GROUP | pretrained=$PRETRAINED | freeze=$FREEZE | lr=${LR:-default} | run=$RUN"
"$PY" scripts/train.py model="$MODEL" +run_name="$RUN" \
    data.group_split="$GROUP" data.batch_size="$BATCH" training.epochs="$EPOCHS" \
    model.face_transformer.pretrained="$PRETRAINED" training.freeze_face_backbone="$FREEZE" $LR_OVERRIDE

echo "End $(date)"
