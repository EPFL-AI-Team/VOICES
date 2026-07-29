#!/bin/bash
#SBATCH --job-name=voices-acoustic
#SBATCH --account=team-ai
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00

# --- Email Notifications ---
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=mark.siminszky@epfl.ch


# Activate environment
source ~/VOICES/venv/bin/activate

# Data lives on scratch — symlink vocab into dataset dir so train.py finds it
DATA_DIR="/scratch/izar/msiminsz/voices_data/processed/ljspeech"
VOCAB_SRC="/scratch/izar/msiminsz/voices_data/processed/phoneme_vocab.json"
ln -sf "$VOCAB_SRC" "$DATA_DIR/phoneme_vocab.json"

export VOICES_DATA_ROOT="$DATA_DIR"
export OMP_NUM_THREADS=4
export PYTHONPATH="$HOME/VOICES:$PYTHONPATH"

echo "Starting acoustic model training..."
echo "Data root: $VOICES_DATA_ROOT"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"

python3 ml/models/acoustic_model/train.py
