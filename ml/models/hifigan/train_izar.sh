#!/bin/bash
# HiFi-GAN vocoder training on EPFL Izar (SCITAS).
#
# Before the FIRST submit:   mkdir -p ~/VOICES/logs
# Submit:                    sbatch ml/models/hifigan/train_izar.sh
# Re-running resumes automatically from checkpoints/last.pt.
#
#SBATCH --job-name=voices-hifigan
#SBATCH --account=team-ai
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=180G
#SBATCH --gres=gpu:2
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=kiral.kranda@epfl.ch
#
# For the 4-GPU gpu-xl nodes (V100 SXM2 + NVLink, ~2x faster) instead, change:
#   --partition=gpu-xl   --gres=gpu:4   and  --nproc_per_node=4  below.

source ~/VOICES/venv/bin/activate
cd ~/VOICES

# Directory that CONTAINS LJSpeech-1.1/ (raw wavs + metadata.csv). This is RAW
# audio — distinct from the acoustic model's processed VOICES_DATA_ROOT.
export VOICES_AUDIO_ROOT="/scratch/izar/kranda/voices_data/raw"
export PYTHONPATH="$HOME/VOICES:$PYTHONPATH"
export OMP_NUM_THREADS=4

echo "Starting distributed HiFi-GAN vocoder training..."
echo "Audio root: $VOICES_AUDIO_ROOT"
nvidia-smi

# torchrun injects RANK/LOCAL_RANK/WORLD_SIZE; --nproc_per_node = #GPUs on the node.
torchrun --standalone --nproc_per_node=2 ml/models/hifigan/train_hifigan.py
