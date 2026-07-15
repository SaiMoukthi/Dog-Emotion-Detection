#!/usr/bin/env bash
# Downloads the dog emotion dataset (happy / sad / angry / relaxed, 500 train +
# 100 test images per class) used to train this project's model.
# Source: https://github.com/PlumSmile/Dog-Emotion-Dataset
#
# The raw dataset is NOT committed to this repo (see .gitignore) to keep the
# repo lightweight. Run this script once before training:
#
#   bash scripts/download_dataset.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
DATASET_DIR="$PROJECT_ROOT/dataset"

if [ -d "$DATASET_DIR/train/happy" ] && [ "$(ls -A "$DATASET_DIR/train/happy" 2>/dev/null)" ]; then
  echo "Dataset already present at $DATASET_DIR — skipping download."
  exit 0
fi

TMP_DIR=$(mktemp -d)
echo "Cloning dataset into a temp folder..."
git clone --depth 1 https://github.com/PlumSmile/Dog-Emotion-Dataset.git "$TMP_DIR/repo"

mkdir -p "$DATASET_DIR/train" "$DATASET_DIR/test"
for cls in happy sad angry relaxed; do
  mkdir -p "$DATASET_DIR/train/$cls" "$DATASET_DIR/test/$cls"
  cp "$TMP_DIR/repo/Dataset/train/$cls/"* "$DATASET_DIR/train/$cls/"
  cp "$TMP_DIR/repo/Dataset/test/$cls/"* "$DATASET_DIR/test/$cls/"
done

rm -rf "$TMP_DIR"
echo "Done. Dataset is ready at $DATASET_DIR"
