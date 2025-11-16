#!/usr/bin/env bash
# Helper script to download FER2013 from Kaggle using kaggle CLI.
# You must configure kaggle CLI with your API token first (place kaggle.json in ~/.kaggle).
set -e
mkdir -p data
echo "Downloading FER2013 from Kaggle..."
kaggle datasets download -d beluga/fer2013 -f fer2013.csv -p data --unzip
echo "Downloaded to data/fer2013.csv"
