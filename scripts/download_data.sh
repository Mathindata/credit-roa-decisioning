#!/usr/bin/env bash
# Same as download_data.ps1, for Linux/macOS/WSL. Needs ~/.kaggle/kaggle.json.
set -euo pipefail
kaggle datasets download -d wordsforthewise/lending-club -p data
unzip -o data/lending-club.zip -d data
find data -name "accepted_2007_to_2018Q4.csv.gz" -exec mv {} data/ \; 2>/dev/null || true
echo "Ready: data/accepted_2007_to_2018Q4.csv.gz"
