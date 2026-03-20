#!/usr/bin/env bash
# Download FastVideo Wan synthetic latent dataset (Wan-Syn 77×448×832, ~600k samples).
# Usage:
#   ./scripts/download_wan_syn_dataset.sh
#   ./scripts/download_wan_syn_dataset.sh /data/wan_syn
#   OUTPUT_DIR=/data/wan_syn ./scripts/download_wan_syn_dataset.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${1:-${OUTPUT_DIR:-${SCRIPT_DIR}/../data/Wan-Syn_77x448x832_600k}}"
REPO_ID="${REPO_ID:-FastVideo/Wan-Syn_77x448x832_600k}"

exec python3 "${SCRIPT_DIR}/download_wan_syn_dataset.py" \
  --repo-id "${REPO_ID}" \
  --output-dir "${OUTPUT_DIR}"
