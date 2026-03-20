#!/usr/bin/env python3
"""Download FastVideo Wan synthetic latent dataset from Hugging Face Hub.

Equivalent to FastVideo's:
  python scripts/huggingface/download_hf.py \\
    --repo_id FastVideo/Wan-Syn_77x448x832_600k \\
    --local_dir <dir> \\
    --repo_type dataset

Requires: pip install huggingface_hub
Optional: HF_TOKEN if the dataset requires auth (usually public).
"""

from __future__ import annotations

import argparse
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="Download Wan-Syn latent dataset for FastVideo DMD training.")
    parser.add_argument(
        "--repo-id",
        default="FastVideo/Wan-Syn_77x448x832_600k",
        help="Hugging Face dataset repo id",
    )
    parser.add_argument(
        "--output-dir",
        default="./data/Wan-Syn_77x448x832_600k",
        help="Local directory to store the dataset (created if missing)",
    )
    args = parser.parse_args()

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("Missing dependency: huggingface_hub\n  pip install huggingface_hub", file=sys.stderr)
        return 1

    print(f"Downloading dataset {args.repo_id!r} -> {args.output_dir!r} ...")
    snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        local_dir=args.output_dir,
        local_dir_use_symlinks=False,
        resume_download=True,
    )
    print("Done.")
    print(f"Set DATA_DIR={args.output_dir!r} when running run_wan_t2v_1.3b_dmd_mpi.sh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
