#!/bin/bash
# LIBERO-10 (no-noops) for the LIBERO recipe: download the LeRobot v2.1 dataset, convert it to v3.0, compute
# the normalization statistics with the upstream script.
#     bash scripts/prepare_data.sh [DATA_DIR]        (default: data/ in the repository)
# Needs the environment (scripts/build_env.sh) and access to the Hugging Face hub or a mirror
# (HF_ENDPOINT=https://hf-mirror.com).  Result: $DATA_DIR/libero_10_no_noops (v3.0) and
# $DATA_DIR/libero_10_no_noops_norm_stats.json -- the paths of configs/libero_t4.yaml.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
DATA="$(cd "${1:-$WXLM_ROOT/data}" && pwd)"
REPO="IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot"
UV="${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}" HF_HUB_DISABLE_PROGRESS_BARS=1
mkdir -p "$DATA"
CONVERTER="$WXLM_ROOT/vendor/lerobot/src/lerobot/datasets/v30/convert_dataset_v21_to_v30.py"
[ -f "$CONVERTER" ] || { echo "missing $CONVERTER: git clone --branch v0.4.4 https://github.com/huggingface/lerobot.git vendor/lerobot"; exit 1; }

if [ ! -f "$DATA/libero_10_no_noops/meta/info.json" ]; then
    if [ ! -d "$DATA/IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot" ] || [ -n "$(find "$DATA/IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot" -name '*.incomplete' | head -1)" ]; then
        echo "== 1/3 download $REPO ($HF_ENDPOINT)"
        "$PY" - "$REPO" "$DATA/IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot" <<'PY'
import sys, time
from huggingface_hub import snapshot_download
repo, out = sys.argv[1], sys.argv[2]
t = time.time()
snapshot_download(repo, repo_type="dataset", local_dir=out, max_workers=16,
                  allow_patterns=["*.mp4", "*.parquet", "*.jsonl", "*.json"])
n = sum(len(f) for _, _, f in __import__("os").walk(out))
print(f"downloaded {repo}: {n} files in {time.time() - t:.0f}s -> {out}")
PY
    fi
    echo "== 2/3 convert LeRobot v2.1 -> v3.0 (in place; the original is kept as *_old)"
    # LeRobot v0.4.4's converter concatenates videos with PyAV's OutputContainer.add_stream_from_template, which
    # PyAV 12-13 lack (and the training environment pins av 13.1): run it with a throwaway PyAV 19 overlay.
    # The converter resolves the dataset as <root>/<repo-id> = $DATA/IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot.
    AVDIR="${BUILD_DIR:-$HOME/.cache/wall-x-love-mcore-build}/av19"
    [ -d "$AVDIR/av" ] || "$UV" pip install --python "$PY" --no-deps --target "$AVDIR" "av==19.0.2"
    PYTHONPATH="$AVDIR" "$PY" "$CONVERTER" --repo-id "$REPO" --root "$DATA" --push-to-hub=false
    ln -sfn "IPEC-COMMUNITY/$REPO" "$DATA/libero_10_no_noops"
else
    echo "== dataset present: $DATA/libero_10_no_noops"
fi
echo "== 3/3 normalization statistics"
"$PY" "$WALLX_ROOT/scripts/compute_norm_stats.py" --train_config "$WXLM_ROOT/configs/libero_t4.yaml" \
    --data_root "$DATA/libero_10_no_noops" --output_path "$DATA/libero_10_no_noops_norm_stats.json"
echo "done: $DATA/libero_10_no_noops (v3.0) + libero_10_no_noops_norm_stats.json"
echo "(the v2.1 original is kept as $DATA/IPEC-COMMUNITY/${REPO#*/}_old; delete it to free ~600 MB)"
