#!/usr/bin/env bash
set -euo pipefail
root=/Data/anas-imagenette-20261125
mkdir -p "$root/data" "$root/scheduler"
export PYTHONNOUSERSITE=1
if [[ ! -f "$root/runtime-ready" ]]; then
    ssh -o BatchMode=yes -o ConnectTimeout=15 gardon 'tar -C /Data/anas-cifar100-20261122 -cf - venv' | tar -C "$root" -xf -
    "$root/venv/bin/python" -c 'import torch, torchvision; assert torch.__version__ == "2.8.0+cu128"; print(torch.__version__, torchvision.__version__)'
    touch "$root/runtime-ready"
fi
archive="$root/data/imagenette2-320.tgz"
if [[ ! -f "$root/archive-ready" ]]; then
    curl --fail --location --retry 3 --output "$archive.part" https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz
    echo "3df6f0d01a2c9592104656642f5e78a3  $archive.part" | md5sum --check
    mv "$archive.part" "$archive"
    tar -xzf "$archive" -C "$root/data"
    touch "$root/archive-ready"
fi
date -u +%FT%TZ > "$root/setup-ready"
echo 'Pinned runtime and checksum-verified Imagenette archive are ready.'
