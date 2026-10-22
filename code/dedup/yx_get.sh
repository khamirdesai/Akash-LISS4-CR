#!/bin/bash
# usage: OUT=<dir> yx_get.sh <index> <archive path>   downloads one shard position file to <dir>/<index>.npy
# e.g.:  awk '{print NR" "$0}' pool_yx_list.txt | OUT=yx_pool xargs -P 16 -n 2 ./yx_get.sh
out="${OUT:-yx}/$1.npy"; mkdir -p "${OUT:-yx}"; [ -s "$out" ] && exit 0
curl -sSL --retry 4 -m 120 -o "$out" "https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/resolve/main/$2" || echo "FAIL $1"
