#!/usr/bin/env bash
# Run one full experiment from a config: generate -> train -> benchmark -> summary.
#
# usage: ./scripts/experiment.sh configs/experiments/<version>.conf "notes" [train_file]
#
# The version name is the config's filename, e.g. v12_bigger_net.conf -> v12_bigger_net.
# Everything lands under that name:
#   models/<version>/<version>_1.nn     untrained network
#   models/<version>/trained.nn         trained network
#   benchmarks/logs/<version>.csv       per-epoch learning curve
#   benchmarks/RESULTS.md, results.csv  new results row
set -eu

cd "$(dirname "$0")/.."

if [ $# -lt 1 ] || [ $# -gt 3 ]; then
    echo "usage: $0 CONFIG.conf [\"notes\"] [train_file]" >&2
    exit 84
fi

config="$1"
notes="${2:-}"
train="${3:-tests/train.txt}"
version="$(basename "$config" .conf)"
dir="models/$version"

if [ ! -f "$config" ]; then
    echo "Config not found: $config" >&2
    exit 84
fi
if [ ! -f "$train" ]; then
    echo "Training file not found: $train (run ./scripts/make_datasets.sh)" >&2
    exit 84
fi
if [ -e "$dir" ]; then
    echo "$dir already exists: pick a new version name or delete it first" >&2
    exit 84
fi

make -s

./my_torch_generator --out "$dir" "$config" 1
./my_torch_benchmark --train "$train" --save "$dir/trained.nn" \
    "$dir/${version}_1.nn" "$version" "$notes"

log="benchmarks/logs/$version.csv"
echo
echo "== $version"
awk -F, 'NR > 1 && (best == "" || $3 < best) { best = $3; epoch = $1 }
         END { printf "best test_loss: %s at epoch %s\n", best, epoch }' "$log"
tail -n 1 "$log" | awk -F, '{ printf "final epoch %s: check/nothing %s%%  full %s%%  full+color %s%%\n", $1, $4, $5, $6 }'
./scripts/plot.py
echo
echo "If this beats your current model:  cp $dir/trained.nn my_torch_network.nn"
