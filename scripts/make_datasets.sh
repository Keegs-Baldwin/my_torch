#!/usr/bin/env bash
set -eu

cd "$(dirname "$0")/.."

OUT_DIR="tests"
TRAIN_FILE="$OUT_DIR/train.txt"
TEST_FILE="$OUT_DIR/test.txt"
SAMPLES_PER_CLASS="${1:-2000}"
TEST_SAMPLES_PER_CLASS="${2:-500}"

mkdir -p "$OUT_DIR"
> "$TRAIN_FILE"
> "$TEST_FILE"

tmp_file=$(mktemp)
trap 'rm -f "$tmp_file"' EXIT

for category in nothing check checkmate; do
    total=$((SAMPLES_PER_CLASS + TEST_SAMPLES_PER_CLASS))
    # Deduplicate on board + side to move so no position lands in both train and test
    cat data/"$category"/*.txt | sort -u -k1,2 | shuf -n "$total" > "$tmp_file"
    if [ "$(wc -l < "$tmp_file")" -lt "$total" ]; then
        echo "Not enough unique '$category' boards for $total samples" >&2
        exit 84
    fi

    head -n "$SAMPLES_PER_CLASS" "$tmp_file" >> "$TRAIN_FILE"
    tail -n "$TEST_SAMPLES_PER_CLASS" "$tmp_file" >> "$TEST_FILE"
done

shuf "$TRAIN_FILE" -o "$TRAIN_FILE"
shuf "$TEST_FILE" -o "$TEST_FILE"

echo "Created $TRAIN_FILE ($(wc -l < "$TRAIN_FILE") lines) and $TEST_FILE ($(wc -l < "$TEST_FILE") lines)"
