#!/usr/bin/env bash
# Sweeps all implementations over a range of N, collects per-step timing.
# Writes one CSV per implementation into results/.
# Then writes results/summary.csv with avg step time per (impl, N).
#
# Usage: bash benchmark.sh [steps]   (default 50 steps per run)

set -e

BINARY="./build/final_project"
STEPS="${1:-50}"
OUTDIR="results"

# N values to test — remove large ones for slow CPU impls below
ALL_N=(256 512 1024 2048 4096 8192 16384)
CPU_MAX_N=4096   # brute-force CPU is O(n^2); skip beyond this

IMPLS=(cpu bh-cpu gpu-naive gpu-tiled bh-gpu)

mkdir -p "$OUTDIR"

# per-implementation raw CSVs
for impl in "${IMPLS[@]}"; do
    outfile="$OUTDIR/${impl}.csv"
    first=1

    for n in "${ALL_N[@]}"; do
        if [[ ( "$impl" == "cpu" ) && "$n" -gt "$CPU_MAX_N" ]]; then
            echo "Skipping $impl  n=$n  (O(n²) too slow)"
            continue
        fi

        echo "Running  impl=$impl  n=$n  steps=$STEPS ..."
        raw=$("$BINARY" --impl="$impl" --no-gui --steps="$STEPS" --n="$n" --profile 2>/dev/null)

        if [[ $first -eq 1 ]]; then
            # Write header (first non-comment line)
            echo "$raw" | grep -v '^#' | head -1 > "$outfile"
            first=0
        fi

        # Append data rows (skip header + comment lines)
        echo "$raw" | grep -v '^#' | tail -n +2 >> "$outfile"
    done

    echo "  -> $outfile"
done

# summary CSV: avg total-step time per (impl, N)
# Each impl prints different columns, so we sum the numeric cols after col 3.
SUMMARY="$OUTDIR/summary.csv"
echo "impl,n,avg_step_ms" > "$SUMMARY"

for impl in "${IMPLS[@]}"; do
    infile="$OUTDIR/${impl}.csv"
    [[ -f "$infile" ]] || continue

    # awk: skip header, group by (impl, n), sum all columns from col 4 onward,
    # then divide by row count to get avg total-step time.
    awk -F',' 'NR==1{next}
    {
        key = $1 "," $2
        for (i=4; i<=NF; i++) sum[key] += $i
        cnt[key]++
    }
    END {
        for (k in cnt) printf "%s,%.3f\n", k, sum[k]/cnt[k]
    }' "$infile" >> "$SUMMARY"
done

# Sort by impl then n
{ head -1 "$SUMMARY"; tail -n +2 "$SUMMARY" | sort -t',' -k1,1 -k2,2n; } > "${SUMMARY}.tmp"
mv "${SUMMARY}.tmp" "$SUMMARY"

echo ""
echo "Done. Summary:"
cat "$SUMMARY"
