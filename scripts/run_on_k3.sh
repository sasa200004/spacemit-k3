#!/bin/sh
set -eu

stamp=$(date -u +%Y%m%dT%H%M%SZ)
out="results/$stamp"
mkdir -p "$out"

{
    uname -a
    gcc --version | head -n 1
    sed -n '1,40p' /proc/cpuinfo
} >"$out/system.txt"

make k3
python3 -m unittest discover -s tests -v >"$out/reference-tests.txt" 2>&1
python3 -m reference.ozaki1_ref --size 8 --slices 8 --phi 4 --split nearest >"$out/ozaki1-reference.txt"
python3 -m experiments.ozaki1_sweep --size 8 --slices 7,8,9 --phis 0,4 --seeds 1 \
    --output "$out/ozaki1-sweep.csv"
python3 -m reference.ozaki2_ref --size 8 --moduli 14 --seed 1 >"$out/reference-sample.txt"

ai ./build/ozaki_ime_probe --repeats 100000000 >"$out/ime-single.csv"

ai sh -c '
    out=$1
    i=0
    while [ "$i" -lt 8 ]; do
        ./build/ozaki_ime_probe --repeats 100000000 >"$out/ime-worker-$i.csv" &
        i=$((i + 1))
    done
    wait
' sh "$out"

echo "results written to $out"
