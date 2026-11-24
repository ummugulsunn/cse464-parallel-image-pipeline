#!/bin/bash
# Byte-by-byte comparison of every parallel output with the serial output.
B=${BUILD:-../build}; T=$(mktemp -d); ok=0; bad=0
for img in ../images/input_4k.jpg ../images/my_photo.jpg; do
  [ -f "$img" ] || { echo "skip $img (not found)"; continue; }
  $B/serial_pipeline $img $T/ref.png > /dev/null
  for p in 1 2 3 4 5 7 8; do
    for s in static dynamic; do
      $B/openmp_pipeline $img $p $s $T/o.png > /dev/null
      if cmp -s $T/ref.png $T/o.png; then ok=$((ok+1)); else bad=$((bad+1)); echo "DIFF openmp $p $s $img"; fi
    done
    mpirun --oversubscribe -n $p $B/mpi_pipeline $img $T/m.png > /dev/null
    if cmp -s $T/ref.png $T/m.png; then ok=$((ok+1)); else bad=$((bad+1)); echo "DIFF mpi $p $img"; fi
  done
done
echo "identical: $ok  different: $bad"; rm -rf "$T"
