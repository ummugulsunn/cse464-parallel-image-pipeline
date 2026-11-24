#!/bin/bash
# Benchmark: serial, OpenMP (static/dynamic) and MPI with 1/2/4/8 workers.
# Each configuration is run REPS times; every run already averages 5 timed iterations.
set -e
B=${BUILD:-../build}
IMG=${1:-../images/input_4k.jpg}
TAG=${2:-4k}
REPS=${REPS:-5}
OUT=results_${TAG}.csv
echo "rep,version,workers,schedule,pre_ms,proc_ms,post_ms,comm_ms,total_ms" > $OUT
for r in $(seq 1 $REPS); do
  $B/serial_pipeline $IMG /tmp/o_serial.png | awk -F, -v r=$r '/^CSV/{print r","$2","$3","$4","$5","$6","$7",0,"$8}' >> $OUT
  for p in 1 2 4 8; do
    for s in static dynamic; do
      $B/openmp_pipeline $IMG $p $s /tmp/o_omp.png | awk -F, -v r=$r '/^CSV/{print r","$2","$3","$4","$5","$6","$7",0,"$8}' >> $OUT
    done
    mpirun --oversubscribe -n $p $B/mpi_pipeline $IMG /tmp/o_mpi.png | awk -F, -v r=$r '/^CSV/{print r","$2","$3","$4","$5","$6","$7","$9","$8}' >> $OUT
  done
  sleep 2
done
echo done: $OUT
