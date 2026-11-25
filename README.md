# Parallel 3-Stage Image Processing Pipeline (Serial · OpenMP · MPI)

Term project for **CSE464 Parallel Programming** (Istanbul Health and Technology University, Fall 2026).
The same image pipeline is implemented three times — serial C++, shared-memory **OpenMP** and
distributed-memory **MPI** — and the speedup, efficiency and communication cost are measured on 4K and
24.5-megapixel images.

| Input (3840 × 2160) | Output (edges) |
|---|---|
| ![input](report/figures/input_4k.jpg) | ![output](report/figures/output_4k.png) |

## Pipeline

1. **Grayscale conversion** — ITU-R BT.601 weights, stored as `float` in [0, 1].
2. **Sobel edge detection** — 3 × 3 kernel convolution (a window × kernel multiply-accumulate per pixel) and the global maximum gradient.
3. **Thresholding** — pixels with gradient ≥ 0.25 · max become white; the edge pixels are counted.

OpenCV is used only for `imread`/`imwrite` and as the `cv::Mat` container; all three stages are hand-written loops.

## Parallelisation

- **OpenMP:** `#pragma omp parallel for` on every stage, `schedule(static)` or `schedule(dynamic, 16)` selected at run time, `reduction(max)` and `reduction(+)`.
- **MPI:** row-block decomposition with `MPI_Scatterv`, a deadlock-free halo exchange with `MPI_Send`/`MPI_Recv`, `MPI_Reduce` + `MPI_Bcast` for the global maximum, `MPI_Reduce(SUM)` and `MPI_Gatherv`.
- Every parallel output is **bit-identical** to the serial output (`bench/verify.sh`, 42 comparisons).

## Results (Apple M2, 4P + 4E cores, 4K image, median of 10 runs)

| Version | Workers | Time (ms) | Speedup vs serial |
|---|---|---|---|
| Serial | 1 | 22.13 | 1.00 |
| OpenMP static | 4 / 8 | 6.17 / 6.15 | 3.59 / 3.60 |
| OpenMP dynamic | 4 / 8 | 6.12 / 5.58 | 3.62 / 3.97 |
| MPI | 4 / 8 | 8.00 / 16.74 | 2.77 / 1.32 |

Static scheduling stops scaling beyond the four performance cores, while dynamic scheduling still uses the
efficiency cores. MPI is limited by scatter/gather through the root process and by waiting at blocking
calls. The full analysis (per-stage speedup, Karp–Flatt metric, Amdahl's law) is in
[`report/report_group_13.pdf`](report/report_group_13.pdf).

## Repository layout

```
group_XX/            submission folder (course template structure)
  serial/main.cpp    serial version
  openmp/main.cpp    OpenMP version
  mpi/main.cpp       MPI version
  CMakeLists.txt     builds all three
  bench/             benchmark, verification and plotting scripts + raw CSV results
  images/            4K test image (Unsplash, via picsum.photos id 1018)
report/              Typst source of the report, figures and data
```

## Build and run

Requirements: a C++17 compiler with OpenMP, an MPI implementation and OpenCV 4.

```sh
cd group_XX
cmake -S . -B build            # Windows/MSYS2: add -G "MinGW Makefiles"
cmake --build build
build/serial_pipeline images/input_4k.jpg
build/openmp_pipeline images/input_4k.jpg 8 dynamic
mpirun -n 4 build/mpi_pipeline images/input_4k.jpg     # MS-MPI: mpiexec -n 4 ...
```

On macOS install `libomp`, `open-mpi` and `opencv` with Homebrew; on Windows use the MSYS2 MinGW64
packages `toolchain`, `opencv`, `cmake` and `msmpi` (plus the Microsoft MPI runtime).

Benchmarks: `cd group_XX/bench && ./run_bench.sh && ./verify.sh && python3 analyze.py`
(the 24.5 MP photo used in the report is the author's own and is not included).

The report is built with [Typst](https://typst.app): `cd report && typst compile main.typ report_group_13.pdf`.

## License

[MIT](LICENSE)
