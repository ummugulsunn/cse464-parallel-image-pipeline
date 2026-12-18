// CSE464 Parallel Programming — Term project report
// Build:  typst compile main.typ report.pdf      (data/summary.json comes from bench/analyze.py)
#let D = json("data/summary.json")
#let group = sys.inputs.at("group", default: "13")
#let fmt(x, d: 2) = {
  let v = calc.round(x, digits: d)
  let t = str(v)
  if d > 0 and not t.contains(".") { t += "." + "0" * d }
  else if d > 0 { let n = t.split(".").at(1).len(); if n < d { t += "0" * (d - n) } }
  t
}
#let row(tag, impl, p) = D.at(tag).rows.find(r => r.impl == impl and r.p == p)
#let T(tag, impl, p) = fmt(row(tag, impl, p).total)
#let S(tag, impl, p) = fmt(row(tag, impl, p).speedup)
#let E(tag, impl, p) = fmt(row(tag, impl, p).eff)
#let C(tag, p) = fmt(row(tag, "mpi", p).comm)
#let ser(tag) = D.at(tag).serial
#let pct(a, b) = fmt(100 * a / b, d: 0)
#let ratio(a, b) = fmt(a / b, d: 1)
#let kf(tag, impl, p) = { let s = row(tag, impl, p).speedup; (1 / s - 1 / p) / (1 - 1 / p) }
#let amdahl(f, p) = 1 / (f + (1 - f) / p)

#let accent = rgb("#1f4e79")
#set document(title: "Parallel 3-Stage Image Processing Pipeline: Term Project Report", author: "Ümmügülsün Türkmen")
#set text(font: "Charter", size: 10.5pt, lang: "en")
#show math.equation: set text(font: "New Computer Modern Math")
#set par(justify: true, leading: 0.62em, spacing: 0.9em)
#set heading(numbering: "1.1")
#show heading: set text(font: "Helvetica Neue", fill: accent)
#show heading.where(level: 1): it => { v(0.6em); text(size: 14pt, it); v(0.15em) }
#show heading.where(level: 2): it => { v(0.3em); text(size: 11.5pt, it) }
#set math.equation(numbering: "(1)")
#show figure.caption: set text(size: 9pt)
#show figure.caption: it => [#text(weight: "bold", fill: accent)[#it.supplement #context it.counter.display(it.numbering).] #it.body]
#show figure.where(kind: table): set figure.caption(position: top)
#show raw: set text(font: "Menlo", size: 8.2pt)
#show raw.where(block: true): set text(size: 7.6pt)
#show raw.where(block: true): it => block(fill: luma(246), stroke: 0.5pt + luma(215), inset: 7pt, radius: 3pt, width: 100%, it)
#set table(stroke: (x, y) => (top: if y <= 1 { 0.8pt } else { 0.3pt + luma(200) }, bottom: 0.8pt), inset: (x: 5pt, y: 4pt))
#show table.cell.where(y: 0): set text(weight: "bold", size: 9pt)
#show table: set text(size: 9pt)
#show link: set text(fill: accent)

// ------------------------------------------------------------------ title page
#page(paper: "a4", margin: (x: 2.5cm, y: 2.5cm), numbering: none)[
  #set par(justify: false)
  #set text(font: "Helvetica Neue", hyphenate: false)
  #align(center)[
    #v(1.2cm)
    #image("figures/istun_logo.png", width: 5.2cm)
    #v(1.6cm)
    #text(size: 13pt, weight: "bold")[ISTANBUL HEALTH AND TECHNOLOGY UNIVERSITY]
    #v(0.35cm)
    #text(size: 11pt, weight: "bold")[Faculty of Engineering and Natural Sciences]
    #v(0.2cm)
    #text(size: 11pt, weight: "bold")[Department of Computer Engineering]
    #v(1.3cm)
    #text(size: 12pt, weight: "bold")[CSE464 Parallel Programming · Term Project Report]
    #v(1.0cm)
    #text(size: 11pt)[*Project Title:* Parallel 3-Stage Image Processing Pipeline]
    #v(0.2cm)
    #text(size: 10pt, style: "italic", fill: luma(70))[Grayscale normalisation, Sobel convolution and thresholding in Serial C++, OpenMP and MPI]
    #v(1.2cm)
    #text(size: 11pt, weight: "bold")[Group #group]
    #v(0.3cm)
    #text(size: 11pt)[ÜMMÜGÜLSÜN TÜRKMEN 230611056]
    #v(1.3cm)
    #text(size: 11pt)[*Instructor:* Asst. Prof. Dr. Mustafa Kemal Pektürk]
    #v(0.2cm)
    #text(size: 11pt)[Fall Semester 2026–2027]
  ]
]

#page(paper: "a4", margin: (x: 2.2cm, y: 2.6cm), numbering: none)[
  #v(2cm)
  #align(center, text(font: "Helvetica Neue", size: 14pt, weight: "bold", fill: accent)[Abstract])
  #v(0.6cm)
  This project implements a three-stage image processing pipeline in three versions: a serial C++
  baseline, a shared-memory OpenMP program and a distributed-memory MPI program. The stages are RGB to
  grayscale conversion with normalisation, Sobel edge detection as a 3 × 3 convolution, and global thresholding. All three
  versions use `cv::Mat` only as a pixel container and compute every pixel with hand-written loops;
  their outputs are bit-identical. On an Apple M2 (4 performance + 4 efficiency cores) and a 4K
  (3840 × 2160) input, OpenMP reaches a speedup of #S("4k", "omp-static", 4) with 4 threads
  (efficiency #E("4k", "omp-static", 4)) and #S("4k", "omp-dynamic", 8) with 8 threads under dynamic
  scheduling, against #S("4k", "omp-static", 8) under static scheduling, because static scheduling gives the
  slower efficiency cores as many rows as the fast cores. MPI reaches #S("4k", "mpi", 4) with 4 processes; at 8
  processes, scatter, halo exchange, reductions and the final gather plus the wait for the slowest rank take
  #C("4k", 8) ms, which is more than the computation itself. A second, larger 24.5-megapixel image
  confirms the trends. The report describes the design of each version, the verification method, the
  measurement protocol and an analysis of speedup, efficiency, scheduling and communication cost.

  #v(0.6cm)
  *Keywords:* OpenMP, MPI, data parallelism, row-block decomposition, halo exchange, Sobel filter,
  speedup, efficiency, static vs dynamic scheduling, heterogeneous cores.
]

#set page(paper: "a4", margin: (x: 2.2cm, top: 2.4cm, bottom: 2.2cm), numbering: "1",
  header: context { if counter(page).get().first() > 0 [
    #set text(size: 8pt, fill: luma(110), font: "Helvetica Neue")
    CSE464 Term Project: Parallel 3-Stage Image Processing Pipeline #h(1fr) Group #group
    #v(-0.35em) #line(length: 100%, stroke: 0.4pt + luma(200)) ] })
#counter(page).update(1)

#outline(depth: 2, indent: 1.2em)
#pagebreak()

= Introduction
Image filters are a textbook case of *data parallelism*: the same operation is applied to every pixel,
and each output pixel depends only on a small neighbourhood of the input. The goal of this project is
to measure how much of that parallelism can be turned into real speed on a multi-core machine with the
two programming models of the course: *OpenMP* (shared memory, threads) and *MPI* (distributed memory,
processes that exchange messages).

The project requirements and how this submission meets them are listed in @tab:req.

#figure(caption: [Requirements of the project assignment and where they are met.],
  table(columns: (1fr, 1.3fr), align: left,
    table.header([Requirement], [Implementation]),
    [Preprocess → Process (matrix multiplication) → Postprocess], [Grayscale conversion → Sobel edge detection (3 × 3 kernel convolution) → Thresholding (§2)],
    [Serial, OpenMP and MPI versions], [`serial/`, `openmp/`, `mpi/` folders, one `main.cpp` each (§3)],
    [JPEG and PNG input, OpenCV recommended], [`cv::imread`/`cv::imwrite`; both formats tested (§4.2)],
    [OpenMP: at least 3 techniques], [`#pragma omp parallel for`, `schedule(static|dynamic)`, `reduction(max)` and `reduction(+)` (§3.2)],
    [MPI: at least 2 of Scatter, Gather, Bcast, Reduce, Send, Recv], [`MPI_Bcast`, `MPI_Reduce`, `MPI_Send`, `MPI_Recv`, plus `MPI_Scatterv`/`MPI_Gatherv` (§3.3)],
    [Minimum data size 3840 × 2160], [3840 × 2160 test image and a 4284 × 5712 photo (§2.2)],
    [One master `CMakeLists.txt`], [Builds `serial_pipeline`, `openmp_pipeline`, `mpi_pipeline` (§7)],
    [Report sections A–E], [A: §2–3 · B: §4 · C: §5 · D: §6 · E: §7],
    [Third-party library explained], [OpenCV, §4.2],
  )) <tab:req>

= Algorithm Descriptions
The assignment asks for exactly one algorithm per stage. Let the input be an RGB image with $H$ rows and
$W$ columns. The second stage is the computational core and contains the required matrix multiplication.

*Stage 1, preprocess: grayscale conversion.* Every pixel is converted to a grey value with the ITU-R BT.601
luma weights. The result is stored as a 32-bit float in $[0, 1]$, so the division by 255 is part of the same
formula, not a separate pass over the image:
$ g(y, x) = (0.299 R + 0.587 G + 0.114 B) / 255. $ <eq:gray>

*Stage 2, process: Sobel edge detection.* The Sobel operator convolves the grey image with two 3 × 3 kernels, one for
horizontal and one for vertical intensity changes, and takes the gradient magnitude:
$ K_x = mat(-1, 0, 1; -2, 0, 2; -1, 0, 1), quad K_y = mat(-1, -2, -1; 0, 0, 0; 1, 2, 1), $
$ G_x (y, x) = sum_(i=-1)^1 sum_(j=-1)^1 K_x [i, j] dot g(y+i, x+j), quad
  m(y, x) = sqrt(G_x^2 + G_y^2). $ <eq:sobel>
This is a small matrix multiply-accumulate per pixel (18 multiply-adds and a square root). Border pixels,
which have no complete neighbourhood, are set to 0. The stage also finds the global maximum $m_max$.

*Stage 3, postprocess: thresholding.* Each magnitude is compared with a fraction $tau = 0.25$ of the global maximum
and the image becomes binary; the number of edge pixels is counted:
$ b(y, x) = cases(255 quad & "if" m(y, x) >= tau dot m_max, 0 & "otherwise"). $ <eq:thr>

@fig:io shows the input and output for the 4K test image. Stage 2 dominates the run time: in the
serial version it takes #pct(ser("4k").proc, ser("4k").total) % of the total
(#fmt(ser("4k").proc) of #fmt(ser("4k").total) ms).

#figure(placement: auto,
  grid(columns: 2, gutter: 8pt,
    image("figures/input_4k.jpg", width: 100%), image("figures/output_4k.png", width: 100%)),
  caption: [Input (left, 3840 × 2160) and pipeline output (right): white pixels have a Sobel
  magnitude of at least 25 % of the maximum.]) <fig:io>

== Why these algorithms
- *Grayscale conversion* reduces three channels to one, so the expensive stage 2 reads one value per pixel
  instead of three. It is a pointwise operation with no dependencies between pixels, which makes it a clean
  test of memory bandwidth and of thread start-up overhead.
- *Sobel edge detection* is a 2D convolution: every output pixel is the element-wise product of a 3 × 3
  image window with a 3 × 3 kernel matrix, summed up. This is a matrix multiply-accumulate per pixel, as the
  assignment requires. It is compute-heavy (two kernels, 18 multiply-adds and a square root per pixel) and,
  being a stencil, needs the neighbouring rows, so it forces the MPI version to exchange halo rows. This
  makes it the most interesting stage for comparing shared and distributed memory.
- *Thresholding* turns the gradient into a binary edge image, the natural output of an edge detector.
  Because the threshold is relative to the *global* maximum gradient, the stage needs a global reduction
  between stages 2 and 3, which exercises `reduction` in OpenMP and `MPI_Reduce`/`MPI_Bcast` in MPI.

== Data dimensions and matrix sizes
#figure(caption: [Data sizes for the two test images.],
  table(columns: (auto, auto, auto, auto), align: (left, left, right, right),
    table.header([Array], [Type], [4K: 3840 × 2160], [24.5 MP: 4284 × 5712]),
    [Input image], [`CV_8UC3` (3 bytes/pixel)], [24.9 MB], [73.4 MB],
    [Grey image $g$], [`CV_32F` (4 bytes/pixel)], [33.2 MB], [97.9 MB],
    [Gradient magnitude $m$], [`CV_32F`], [33.2 MB], [97.9 MB],
    [Output image $b$], [`CV_8U` (1 byte/pixel)], [8.3 MB], [24.5 MB],
    [Sobel kernels $K_x$, $K_y$], [3 × 3 `float`], [36 B each], [36 B each],
    [Pixels], [], [8 294 400], [24 470 208],
  )) <tab:sizes>
The required minimum is 3840 × 2160 pixels. The main test image has exactly this resolution; the second
image is a 24.5-megapixel photo I took with my phone (metadata removed, @fig:photo), used to check that
the results also hold for a larger working set. Smaller inputs would be up-scaled to 4K once before the timed part. Each
of the $(H - 2)(W - 2)$ interior pixels requires one 3 × 3 window–kernel product for each of the two
kernels, i.e. about $1.5 times 10^8$ multiply-adds per run for 4K.

#figure(placement: auto,
  box(width: 62%, grid(columns: 2, gutter: 8pt,
    image("figures/photo_24mp.jpg", width: 100%), image("figures/output_24mp.png", width: 100%))),
  caption: [Second test image, a 4284 × 5712 photo taken by the author (left, shown reduced), and the
  pipeline output (right).]) <fig:photo>

== Data dependencies
Stages 1 and 3 are *pointwise*: every output pixel depends only on the same input pixel. Stage 2 is a
*stencil*: it reads the eight neighbours as well. Two values are global: the maximum $m_max$ (needed
by stage 3) and the edge count. This determines the parallel design with Foster's method:
- *Partitioning:* one task per pixel; the obvious agglomeration is one task per *row*.
- *Communication:* none within stages 1 and 3; stage 2 needs the row above and below; one global
  reduction (max) between stages 2 and 3 and one (sum) at the end.
- *Agglomeration and mapping:* contiguous blocks of rows per worker keep the neighbour rows local, so
  only the rows at block borders must be shared.

= Parallel Implementation
All three programs share the same row functions, parameters and output format. Each program runs the
pipeline once as an untimed warm-up and then five timed iterations, and prints the average per stage
and a machine-readable `CSV` line.

== Serial baseline
The serial version (`serial/main.cpp`) runs the three stages one after another with plain nested loops
over `cv::Mat` row pointers (`mat.ptr<float>(y)`), which avoids the per-pixel bounds checks of
`mat.at<>()`. Times are measured with `std::chrono::high_resolution_clock`. Its output is the reference
for checking the parallel versions.

== OpenMP version
The OpenMP version (`openmp/main.cpp`) parallelises the row loop of each stage with
`#pragma omp parallel for`. Because each thread writes only its own rows of the output, there is no race
condition on the images. The two shared scalars are combined with reductions:

```cpp
#pragma omp parallel for schedule(dynamic, CHUNK) reduction(max: max_val)
for (int y = 1; y < rows - 1; y++) max_val = std::max(max_val, sobel_row(gray, mag, y));
...
#pragma omp parallel for schedule(static) reduction(+: edge_count)
for (int y = 0; y < mag.rows; y++) edge_count += threshold_row(mag, max_val, out, y);
```

These are the three OpenMP techniques required by the assignment: `#pragma omp parallel for`,
`schedule(static|dynamic)` and `reduction` (both `max` and `+`). The schedule is chosen on the command line:
- `schedule(static)` splits the rows into $p$ equal contiguous blocks before the loop starts. It has the
  lowest overhead but assumes every thread is equally fast.
- `schedule(dynamic, 16)` hands out chunks of 16 rows from a shared queue; a thread that finishes early
  takes the next chunk. This costs a little synchronisation but balances the load automatically.

The implicit barrier at the end of each `parallel for` acts as the synchronisation point between stages,
so stage 3 only starts when $m_max$ is final. Times are measured with `omp_get_wtime()`.

== MPI version
The MPI version (`mpi/main.cpp`) uses a *row-block decomposition*: process $k$ of $p$ owns rows
$[k H \/ p, (k+1) H \/ p)$, which balances the rows for any $p$, even when $p$ does not divide $H$. One
iteration of the pipeline performs the following steps (@fig:mpiflow):

+ `MPI_Scatterv`: the root, which loaded the image, sends each process its block of BGR rows.
+ Stage 1 on the local rows, written into a buffer with *two extra halo rows* (top and bottom).
+ *Halo exchange* with `MPI_Send`/`MPI_Recv`: neighbours swap one border row each, because the Sobel
  stencil needs the row above and below. To avoid deadlock with blocking calls, the exchange runs in
  two phases, first the pairs (0,1), (2,3), … and then (1,2), (3,4), …, and in each pair the lower rank sends first
  while the upper rank receives first.
+ Stage 2 on the local rows; `MPI_Reduce(MAX)` followed by `MPI_Bcast` gives every process the global
  $m_max$, so all processes apply the same threshold.
+ Stage 3 on the local rows; `MPI_Reduce(SUM)` collects the edge count and `MPI_Gatherv` assembles the
  binary image on the root.

#figure(placement: auto,
  block(width: 100%, inset: 6pt, stroke: 0.5pt + luma(200), radius: 3pt)[
    #set text(size: 8.5pt)
    #table(columns: (auto, 1fr, auto), align: (left, left, left), stroke: none,
      [*Step*], [*Operation*], [*Data moved (4K, $p$ processes)*],
      [comm], [`MPI_Scatterv` of BGR rows from root], [$3 H W$ = 24.9 MB in total],
      [compute], [Stage 1 on local rows], [—],
      [comm], [Halo exchange, `MPI_Send`/`MPI_Recv`], [$2(p-1)$ rows × $4W$ B = $(p-1) dot$ 30.7 kB],
      [compute], [Stage 2 (Sobel) on local rows], [—],
      [comm], [`MPI_Reduce` (MAX) + `MPI_Bcast`], [one float each way],
      [compute], [Stage 3 (threshold) on local rows], [—],
      [comm], [`MPI_Reduce` (SUM) + `MPI_Gatherv`], [$H W$ = 8.3 MB in total],
    )
  ],
  caption: [One iteration of the MPI pipeline. Each communication step is timed separately with
  `MPI_Wtime()`; the reported time of a step is the maximum over all ranks.]) <fig:mpiflow>

Before each iteration an `MPI_Barrier` starts all processes together. Each rank times its compute and
communication steps with `MPI_Wtime()`; the results are combined with `MPI_Reduce(MAX)`, because the
slowest process determines the parallel run time. Note that a blocking communication call also contains
the time a process *waits* for a slower partner, so the measured communication time includes load
imbalance as well as data transfer.

== Correctness
A test script (not part of the archive) compared every parallel output byte by byte with the serial output
(`cmp`) for both test images, $p in {1, 2, 3, 4, 5, 7, 8}$ and both OpenMP schedules. These are 42 comparisons,
including worker counts that do not divide the number of rows. All 42 outputs were identical, and so were
$m_max$ and the edge count (#text(font: "Menlo", size: 8.5pt)[151 236] edge pixels for the 4K image). This is expected: every pixel is computed
by the same arithmetic in the same order, and the max-reduction is exact.

= Experimental Environment
#figure(caption: [Hardware and software used for all measurements.],
  table(columns: (auto, 1fr), align: left,
    table.header([Item], [Value]),
    [CPU], [Apple M2: 4 performance cores (up to 3.5 GHz) + 4 efficiency cores (up to 2.4 GHz), 8 cores in total, no SMT],
    [Memory], [16 GB unified LPDDR5 memory],
    [OS], [macOS 27.0.1],
    [Compiler], [Apple Clang 21, C++17, `-O3` (CMake `Release`)],
    [OpenMP], [LLVM `libomp` (Homebrew)],
    [MPI], [Open MPI 5.0.11 (Homebrew), shared-memory transport on one node],
    [OpenCV], [4.10.0, built from source with only `core`, `imgproc`, `imgcodecs`],
    [Build], [CMake 4, single `CMakeLists.txt`, `Release` build],
    [Inputs], [3840 × 2160 (4K UHD, 8.3 MP) and 4284 × 5712 (24.5 MP)],
  )) <tab:platform>

== MPI and OpenMP runtime parameters
MPI programs were started as
```sh
mpirun --oversubscribe -n <p> build/mpi_pipeline <image> <output.png>     # p = 1, 2, 4, 8
```
`-n` sets the number of processes. `--oversubscribe` only allows starting more processes than Open MPI
detects as free slots; with at most eight processes on eight cores no core was oversubscribed. No process
binding or host file was used (single machine). With MS-MPI on Windows the equivalent command is
`mpiexec -n <p> build\mpi_pipeline.exe <image>`. OpenMP programs take the thread count and the schedule as
arguments (`openmp_pipeline <image> <threads> <static|dynamic>`); the count is applied with
`omp_set_num_threads()`, and no thread binding was set.

*Development environment.* The assignment specifies Windows + MinGW64 + MS-MPI. The only computer
available for this project is a Mac, so development and all measurements were done on macOS with the
equivalent tools (Clang, LLVM `libomp`, Open MPI). The code uses only standard C++17, the OpenMP API and
standard MPI calls, and the `CMakeLists.txt` follows the course template (`find_package` for OpenMP,
OpenCV and MPI); a macOS-only block that locates `libomp` is skipped on Windows. Absolute times on a
Windows PC will differ, but the parallel design does not depend on the platform.

== Third-party library: OpenCV
OpenCV (the library recommended by the assignment) is used *only* for image input/output and as a pixel
container:
- `cv::imread` decodes the JPEG or PNG input into a `cv::Mat` (8-bit BGR); `cv::imwrite` saves the binary
  result as PNG. Both formats were tested: a PNG copy of the 4K image gives the same output in all three
  versions.
- `cv::Mat` stores every image; pixel loops access rows through `mat.ptr<T>(y)`.
- `cv::resize` is called only if an input is smaller than 4K, once, outside the timed region. It was not
  executed for the test images.
No OpenCV image-processing function (`cvtColor`, `filter2D`, `Sobel`, `threshold`, …) is used: all three
stages are hand-written loops, as required by the template's note. To keep the dependency small, OpenCV
4.10.0 was built from source with only the `core`, `imgproc` and `imgcodecs` modules; any OpenCV 4 build
(for example the MSYS2 package `mingw-w64-x86_64-opencv`) works.

== Measurement protocol
*Protocol.* The configurations are the serial program, OpenMP static and dynamic with
$p in {1, 2, 4, 8}$ threads, and MPI with $p in {1, 2, 4, 8}$ processes. For each input, every configuration was started 10 times
(interleaved, so slow drifts affect all configurations equally). Each start reports the mean of five
timed iterations after one warm-up. The *median* of the 10 starts and the min–max range are reported. Only
the pipeline is timed; image loading and saving are excluded. Speedup and efficiency are
$ S_p = T_"serial" / T_p, quad E_p = S_p / p, $ <eq:se>
where $T_"serial"$ is the serial program. The result tables required by the assignment (§5.1) use the
template's definition instead, the speedup relative to the same program with one thread or process
($T_1 \/ T_p$, so the first row is 1); the detailed tables give both views.

The heterogeneous CPU matters for the interpretation: with $p <= 4$ the operating system places the
workers on the fast performance cores, while with $p = 8$ four of them must run on the efficiency cores,
which run at a lower clock (up to 2.4 GHz instead of 3.5 GHz) with a narrower pipeline.

= Results
#let restable(tag) = {
  let s = ser(tag)
  table(columns: (auto, auto, auto, auto, auto, auto, auto, auto, auto, auto), align: (left, center, right, right, right, right, right, right, right, right),
    table.header([Version], [$p$], [Total (ms)], [range], [Stage 1], [Stage 2], [Stage 3], [Comm.], [$S_p$], [$E_p$]),
    [Serial], [1], [#fmt(s.total)], [#fmt(s.min)–#fmt(s.max)], [#fmt(s.pre)], [#fmt(s.proc)], [#fmt(s.post)], [—], [1.00], [1.00],
    ..for k in ("omp-static", "omp-dynamic", "mpi") {
      for p in (1, 2, 4, 8) {
        let r = row(tag, k, p)
        ([#if p == 1 { (omp-static: "OpenMP static", omp-dynamic: "OpenMP dynamic", mpi: "MPI").at(k) }], [#p],
         [#fmt(r.total)], [#fmt(r.min)–#fmt(r.max)], [#fmt(r.pre)], [#fmt(r.proc)], [#fmt(r.post)],
         [#if k == "mpi" [#fmt(r.comm)] else [—]], [*#fmt(r.speedup)*], [#fmt(r.eff)])
      }
    })
}

#let tpl(tag, k, cap) = figure(caption: cap,
  table(columns: (1.15fr, 1.15fr, 0.9fr), align: (center, right, right),
    table.header(..([#if k == "mpi" [Number of Processes] else [Number of Threads]], [Execution Time (ms)], [Speedup]).map(c => { set par(justify: false); text(size: 8pt, hyphenate: false, c) })),
    ..for p in (1, 2, 4, 8) {
      let t1 = row(tag, k, 1).total; let r = row(tag, k, p)
      ([#p], [#fmt(r.total)], [#fmt(t1 / r.total)])
    }))

== Speedup tables (assignment format)
@tab:tomps, @tab:tompd and @tab:tmpi follow the result templates of the assignment for the 4K image, and
@tab:tomps24, @tab:tompd24 and @tab:tmpi24 for the 24.5 MP image
(median execution time; speedup $T_1 \/ T_p$ relative to one thread or process). For reference, the
serial program takes #fmt(ser("4k").total) ms.

#grid(columns: 3, gutter: 10pt,
  [#tpl("4k", "omp-static", [4K, OpenMP static.]) <tab:tomps>],
  [#tpl("4k", "omp-dynamic", [4K, OpenMP dynamic.]) <tab:tompd>],
  [#tpl("4k", "mpi", [4K, MPI.]) <tab:tmpi>])

#grid(columns: 3, gutter: 10pt,
  [#tpl("photo24mp", "omp-static", [24.5 MP, OpenMP static.]) <tab:tomps24>],
  [#tpl("photo24mp", "omp-dynamic", [24.5 MP, OpenMP dynamic.]) <tab:tompd24>],
  [#tpl("photo24mp", "mpi", [24.5 MP, MPI.]) <tab:tmpi24>])

== Comparison charts: Serial vs OpenMP vs MPI
@fig:time compares the execution times directly, @fig:speedup and @fig:eff show speedup and efficiency
against the serial program, and @tab:res4k and @tab:res24 list every measurement with the per-stage
times.

#figure(
  grid(columns: 2, gutter: 6pt, image("data/fig_time_4k.png"), image("data/fig_time_photo24mp.png")),
  caption: [Execution time of the serial (dashed line), OpenMP and MPI versions for 1, 2, 4 and 8
  workers.]) <fig:time>

#figure(
  grid(columns: 2, gutter: 6pt, image("data/fig_speedup_4k.png"), image("data/fig_speedup_photo24mp.png")),
  caption: [Speedup against the number of workers (log–log). Dashed: ideal linear speedup.]) <fig:speedup>

#figure(
  grid(columns: 2, gutter: 6pt, image("data/fig_efficiency_4k.png"), image("data/fig_efficiency_photo24mp.png")),
  caption: [Parallel efficiency $E_p = S_p \/ p$.]) <fig:eff>

#figure(caption: [Results for the 4K image (3840 × 2160). Median times in ms; stage times are means of
the per-stage timers; $S_p$ and $E_p$ use the serial total.], restable("4k")) <tab:res4k>

#figure(caption: [Results for the 24.5 MP image (4284 × 5712), same format as @tab:res4k.],
  restable("photo24mp")) <tab:res24>

#let s4 = ser("4k")
#let r4 = row("4k", "omp-static", 4)
== Which stage achieved higher speedup, and why?
#let st(tag, k, p, f) = fmt(ser(tag).at(f) / row(tag, k, p).at(f), d: 2)
#figure(caption: [Speedup of each stage relative to the same stage in the serial program (4K image). The highest value in each row is bold.],
  table(columns: (auto, auto, auto, auto, auto), align: (left, center, right, right, right),
    table.header([Version], [$p$], [Stage 1 grayscale], [Stage 2 Sobel], [Stage 3 threshold]),
    ..for (k, name) in (("omp-static", "OpenMP static"), ("omp-dynamic", "OpenMP dynamic"), ("mpi", "MPI (compute only)")) {
      for p in (2, 4, 8) {
        ([#if p == 2 [#name]], [#p], ..{
          let f = ("pre", "proc", "post"); let v = f.map(x => ser("4k").at(x) / row("4k", k, p).at(x)); let best = calc.max(..v)
          v.map(x => if x == best [*#fmt(x)*] else [#fmt(x)]) })
      }
    })) <tab:stagesp>

*Stage 2 (Sobel) achieves the highest speedup* in every configuration up to four workers
(@tab:stagesp): #st("4k", "omp-dynamic", 4, "proc")× with four OpenMP threads, close to the ideal 4.
*Stage 1 (grayscale) achieves the lowest*, only #st("4k", "omp-dynamic", 4, "pre")×.

*Why?* From serial to four static threads on the 4K image, the Sobel stage
speeds up #ratio(s4.proc, r4.proc)×, thresholding #ratio(s4.post, r4.post)× and the grayscale stage only
#ratio(s4.pre, r4.pre)×. Stage 2 does 18 multiply-adds and a square root per pixel, so it is
*compute-bound*. Stage 1 does three multiplications per pixel but reads 3 bytes and writes 4; it is
*memory-bound*, and four cores already share the same memory bandwidth. The same effect explains why the
larger image scales slightly worse: its buffers occupy about 294 MB instead of 100 MB for 4K, so far
more of each stage runs from main memory rather than cache.

Stage 3 lies in between: it reads 4 bytes and writes 1 byte per pixel and does a single comparison,
so it is also limited by memory traffic, but it moves less data per pixel than stage 1.

With eight workers, stage 2 still gains with dynamic scheduling
(#st("4k", "omp-dynamic", 8, "proc")× instead of #st("4k", "omp-dynamic", 4, "proc")×) and stage 3 gains
a little, while stage 1 becomes *slower* than with four threads
(#st("4k", "omp-dynamic", 8, "pre")× instead of #st("4k", "omp-dynamic", 4, "pre")×): it is already limited
by memory bandwidth, and the extra threads on the slow cores only add synchronisation. MPI's stage speedups are similar to OpenMP's up to $p = 4$,
because the compute part is the same code on the same rows.

#figure(placement: auto, image("data/fig_stages_4k.png", width: 100%),
  caption: [Time per stage for the 4K image (median). "st"/"dyn": OpenMP static/dynamic; dark navy: MPI
  communication, including waiting for slower ranks.]) <fig:stages4k>

= Conclusion and Evaluation
== Speedup trends
*With OpenMP, the pipeline scales almost linearly up to four threads.* With two threads both OpenMP schedules reach
$S_2 approx$ #S("4k", "omp-static", 2) ($E_2 approx$ #E("4k", "omp-static", 2)); with four threads
#S("4k", "omp-static", 4)–#S("4k", "omp-dynamic", 4) on the 4K image and
#S("photo24mp", "omp-static", 4)–#S("photo24mp", "omp-dynamic", 4) on the 24.5 MP image
(efficiency 0.84–0.90). For OpenMP most runs are close to the median (@tab:res4k, column "range"). The
occasional slow run, probably caused by background activity on the computer, hardly affects the median. With one thread, OpenMP is about 2 % faster than the serial program; this is not
super-linear speedup. The serial program clears the whole gradient buffer before stage 2, while the OpenMP
program writes zeros only to the border pixels, so the serial version does slightly more memory work.

*From four to eight workers the speedup almost stops growing.* OpenMP gains at most
#fmt(row("4k", "omp-dynamic", 4).total / row("4k", "omp-dynamic", 8).total)× from doubling the threads,
and efficiency falls to about 0.45–0.50. The cause is the hardware, not the program: threads five to
eight run on the four efficiency cores, which have a lower clock and a narrower pipeline, while the memory
bandwidth used by stages 1 and 3 is already shared. The next section shows that *how* the rows are
distributed decides whether those cores help at all.

MPI follows OpenMP closely up to $p = 2$ but falls behind from $p = 4$
($S_4 =$ #S("4k", "mpi", 4)), and at $p = 8$ it is slower than with four processes
($S_8 =$ #S("4k", "mpi", 8)). This is the communication cost analysed in §6.3.

== Impact of OpenMP schedule type (static vs dynamic)
With one, two or four threads the two schedules are equal within the measurement spread (for example
#T("4k", "omp-static", 4) ms vs #T("4k", "omp-dynamic", 4) ms on 4K). Every row has the same amount of
work and all threads run on identical performance cores, so a static split is already balanced, and the
overhead of dynamic scheduling (one atomic queue access per 16-row chunk, about 135 chunks per stage for
4K) is too small to measure.

With eight threads the picture changes (@tab:sched):

#figure(caption: [Static vs dynamic scheduling with eight threads (median total time).],
  table(columns: (auto, auto, auto, auto, auto), align: (left, right, right, right, right),
    table.header([Image], [static (ms)], [dynamic (ms)], [dynamic gain], [static vs 4 threads]),
    ..for tag in ("4k", "photo24mp") {
      let st = row(tag, "omp-static", 8).total; let dy = row(tag, "omp-dynamic", 8).total
      let st4 = row(tag, "omp-static", 4).total
      ((if tag == "4k" [4K] else [24.5 MP]), [#fmt(st)], [#fmt(dy)], [#fmt(100 * (st - dy) / st, d: 1) % faster],
       [#fmt(100 * (st4 - st) / st4, d: 1) % faster])
    })) <tab:sched>

*Static scheduling gains almost nothing from the four extra cores.* `schedule(static)` gives each thread
exactly one eighth of the rows. The four threads on performance cores finish their share early and then
wait at the implicit barrier for the four threads on efficiency cores. The stage ends when the slowest
thread ends, and an efficiency core needs about as long for one eighth of the image as a performance core
needs for one quarter, so eight static threads are hardly faster than four. This is the *load imbalance*
problem from the lectures, caused here by heterogeneous cores rather than by uneven work.

*Dynamic scheduling turns the extra cores into a real gain.* With `schedule(dynamic, 16)` a thread takes a
new chunk as soon as it is free, so the fast cores automatically process more rows than the slow ones and
all threads finish at nearly the same time. Dynamic scheduling is
#fmt(100 * (row("4k", "omp-static", 8).total - row("4k", "omp-dynamic", 8).total) / row("4k", "omp-static", 8).total, d: 0) %
faster on 4K and
#fmt(100 * (row("photo24mp", "omp-static", 8).total - row("photo24mp", "omp-dynamic", 8).total) / row("photo24mp", "omp-static", 8).total, d: 0) %
on the larger image, and its run-to-run spread is narrower. The remaining gap to the ideal comes from the
low speed of the efficiency cores and the shared memory bandwidth, which no schedule can remove.

*Lesson:* on homogeneous cores with uniform work, `static` is the right default; as soon as workers run at
different speeds (heterogeneous cores, other processes on the machine, or rows with different amounts of
work), `dynamic` (or `guided`) scheduling is needed.

== MPI communication cost and overhead
The MPI time includes four communication steps (@fig:mpiflow). @tab:comm gives their measured total
for the 4K image and @fig:stages4k shows it next to the compute stages.

#figure(caption: [MPI communication time (4K, median), as a share of the total, and the compute-only time
(stages 1–3) compared with OpenMP static at the same $p$.],
  table(columns: (auto, auto, auto, auto, auto), align: (center, right, right, right, right),
    table.header([$p$], [Comm. (ms)], [share of total], [MPI compute (ms)], [OpenMP static (ms)]),
    ..for p in (1, 2, 4, 8) {
      let r = row("4k", "mpi", p)
      ([#p], [#fmt(r.comm)], [#fmt(100 * r.comm / r.total, d: 0) %], [#fmt(r.pre + r.proc + r.post)],
       [#fmt(row("4k", "omp-static", p).total)])
    })) <tab:comm>

*Without communication MPI is as fast as OpenMP.* For $p <= 4$ the compute part of the MPI run is within a
few percent of the OpenMP time; the whole difference between the two models is the communication. Even
with one process, scattering and gathering the image (a copy of 33 MB) costs
#C("4k", 1) ms, which is why $S_1 < 1$ for MPI.

*The amount of data does not depend on $p$, but the cost grows with it.* Scatter and gather always move the
whole image (24.9 MB in, 8.3 MB out); only the halo exchange grows with $p$, and it is tiny (30.7 kB per
process boundary). Still, the communication time grows from #C("4k", 1) ms ($p = 1$) to #C("4k", 4) ms
($p = 4$) and #C("4k", 8) ms ($p = 8$). Three effects explain this:
+ *The root is a bottleneck.* `MPI_Scatterv` and `MPI_Gatherv` copy every block through the root process,
  so their cost is set by the memory bandwidth of one process and does not shrink when $p$ grows.
+ *Waiting is counted as communication.* A blocking `MPI_Recv`, `MPI_Reduce` or `MPI_Gatherv` returns
  only when the slowest partner arrives. With eight processes, four of them run on efficiency cores: the
  slowest rank needs #fmt(row("4k", "mpi", 8).proc) ms for the Sobel stage on one eighth of the image,
  more than a performance core needs for a quarter (#fmt(row("4k", "mpi", 4).proc) ms). The fast ranks
  spend that difference waiting inside the next communication call.
+ *Static decomposition cannot rebalance.* Unlike OpenMP's dynamic schedule, the MPI version assigns a
  fixed block of rows to each process, so it suffers the full imbalance of heterogeneous cores, and with
  eight busy processes the operating system and `mpirun` itself also compete for the eight cores.

The larger image shows the same pattern (#C("photo24mp", 8) ms of communication at $p = 8$). On a single
shared-memory machine MPI therefore pays for copies and synchronisation that OpenMP avoids. Its
strength is a different one: it also runs across several machines with separate memories, where OpenMP
cannot be used at all, and there the halo-exchange design keeps the data exchanged between compute
nodes very small.

== Scalability analysis
Amdahl's law bounds the speedup by the serial fraction $f_s$ of the program:
$S(p) <= 1 \/ (f_s + (1 - f_s) \/ p)$. In this pipeline the truly serial work (combining $p$ partial
maxima and counts, and the two border rows) is negligible. To see what limits the speedup instead, the
experimentally determined serial fraction (Karp–Flatt metric) is computed:
$ e = (1 \/ S_p - 1 \/ p) / (1 - 1 \/ p) $ <eq:kf>
for the 4K image (@tab:kf). If the program were limited only by a fixed serial part, $e$ would stay
constant as $p$ grows.

#figure(caption: [Karp–Flatt serial fraction $e$ (4K image). A growing $e$ means overhead that grows with
$p$, not a fixed serial part.],
  table(columns: (auto, auto, auto, auto), align: (center, right, right, right),
    table.header([$p$], [OpenMP static], [OpenMP dynamic], [MPI]),
    ..for p in (2, 4, 8) {
      ([#p], [#fmt(kf("4k", "omp-static", p), d: 3)], [#fmt(kf("4k", "omp-dynamic", p), d: 3)], [#fmt(kf("4k", "mpi", p), d: 3)])
    })) <tab:kf>

For OpenMP, $e$ is about #fmt(kf("4k", "omp-dynamic", 2), d: 2) at $p = 2$. With that serial fraction
Amdahl's law would allow $S_8 approx$ #fmt(amdahl(kf("4k", "omp-dynamic", 2), 8), d: 1)\; the measured value is
#S("4k", "omp-dynamic", 8). The growth of $e$ with $p$ shows that the limit is not serial code but
overheads that grow with the number of workers: shared memory bandwidth, slower efficiency cores and,
for MPI, communication and waiting. This matches the analysis of the previous sections.


*Problem size.* This is a *strong-scaling* study: the image size is fixed while $p$ grows. Running the
same study on an image three times larger (24.5 MP) gives slightly *lower* OpenMP efficiency at $p = 4$
(#E("photo24mp", "omp-dynamic", 4) instead of #E("4k", "omp-dynamic", 4)), because its 294 MB working set
does not fit in the caches, but slightly *better* MPI behaviour relative to the computation, because the
same communication pattern is spread over more work per process. A larger problem therefore helps MPI
more than OpenMP, which is the usual argument for weak scaling with distributed memory.

== Performance scaling relative to thread and process counts
#figure(caption: [Efficiency $E_p$ against the serial program for both images.],
  table(columns: (auto, auto, auto, auto, auto, auto, auto), align: (center, right, right, right, right, right, right),
    table.header([$p$], [static 4K], [dynamic 4K], [MPI 4K], [static 24.5 MP], [dynamic 24.5 MP], [MPI 24.5 MP]),
    ..for p in (1, 2, 4, 8) {
      ([#p], [#E("4k", "omp-static", p)], [#E("4k", "omp-dynamic", p)], [#E("4k", "mpi", p)],
       [#E("photo24mp", "omp-static", p)], [#E("photo24mp", "omp-dynamic", p)], [#E("photo24mp", "mpi", p)])
    })) <tab:effall>
Three regimes are visible (@tab:effall, @fig:eff):
- *$p = 1 → 2$:* almost perfect scaling for OpenMP ($E approx 0.98$–$0.99$); MPI already loses about 10 %
  to scatter and gather.
- *$p = 2 → 4$:* OpenMP keeps 84–90 % efficiency; MPI drops to about 70 % as communication grows from
  #C("4k", 2) to #C("4k", 4) ms.
- *$p = 4 → 8$:* efficiency falls to about half for OpenMP and to about a quarter for MPI. Eight workers exceed the four performance cores;
  only dynamic scheduling still turns the extra cores into a (small) gain, while MPI becomes slower than with
  four processes.

The best configuration on this machine is OpenMP with dynamic scheduling and eight threads
(#T("4k", "omp-dynamic", 8) ms, $S =$ #S("4k", "omp-dynamic", 8)); the best MPI configuration is four
processes (#T("4k", "mpi", 4) ms, $S =$ #S("4k", "mpi", 4)).

== Other insights
- *Determinism.* All parallel outputs are bit-identical to the serial output (§3.4). Row-wise
  decomposition never changes the order of the floating-point operations inside a pixel, and `max` is an
  exact reduction, so no tolerance was needed when checking results.
- *One worker is not free.* MPI with one process is slower than the serial program because scatter and
  gather still copy the image ($S_1 =$ #S("4k", "mpi", 1)); OpenMP with one thread is about as fast as
  serial code.
- *Heterogeneous cores change the rules.* Modern laptop and phone CPUs mix fast and slow cores. A
  parallel program that assumes identical workers (static schedule, fixed MPI blocks) is limited by the
  slowest core; work-sharing schemes that adapt at run time are needed to use all cores.
- *Memory bandwidth is the second limit.* Pointwise stages with little arithmetic per byte stop scaling
  long before the core count is reached; fusing stages, so that each pixel is loaded once, would help
  more than adding threads.
- *Measurement noise.* Times of a few milliseconds are sensitive to background activity; repeating every
  configuration 10 times and using the median made the results stable (the ranges in @tab:res4k).

== Summary and future work
Three versions of the same three-stage image pipeline were built and verified to produce
bit-identical results. Measured on a 4K image and a 24.5 MP image with 1, 2, 4 and 8 workers:
- The pipeline is well suited to data parallelism. OpenMP reaches $S_4 =$ #S("4k", "omp-dynamic", 4)
  ($E_4 =$ #E("4k", "omp-dynamic", 4)) on 4K; the compute-bound Sobel stage scales best, the
  memory-bound grayscale stage worst.
- On the heterogeneous M2, scheduling decides whether eight threads help: static scheduling stays at
  $S_8 =$ #S("4k", "omp-static", 8), dynamic scheduling reaches #S("4k", "omp-dynamic", 8) because it
  gives the fast cores more rows.
- MPI computes as fast as OpenMP, but scatter/gather through the root and waiting for the slowest rank
  cost #C("4k", 4) ms at $p = 4$ and #C("4k", 8) ms at $p = 8$, so its best speedup on one machine is
  $S_4 =$ #S("4k", "mpi", 4).
- The Karp–Flatt metric confirms that hardware overheads, not serial code, limit the speedup.

*Best choice on a single multi-core computer:* OpenMP with dynamic scheduling. MPI becomes the right tool
when the image or the computation no longer fits one machine.

*Possible improvements:* (1) non-blocking halo exchange (`MPI_Isend`/`MPI_Irecv`) that overlaps with the
interior rows of the Sobel stage; (2) reading the image on every rank, or `MPI_File` I/O, to remove the
scatter bottleneck; (3) fusing stages 1 and 2 into one pass over the image to cut memory traffic;
(4) a hybrid MPI + OpenMP version (one process per node, threads inside), which combines the low
communication of MPI across nodes with dynamic load balancing inside each node.

= Directory Structure and Build
The submission follows the directory structure of the assignment:
#raw(block: true, lang: "text", "group_" + group + "/\n├── serial/main.cpp          # serial implementation\n├── openmp/main.cpp          # OpenMP implementation\n├── mpi/main.cpp             # MPI implementation\n├── CMakeLists.txt           # master CMake file building all three versions\n└── report_group_" + group + ".pdf    # this report")
As required, the archive contains no build outputs, IDE folders or log files. The test images are not
part of the archive; any JPEG or PNG image of at least 3840 × 2160 pixels can be used.

*Build and run* (Windows, MSYS2 MinGW64 with MS-MPI, as in the course template). The packages follow
the course's MSYS2 installation guide; MS-MPI additionally needs the Microsoft MPI runtime
(`msmpisetup.exe`) for `mpiexec`:
```sh
pacman -S --needed base-devel mingw-w64-x86_64-toolchain \
          mingw-w64-x86_64-opencv mingw-w64-x86_64-cmake mingw-w64-x86_64-msmpi
cmake -S . -B build -G "MinGW Makefiles"
cmake --build build
build/serial_pipeline  input.jpg                    # writes output_serial.png
build/openmp_pipeline  input.jpg 8 dynamic          # <threads> <static|dynamic>
mpiexec -n 4 build/mpi_pipeline input.jpg           # <processes>
```
On macOS or Linux the same commands work with `libomp`/`open-mpi` installed and `mpirun` instead of
`mpiexec`. Each program prints the time of every stage and a one-line `CSV` summary that the benchmark
script collects.

= References
#set par(justify: false)
#set text(size: 9.5pt)
+ P. Pacheco, _An Introduction to Parallel Programming_, Morgan Kaufmann, 2011.
+ W. P. Petersen and P. Arbenz, _Introduction to Parallel Computing_, Oxford University Press, 2004.
+ I. Foster, _Designing and Building Parallel Programs_, Addison-Wesley, 1995.
+ OpenMP Architecture Review Board, _OpenMP Application Programming Interface, Version 5.2_, 2021.
+ Message Passing Interface Forum, _MPI: A Message-Passing Interface Standard, Version 4.1_, 2023.
+ G. M. Amdahl, "Validity of the single processor approach to achieving large scale computing
  capabilities," _AFIPS Conference Proceedings_, vol. 30, pp. 483–485, 1967.
+ I. Sobel and G. Feldman, "A 3×3 isotropic gradient operator for image processing," Stanford AI
  Project, 1968.
+ M. K. Pektürk, _CSE464 Parallel Programming lecture notes_, Istanbul Health and Technology University, 2026.
