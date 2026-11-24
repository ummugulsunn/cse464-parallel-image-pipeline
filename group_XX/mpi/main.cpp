// =============================================================
// CSE464 Parallel Programming - Term Project
// MPI version of the 3-stage image processing pipeline
//
//   1) Preprocess  : RGB -> Grayscale + normalization to [0, 1]
//   2) Process     : Sobel edge detection (3x3 kernel convolution,
//                    i.e. a small matrix multiply-accumulate per pixel)
//   3) Postprocess : Thresholding -> binary edge image (0 / 255)
//
// Data decomposition: the image is split into horizontal row blocks.
// Process k owns rows  k*H/p ... (k+1)*H/p - 1  (works for any p).
//
// MPI functions used:
//   - MPI_Bcast            : image size and the global max gradient
//   - MPI_Scatterv         : send each process its block of rows
//   - MPI_Send / MPI_Recv  : halo exchange (1 border row with each neighbor),
//                            needed because the 3x3 Sobel kernel reads the
//                            row above and the row below
//   - MPI_Reduce (MAX/SUM) : global max gradient, total edge pixels, timings
//   - MPI_Gatherv          : collect the result blocks on the root
//
// Usage : mpiexec -n <N> mpi_pipeline <input_image> [output_image]
// =============================================================

#include <mpi.h>
#include <opencv2/opencv.hpp>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

// ---------------- Pipeline parameters ----------------
const int   MIN_WIDTH  = 3840;   // 4K width  (mandatory minimum size)
const int   MIN_HEIGHT = 2160;   // 4K height
const int   REPEAT     = 5;      // timed runs, times are averaged
const int   WARMUP     = 1;      // untimed first run
const float THRESHOLD  = 0.25f;  // edge if gradient >= 25% of the max gradient
const int   ROOT       = 0;      // root process: loads and saves the image
const int   HALO_TAG   = 0;      // message tag for the halo rows

// Sobel kernels (3x3 matrices). Gx finds vertical edges, Gy horizontal edges.
const float KX[3][3] = {{-1.0f, 0.0f, 1.0f},
                        {-2.0f, 0.0f, 2.0f},
                        {-1.0f, 0.0f, 1.0f}};
const float KY[3][3] = {{-1.0f, -2.0f, -1.0f},
                        { 0.0f,  0.0f,  0.0f},
                        { 1.0f,  2.0f,  1.0f}};

// -------------------------------------------------------------
// STAGE 1 - PREPROCESS (local rows only)
// Writes into rows 1..n of the extended gray buffer; row 0 and
// row n+1 are reserved for the halo rows of the neighbors.
// -------------------------------------------------------------
void preprocess(const cv::Mat& bgr, cv::Mat& gray_ext) {
    for (int y = 0; y < bgr.rows; y++) {
        const cv::Vec3b* in = bgr.ptr<cv::Vec3b>(y);
        float* out = gray_ext.ptr<float>(y + 1);
        for (int x = 0; x < bgr.cols; x++) {
            out[x] = (0.114f * in[x][0] + 0.587f * in[x][1] + 0.299f * in[x][2]) / 255.0f;
        }
    }
}

// -------------------------------------------------------------
// Halo exchange between two neighbor processes.
// The lower rank sends first, the upper rank receives first, so
// the blocking MPI_Send / MPI_Recv pair can never deadlock.
// -------------------------------------------------------------
void exchange_row(int partner, bool i_am_lower, float* send_row, float* recv_row, int n) {
    if (i_am_lower) {
        MPI_Send(send_row, n, MPI_FLOAT, partner, HALO_TAG, MPI_COMM_WORLD);
        MPI_Recv(recv_row, n, MPI_FLOAT, partner, HALO_TAG, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    } else {
        MPI_Recv(recv_row, n, MPI_FLOAT, partner, HALO_TAG, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Send(send_row, n, MPI_FLOAT, partner, HALO_TAG, MPI_COMM_WORLD);
    }
}

// Two phases: first the pairs (0,1), (2,3), ... then (1,2), (3,4), ...
// In each phase a process talks to at most one neighbor.
void halo_exchange(cv::Mat& gray_ext, int local_rows, int rank, int size) {
    const int cols = gray_ext.cols;
    for (int phase = 0; phase < 2; phase++) {
        if (rank % 2 == phase) {
            // I am the lower rank of the pair (rank, rank + 1):
            // send my last row down, receive their first row as my bottom halo
            if (rank + 1 < size)
                exchange_row(rank + 1, true, gray_ext.ptr<float>(local_rows),
                             gray_ext.ptr<float>(local_rows + 1), cols);
        } else {
            // I am the upper rank of the pair (rank - 1, rank):
            // send my first row up, receive their last row as my top halo
            if (rank - 1 >= 0)
                exchange_row(rank - 1, false, gray_ext.ptr<float>(1),
                             gray_ext.ptr<float>(0), cols);
        }
    }
}

// -------------------------------------------------------------
// STAGE 2 - PROCESS (matrix multiplication part, local rows only)
//     Gx = sum_ij KX[i][j] * P[y+i-1][x+j-1]
//     Gy = sum_ij KY[i][j] * P[y+i-1][x+j-1]
//     magnitude = sqrt(Gx^2 + Gy^2)
// first_row is the global index of my first row, used to detect
// the top and bottom border of the whole image.
// Returns the largest magnitude in my block.
// -------------------------------------------------------------
float process_stage(const cv::Mat& gray_ext, cv::Mat& mag, int first_row, int total_rows) {
    const int cols = gray_ext.cols;
    float local_max = 0.0f;

    for (int l = 0; l < mag.rows; l++) {
        float* out = mag.ptr<float>(l);
        int global_y = first_row + l;
        if (global_y == 0 || global_y == total_rows - 1) {  // image border row
            for (int x = 0; x < cols; x++) out[x] = 0.0f;
            continue;
        }
        out[0] = 0.0f;
        out[cols - 1] = 0.0f;
        for (int x = 1; x < cols - 1; x++) {
            float gx = 0.0f, gy = 0.0f;
            for (int i = 0; i < 3; i++) {
                // local row l is row l+1 in the extended buffer
                const float* row = gray_ext.ptr<float>(l + i);
                for (int j = 0; j < 3; j++) {
                    float p = row[x + j - 1];
                    gx += KX[i][j] * p;
                    gy += KY[i][j] * p;
                }
            }
            float m = std::sqrt(gx * gx + gy * gy);
            out[x] = m;
            if (m > local_max) local_max = m;
        }
    }
    return local_max;
}

// -------------------------------------------------------------
// STAGE 3 - POSTPROCESS (local rows only)
// Uses the GLOBAL max (from MPI_Reduce + MPI_Bcast) so every
// process applies exactly the same threshold.
// -------------------------------------------------------------
long long postprocess(const cv::Mat& mag, float max_val, cv::Mat& out) {
    long long count = 0;
    const float limit = THRESHOLD * max_val;
    for (int y = 0; y < mag.rows; y++) {
        const float* in = mag.ptr<float>(y);
        unsigned char* o = out.ptr<unsigned char>(y);
        for (int x = 0; x < mag.cols; x++) {
            bool edge = (max_val > 0.0f) && (in[x] >= limit);
            o[x] = edge ? 255 : 0;
            if (edge) count++;
        }
    }
    return count;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    std::string out_path = (argc >= 3) ? argv[2] : "output_mpi.png";

    // ---- Root loads the image (JPEG or PNG) ----
    cv::Mat img;
    int dims[2] = {0, 0};  // rows, cols
    if (rank == ROOT) {
        if (argc < 2) {
            std::cerr << "Usage: mpiexec -n <N> " << argv[0] << " <input_image> [output_image]\n";
        } else {
            img = cv::imread(argv[1], cv::IMREAD_COLOR);
            if (img.empty()) {
                std::cerr << "Failed to load image: " << argv[1] << "\n";
            } else {
                // Minimum 4K: smaller images are scaled up once (not timed)
                if (img.cols < MIN_WIDTH || img.rows < MIN_HEIGHT)
                    cv::resize(img, img, cv::Size(MIN_WIDTH, MIN_HEIGHT), 0, 0, cv::INTER_LINEAR);
                if (!img.isContinuous()) img = img.clone();  // Scatterv needs one memory block
                dims[0] = img.rows;
                dims[1] = img.cols;
            }
        }
    }

    // ---- Everyone learns the image size (rows = 0 means "error, stop") ----
    MPI_Bcast(dims, 2, MPI_INT, ROOT, MPI_COMM_WORLD);
    const int rows = dims[0], cols = dims[1];
    if (rows == 0 || rows < size) {
        if (rank == ROOT && rows != 0) std::cerr << "More processes than image rows\n";
        MPI_Finalize();
        return 1;
    }

    // ---- Row block of every process (block decomposition) ----
    std::vector<int> send_counts(size), displs(size), out_counts(size), out_displs(size);
    for (int k = 0; k < size; k++) {
        int first = k * rows / size;
        int last  = (k + 1) * rows / size;    // exclusive
        send_counts[k] = (last - first) * cols * 3;  // BGR bytes
        displs[k]      = first * cols * 3;
        out_counts[k]  = (last - first) * cols;      // 1 byte per output pixel
        out_displs[k]  = first * cols;
    }
    const int first_row  = rank * rows / size;
    const int local_rows = (rank + 1) * rows / size - first_row;

    // Local buffers. gray_ext has 2 extra rows for the halos.
    cv::Mat local_bgr(local_rows, cols, CV_8UC3);
    cv::Mat gray_ext = cv::Mat::zeros(local_rows + 2, cols, CV_32F);
    cv::Mat local_mag(local_rows, cols, CV_32F);
    cv::Mat local_out(local_rows, cols, CV_8U);
    cv::Mat result;
    if (rank == ROOT) result.create(rows, cols, CV_8U);

    // Timings: [0] preprocess, [1] process, [2] postprocess,
    //          [3] communication, [4] total wall time
    double t_sum[5] = {0, 0, 0, 0, 0};
    float global_max = 0.0f;
    long long total_edges = 0;

    for (int r = 0; r < WARMUP + REPEAT; r++) {
        MPI_Barrier(MPI_COMM_WORLD);  // start every run together
        double t0 = MPI_Wtime();

        // (comm) Root sends each process its block of rows
        MPI_Scatterv(rank == ROOT ? img.data : nullptr, send_counts.data(), displs.data(),
                     MPI_UNSIGNED_CHAR, local_bgr.data, send_counts[rank],
                     MPI_UNSIGNED_CHAR, ROOT, MPI_COMM_WORLD);
        double t1 = MPI_Wtime();

        // Stage 1
        preprocess(local_bgr, gray_ext);
        double t2 = MPI_Wtime();

        // (comm) Neighbors exchange one border row each
        halo_exchange(gray_ext, local_rows, rank, size);
        double t3 = MPI_Wtime();

        // Stage 2
        float local_max = process_stage(gray_ext, local_mag, first_row, rows);
        double t4 = MPI_Wtime();

        // (comm) Global max: reduce to root, then broadcast back to everyone
        MPI_Reduce(&local_max, &global_max, 1, MPI_FLOAT, MPI_MAX, ROOT, MPI_COMM_WORLD);
        MPI_Bcast(&global_max, 1, MPI_FLOAT, ROOT, MPI_COMM_WORLD);
        double t5 = MPI_Wtime();

        // Stage 3
        long long local_edges = postprocess(local_mag, global_max, local_out);
        double t6 = MPI_Wtime();

        // (comm) Total edge count and the final image on the root
        MPI_Reduce(&local_edges, &total_edges, 1, MPI_LONG_LONG, MPI_SUM, ROOT, MPI_COMM_WORLD);
        MPI_Gatherv(local_out.data, out_counts[rank], MPI_UNSIGNED_CHAR,
                    rank == ROOT ? result.data : nullptr, out_counts.data(), out_displs.data(),
                    MPI_UNSIGNED_CHAR, ROOT, MPI_COMM_WORLD);
        double t7 = MPI_Wtime();

        if (r < WARMUP) continue;  // do not count the warm-up run
        t_sum[0] += (t2 - t1) * 1000.0;
        t_sum[1] += (t4 - t3) * 1000.0;
        t_sum[2] += (t6 - t5) * 1000.0;
        t_sum[3] += ((t1 - t0) + (t3 - t2) + (t5 - t4) + (t7 - t6)) * 1000.0;
        t_sum[4] += (t7 - t0) * 1000.0;
    }

    // The slowest process decides the parallel time -> take the MAX over ranks
    double t_max[5];
    MPI_Reduce(t_sum, t_max, 5, MPI_DOUBLE, MPI_MAX, ROOT, MPI_COMM_WORLD);

    if (rank == ROOT) {
        for (double& t : t_max) t /= REPEAT;
        cv::imwrite(out_path, result);

        std::printf("Version       : mpi (%d processes)\n", size);
        std::printf("Image         : %d x %d (%d pixels)\n", cols, rows, cols * rows);
        std::printf("Max gradient  : %.4f   Edge pixels: %lld\n", global_max, total_edges);
        std::printf("Preprocess    : %9.3f ms\n", t_max[0]);
        std::printf("Process       : %9.3f ms\n", t_max[1]);
        std::printf("Postprocess   : %9.3f ms\n", t_max[2]);
        std::printf("Communication : %9.3f ms\n", t_max[3]);
        std::printf("Total (wall)  : %9.3f ms (average of %d runs)\n", t_max[4], REPEAT);
        std::printf("CSV,mpi,%d,-,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                    size, t_max[0], t_max[1], t_max[2], t_max[4], t_max[3]);
        std::printf("Output saved  : %s\n", out_path.c_str());
    }

    MPI_Finalize();
    return 0;
}
