#include "nbody_gpu.h"
#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <opencv2/opencv.hpp>

int main(int argc, char const *argv[]) {
    std::srand(static_cast<unsigned>(std::time(nullptr)));

    NBody nbody;
    nbody.n = DEFAULT_N;
    nbody.n_padded = ((nbody.n + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE;

    nbody.p_h = (Particle *)malloc(nbody.n_padded * sizeof(Particle));
    nbody.assign_pos();

    // Pad with zero-mass particles so every block has a full BLOCK_SIZE
    // tile to load, with no effect on the real particles' forces.
    for (int i = nbody.n; i < nbody.n_padded; ++i)
        nbody.p_h[i].mass = 0.0;

    cudaError_t cudaErr = cudaMalloc((void**)&nbody.p_d, nbody.n_padded * sizeof(Particle));
    if (cudaErr != cudaSuccess) {
        printf("Could not allocate device memory for particles: %s\n", cudaGetErrorString(cudaErr));
        return 1;
    }
    cudaMemcpy(nbody.p_d, nbody.p_h, nbody.n_padded * sizeof(Particle), cudaMemcpyHostToDevice);

    Particle *history_d;
    cudaMalloc((void**)&history_d, (size_t)NUM_STEPS * nbody.n * sizeof(Particle));
    Particle *history_h = (Particle *)malloc((size_t)NUM_STEPS * nbody.n * sizeof(Particle));

    dim3 dim_block(BLOCK_SIZE);
    dim3 dim_grid(nbody.n_padded / BLOCK_SIZE);
    size_t shared_mem_size = BLOCK_SIZE * sizeof(Particle);

    for (int step = 0; step < NUM_STEPS; ++step) {
        comp_force_kernel<<<dim_grid, dim_block, shared_mem_size>>>(nbody);
        comp_motion_kernel<<<dim_grid, dim_block>>>(nbody, history_d, step);
    }
    cudaDeviceSynchronize();

    cudaMemcpy(history_h, history_d, (size_t)NUM_STEPS * nbody.n * sizeof(Particle), cudaMemcpyDeviceToHost);

    cv::namedWindow("N-Body Simulation", cv::WINDOW_AUTOSIZE);
    for (int step = 0; step < NUM_STEPS; ++step) {
        cv::Mat frame = cv::Mat::zeros(HEIGHT, WIDTH, CV_8UC3);
        for (int i = 0; i < nbody.n; ++i) {
            const Particle &p = history_h[step * nbody.n + i];
            cv::Point center(static_cast<int>(p.pos[0]), static_cast<int>(p.pos[1]));
            cv::circle(frame, center, 2, cv::Scalar(255, 255, 255), cv::FILLED);
        }

        cv::imshow("N-Body Simulation", frame);
        if (cv::waitKey(10) == 27) // ESC to quit
            break;
    }

    cudaFree(nbody.p_d);
    cudaFree(history_d);
    free(nbody.p_h);
    free(history_h);

    return 0;
}
