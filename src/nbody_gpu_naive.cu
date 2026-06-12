#include "nbody_gpu_naive.h"

#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <ctime>
#include <opencv2/opencv.hpp>

namespace nbody_gpu_naive {

__host__ void NBody::assign_pos() {
    const double cx = WIDTH / 2.0;
    const double cy = HEIGHT / 2.0;
    const double radius_min = 40.0;
    const double radius_max = 120.0;
    const double two_pi = 2.0 * std::acos(-1.0);

    p_h[0].mass = CENTRAL_MASS;
    p_h[0].pos[0] = cx;
    p_h[0].pos[1] = cy;

    for (int i = 1; i < n; ++i) {
        double radius = radius_min + (std::rand() / (double)RAND_MAX) * (radius_max - radius_min);
        double angle = (std::rand() / (double)RAND_MAX) * two_pi;

        p_h[i].mass = ORBITER_MASS;
        p_h[i].pos[0] = cx + radius * std::cos(angle);
        p_h[i].pos[1] = cy + radius * std::sin(angle);

        // Tangential velocity for a circular orbit around the central body: v = sqrt(G * M / r)
        double speed = std::sqrt(G * CENTRAL_MASS / radius);
        p_h[i].velocity[0] = -speed * std::sin(angle);
        p_h[i].velocity[1] = speed * std::cos(angle);
    }
}

// Every thread walks the full particle array in global memory.
__device__ void NBody::comp_force(int idx) {
    const double my_x = p_d[idx].pos[0];
    const double my_y = p_d[idx].pos[1];
    double res[DIM] = {0.0, 0.0};

    for (int j = 0; j < n; ++j) {
        if (j == idx)
            continue;

        double sub[DIM];
        sub[0] = p_d[j].pos[0] - my_x;
        sub[1] = p_d[j].pos[1] - my_y;

        double dist_sq = sub[0]*sub[0] + sub[1]*sub[1] + SOFTENING*SOFTENING;
        double dist = sqrt(dist_sq);
        double dist_cubed = dist_sq * dist;

        double f = G * p_d[j].mass / dist_cubed;
        res[0] += sub[0] * f;
        res[1] += sub[1] * f;
    }

    p_d[idx].force[0] = res[0];
    p_d[idx].force[1] = res[1];
}

__device__ void NBody::comp_velocity(int idx) {
    p_d[idx].velocity[0] += p_d[idx].force[0] * DT;
    p_d[idx].velocity[1] += p_d[idx].force[1] * DT;
}

__device__ void NBody::comp_pos(int idx) {
    p_d[idx].pos[0] += p_d[idx].velocity[0] * DT;
    p_d[idx].pos[1] += p_d[idx].velocity[1] * DT;
}

__global__ void comp_force_kernel(NBody nbody) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nbody.n)
        return;
    nbody.comp_force(idx);
}

__global__ void comp_motion_kernel(NBody nbody, Particle *history, int step) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nbody.n)
        return;

    nbody.comp_velocity(idx);
    nbody.comp_pos(idx);

    history[step * nbody.n + idx] = nbody.p_d[idx];
}

void run(const SimConfig &cfg) {
    std::srand(static_cast<unsigned>(std::time(nullptr)));

    NBody nbody;
    nbody.n = cfg.n > 0 ? cfg.n : DEFAULT_N;

    nbody.p_h = (Particle *)malloc(nbody.n * sizeof(Particle));
    nbody.assign_pos();

    cudaMalloc((void**)&nbody.p_d, nbody.n * sizeof(Particle));
    cudaMemcpy(nbody.p_d, nbody.p_h, nbody.n * sizeof(Particle), cudaMemcpyHostToDevice);

    Particle *history_d;
    cudaMalloc((void**)&history_d, (size_t)cfg.num_steps * nbody.n * sizeof(Particle));
    Particle *history_h = (Particle *)malloc((size_t)cfg.num_steps * nbody.n * sizeof(Particle));

    dim3 dim_block(BLOCK_SIZE);
    dim3 dim_grid((nbody.n + BLOCK_SIZE - 1) / BLOCK_SIZE);

    for (int step = 0; step < cfg.num_steps; ++step) {
        comp_force_kernel<<<dim_grid, dim_block>>>(nbody);
        comp_motion_kernel<<<dim_grid, dim_block>>>(nbody, history_d, step);
    }
    cudaDeviceSynchronize();

    cudaMemcpy(history_h, history_d, (size_t)cfg.num_steps * nbody.n * sizeof(Particle), cudaMemcpyDeviceToHost);

    if (cfg.gui) {
        cv::namedWindow("N-Body Simulation (GPU naive)", cv::WINDOW_AUTOSIZE);
        for (int step = 0; step < cfg.num_steps; ++step) {
            cv::Mat frame = cv::Mat::zeros(HEIGHT, WIDTH, CV_8UC3);
            for (int i = 0; i < nbody.n; ++i) {
                const Particle &p = history_h[step * nbody.n + i];
                cv::Point center(static_cast<int>(p.pos[0]), static_cast<int>(p.pos[1]));
                cv::circle(frame, center, 2, cv::Scalar(255, 255, 255), cv::FILLED);
            }

            cv::imshow("N-Body Simulation (GPU naive)", frame);
            if (cv::waitKey(10) == 27) // ESC to quit
                break;
        }
    }

    cudaFree(nbody.p_d);
    cudaFree(history_d);
    free(nbody.p_h);
    free(history_h);
}

} // namespace nbody_gpu_naive
