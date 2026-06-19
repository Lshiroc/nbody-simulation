#include "nbody_gpu_tiled.h"
#include "render.h"

#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <ctime>
#include <chrono>
#include <opencv2/opencv.hpp>

namespace nbody_gpu_tiled {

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

// Tile-based force computation: each block stages BLOCK_SIZE particles in
// shared memory at a time so every thread reuses them, cutting global
// memory traffic from O(n) to O(n / BLOCK_SIZE) loads per particle.
__device__ void NBody::comp_force(int idx) {
    extern __shared__ Particle tile[];

    const double my_x = p_d[idx].pos[0];
    const double my_y = p_d[idx].pos[1];
    double res[DIM] = {0.0, 0.0};

    for (int tile_start = 0; tile_start < n_padded; tile_start += blockDim.x) {
        tile[threadIdx.x] = p_d[tile_start + threadIdx.x];
        __syncthreads();

        for (int k = 0; k < blockDim.x; ++k) {
            int j = tile_start + k;
            if (j == idx || tile[k].mass == 0.0)
                continue;

            double sub[DIM];
            sub[0] = tile[k].pos[0] - my_x;
            sub[1] = tile[k].pos[1] - my_y;

            double dist_sq = sub[0]*sub[0] + sub[1]*sub[1] + SOFTENING*SOFTENING;
            double dist = sqrt(dist_sq);
            double dist_cubed = dist_sq * dist;

            double f = G * tile[k].mass / dist_cubed;
            res[0] += sub[0] * f;
            res[1] += sub[1] * f;
        }
        __syncthreads();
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
    nbody.n_padded = ((nbody.n + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE;

    nbody.p_h = (Particle *)malloc(nbody.n_padded * sizeof(Particle));
    nbody.assign_pos();

    // Pad with zero-mass particles so every block has a full BLOCK_SIZE
    // tile to load, with no effect on the real particles' forces.
    for (int i = nbody.n; i < nbody.n_padded; ++i)
        nbody.p_h[i].mass = 0.0;

    cudaMalloc((void**)&nbody.p_d, nbody.n_padded * sizeof(Particle));
    cudaMemcpy(nbody.p_d, nbody.p_h, nbody.n_padded * sizeof(Particle), cudaMemcpyHostToDevice);

    Particle *history_d;
    cudaMalloc((void**)&history_d, (size_t)cfg.num_steps * nbody.n * sizeof(Particle));
    Particle *history_h = (Particle *)malloc((size_t)cfg.num_steps * nbody.n * sizeof(Particle));

    dim3 dim_block(BLOCK_SIZE);
    dim3 dim_grid(nbody.n_padded / BLOCK_SIZE);
    size_t shared_mem_size = BLOCK_SIZE * sizeof(Particle);

    cudaEvent_t ev0, ev1, ev2;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventCreate(&ev2);

    if (cfg.profile)
        std::printf("impl,n,step,force_ms,motion_ms\n");

    double total_force = 0, total_motion = 0;
    for (int step = 0; step < cfg.num_steps; ++step) {
        cudaEventRecord(ev0);
        comp_force_kernel<<<dim_grid, dim_block, shared_mem_size>>>(nbody);
        cudaEventRecord(ev1);
        comp_motion_kernel<<<dim_grid, dim_block>>>(nbody, history_d, step);
        cudaEventRecord(ev2);
        cudaEventSynchronize(ev2);

        if (cfg.profile) {
            float force_ms = 0, motion_ms = 0;
            cudaEventElapsedTime(&force_ms, ev0, ev1);
            cudaEventElapsedTime(&motion_ms, ev1, ev2);
            total_force  += force_ms;
            total_motion += motion_ms;
            std::printf("gpu-tiled,%d,%d,%.3f,%.3f\n", nbody.n, step, force_ms, motion_ms);
        }
    }
    cudaDeviceSynchronize();

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaEventDestroy(ev2);

    if (cfg.profile)
        std::printf("# avg force: %.3f ms  avg motion: %.3f ms  over %d steps\n",
                    total_force / cfg.num_steps, total_motion / cfg.num_steps, cfg.num_steps);

    cudaMemcpy(history_h, history_d, (size_t)cfg.num_steps * nbody.n * sizeof(Particle), cudaMemcpyDeviceToHost);

    if (cfg.gui) {
        cv::Mat frame;
        cv::namedWindow("N-Body GPU Tiled", cv::WINDOW_AUTOSIZE);
        for (int step = 0; step < cfg.num_steps; ++step) {
            render_frame(frame, history_h + step * nbody.n, nbody.n);
            cv::imshow("N-Body GPU Tiled", frame);
            if (cv::waitKey(10) == 27)
                break;
        }
    }

    cudaFree(nbody.p_d);
    cudaFree(history_d);
    free(nbody.p_h);
    free(history_h);
}

} // namespace nbody_gpu_tiled
