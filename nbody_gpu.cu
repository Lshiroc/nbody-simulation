#include "nbody_gpu.h"
#include <stdio.h>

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
