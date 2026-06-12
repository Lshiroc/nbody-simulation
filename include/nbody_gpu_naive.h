#ifndef NBODY_GPU_NAIVE_H
#define NBODY_GPU_NAIVE_H

#include "nbody_common.h"

namespace nbody_gpu_naive {

constexpr int DEFAULT_N = 2048;
constexpr int BLOCK_SIZE = 256;

// Direct O(n^2) force computation: every thread reads every other
// particle straight from global memory, with no shared-memory staging.
class NBody {
public:
    int n;
    Particle *p_h;
    Particle *p_d;

    __host__ void assign_pos();
    __device__ void comp_force(int idx);
    __device__ void comp_velocity(int idx);
    __device__ void comp_pos(int idx);
};

__global__ void comp_force_kernel(NBody nbody);
__global__ void comp_motion_kernel(NBody nbody, Particle *history, int step);

void run(const SimConfig &cfg);

} // namespace nbody_gpu_naive

#endif
