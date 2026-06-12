#ifndef NBODY_GPU_TILED_H
#define NBODY_GPU_TILED_H

#include "nbody_common.h"

namespace nbody_gpu_tiled {

constexpr int DEFAULT_N = 2048;
constexpr int BLOCK_SIZE = 256;

class NBody {
public:
    int n;
    int n_padded;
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

} // namespace nbody_gpu_tiled

#endif
