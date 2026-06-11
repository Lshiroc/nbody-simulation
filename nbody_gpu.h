#ifndef NBODY_GPU_H
#define NBODY_GPU_H

#include <cmath>

const int DEFAULT_N = 2048;
const int DIM = 2;
const double DT = 0.02;
const int NUM_STEPS = 2000;
const int WIDTH = 800;
const int HEIGHT = 700;
const double G = 1.0;
const double SOFTENING = 2.0;
const int BLOCK_SIZE = 256;

// p[0] anchors the system; the rest orbit it on roughly circular paths.
const double CENTRAL_MASS = 5e5;
const double ORBITER_MASS = 100;

class Particle {
public:
    double mass = ORBITER_MASS;
    double pos[DIM] = {};
    double velocity[DIM] = {};
    double force[DIM] = {};
};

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

#endif
