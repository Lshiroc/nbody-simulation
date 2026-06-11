#ifndef NBODY_H
#define NBODY_H

#include <vector>
#include <cmath>

const int DEFAULT_N = 1000;
const int DIM = 2;
const double DT = 0.02;
const int NUM_STEPS = 2000;
const int WIDTH = 800;
const int HEIGHT = 600;
const double G = 1.0;
const double SOFTENING = 2.0;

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
    int n = DEFAULT_N;
    std::vector<Particle> p = std::vector<Particle>(n);

    void assign_pos();
    void comp_force(int idx);
    void comp_velocity(int idx);
    void comp_pos(int idx);
    void comp_all();
};

#endif
