#ifndef NBODY_COMMON_H
#define NBODY_COMMON_H

#include <string>

constexpr int DIM = 2;
constexpr double DT = 0.02;
constexpr int WIDTH = 800;
constexpr int HEIGHT = 600;
constexpr double G = 1.0;
constexpr double SOFTENING = 2.0;

// p[0] anchors the system; the rest orbit it on roughly circular paths.
constexpr double CENTRAL_MASS = 5e5;
constexpr double ORBITER_MASS = 100;

struct Particle {
    double mass = ORBITER_MASS;
    double pos[DIM] = {};
    double velocity[DIM] = {};
    double force[DIM] = {};
};

// Common simulation parameters shared by every implementation.
struct SimConfig {
    int n = 0;            // 0 means "use the implementation's default"
    int num_steps = 2000;
    bool gui = true;
    bool profile = false; // print per-step CSV timing to stdout
};

// Adds the gravitational force exerted by a mass at `pos` on `target`
// to target->force (Newton's law of gravitation, softened).
void accumulate_gravity(Particle *target, const double pos[DIM], double mass);

#endif
