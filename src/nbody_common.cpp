#include "nbody_common.h"
#include <cmath>

void accumulate_gravity(Particle *target, const double pos[DIM], double mass) {
    double sub[DIM];
    sub[0] = pos[0] - target->pos[0];
    sub[1] = pos[1] - target->pos[1];

    double dist_sq = sub[0]*sub[0] + sub[1]*sub[1] + SOFTENING*SOFTENING;
    double dist = std::sqrt(dist_sq);
    double dist_cubed = dist_sq * dist;

    double f = G * mass / dist_cubed;
    target->force[0] += f * sub[0];
    target->force[1] += f * sub[1];
}
