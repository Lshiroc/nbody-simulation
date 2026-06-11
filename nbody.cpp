#include "nbody.h"
#include <iostream>
#include <cstdlib>

void NBody::assign_pos() {
    const double cx = WIDTH / 2.0;
    const double cy = HEIGHT / 2.0;
    const double radius_min = 40.0;
    const double radius_max = 120.0;
    const double two_pi = 2.0 * std::acos(-1.0);

    p[0].mass = CENTRAL_MASS;
    p[0].pos[0] = cx;
    p[0].pos[1] = cy;

    for (int i = 1; i < n; ++i) {
        double radius = radius_min + (std::rand() / (double)RAND_MAX) * (radius_max - radius_min);
        double angle = (std::rand() / (double)RAND_MAX) * two_pi;

        p[i].mass = ORBITER_MASS;
        p[i].pos[0] = cx + radius * std::cos(angle);
        p[i].pos[1] = cy + radius * std::sin(angle);

        // Tangential velocity for a circular orbit around the central body: v = sqrt(G * M / r)
        double speed = std::sqrt(G * CENTRAL_MASS / radius);
        p[i].velocity[0] = -speed * std::sin(angle);
        p[i].velocity[1] = speed * std::cos(angle);
    }
};

void NBody::comp_force(int idx) {
    double res[DIM] = {0, 0};
    for (int i = 0; i < n; ++i) {
        if (idx == i)
            continue;

        double sub[DIM];
        sub[0] = this->p[i].pos[0] - this->p[idx].pos[0];
        sub[1] = this->p[i].pos[1] - this->p[idx].pos[1];

        double dist_sq = sub[0]*sub[0] + sub[1]*sub[1] + SOFTENING*SOFTENING;
        double dist = std::sqrt(dist_sq);
        double dist_cubed = dist_sq * dist;

        sub[0] /= dist_cubed;
        sub[1] /= dist_cubed;

        sub[0] *= this->p[i].mass;
        sub[1] *= this->p[i].mass;

        sub[0] *= G;
        sub[1] *= G;

        res[0] += sub[0];
        res[1] += sub[1];
    }

    this->p[idx].force[0] = res[0];
    this->p[idx].force[1] = res[1];
}

void NBody::comp_velocity(int idx) {
    double vel[DIM];
    vel[0] = this->p[idx].force[0]*DT;
    vel[1] = this->p[idx].force[1]*DT;

    vel[0] += this->p[idx].velocity[0];
    vel[1] += this->p[idx].velocity[1];

    this->p[idx].velocity[0] = vel[0];
    this->p[idx].velocity[1] = vel[1];
}

void NBody::comp_pos(int idx) {
    double pos[DIM];
    pos[0] = this->p[idx].velocity[0]*DT;
    pos[1] = this->p[idx].velocity[1]*DT;

    pos[0] += this->p[idx].pos[0];
    pos[1] += this->p[idx].pos[1];

    this->p[idx].pos[0] = pos[0];
    this->p[idx].pos[1] = pos[1];
}

void NBody::comp_all() {
    for (int i = 0; i < n; ++i)
        comp_force(i);

    for (int i = 0; i < n; ++i) {
        comp_velocity(i);
        comp_pos(i);
    }
}
