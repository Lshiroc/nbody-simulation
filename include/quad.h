#ifndef QUAD_H
#define QUAD_H

#include <iostream>
#include "nbody_common.h"

const float theta = 0.5;

class Quad {
    Quad *topLeftTree;
    Quad *topRightTree;
    Quad *botLeftTree;
    Quad *botRightTree;

    Particle *child;
    float topLeftPos[DIM];
    float botRightPos[DIM];
    float center_of_mass[DIM];
    float total_mass;

    Quad *get_quadrant(Particle *p);

public:
    Quad();
    ~Quad();
    void set_boundaries(float ltx, float lty, float brx, float bry);
    void add_child(Particle *p);
    void apply_force(Particle *p);
    void clear();
    bool has_subquads();

    const float *get_com() const { return center_of_mass; }
    float get_total_mass() const { return total_mass; }
    float get_size() const { return botRightPos[0] - topLeftPos[0]; }
    Particle *get_child() const { return child; }
    Quad *get_subquad(int i) const;
};

#endif
