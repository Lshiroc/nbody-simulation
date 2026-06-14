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
};

#endif
