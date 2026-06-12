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

public:
    Quad();
    void set_boundaries(float ltx, float lty, float brx, float bry);
    void add_child(Particle *p);
    // void calc_center_of_mass();
    void calc_force_from(Particle *p1, Particle *p2);
};
