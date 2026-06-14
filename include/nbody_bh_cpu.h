#ifndef NBODY_BH_CPU_H
#define NBODY_BH_CPU_H

#include "nbody_common.h"
#include "quad.h"
#include <vector>

namespace nbody_bh_cpu {

constexpr int DEFAULT_N = 1000;

class NBody {
public:
    int n;
    Quad q;
    std::vector<Particle> p;

    explicit NBody(int n) : n(n), p(n) {}

    void assign_pos();
    void comp_velocity(int idx);
    void comp_pos(int idx);
    void comp_all();
};

void run(const SimConfig &cfg);

} // namespace nbody_bh_cpu

#endif
