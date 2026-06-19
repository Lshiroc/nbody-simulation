#ifndef NBODY_BH_GPU_H
#define NBODY_BH_GPU_H

#include "nbody_common.h"
#include "quad.h"
#include <vector>

namespace nbody_bh_gpu {

constexpr int DEFAULT_N = 1000;
constexpr int BLOCK_SIZE = 256;
constexpr int BH_STACK_DEPTH = 128;
constexpr float BH_THETA = 0.5f;

// Flattened representation of one quad-tree node.
// Built on CPU each step, then copied to GPU for traversal.
struct GpuNode {
    float com[DIM];       // center of mass
    float mass;           // total mass of this subtree
    float size;           // side length of this quad (for theta test)
    int child_particle;   // particle index if leaf, else -1
    int children[4];      // node indices (topL,topR,botL,botR), -1 if absent
};

class NBody {
public:
    int n;
    Quad q;
    std::vector<Particle> p;
    std::vector<GpuNode> nodes_h;

    explicit NBody(int n) : n(n), p(n) {}

    void assign_pos();
    void flatten_tree();
};

void run(const SimConfig &cfg);

} // namespace nbody_bh_gpu

#endif
