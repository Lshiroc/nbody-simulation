#include "nbody_bh_gpu.h"
#include "nbody_common.h"
#include "quad.h"
#include "render.h"

#include <cmath>
#include <cstdlib>
#include <ctime>
#include <chrono>
#include <cstdio>
#include <opencv2/opencv.hpp>

namespace nbody_bh_gpu {

// CPU: position initialisation

void NBody::assign_pos() {
    const double cx = WIDTH / 2.0;
    const double cy = HEIGHT / 2.0;
    const double radius_min = 40.0;
    const double radius_max = 120.0;
    const double two_pi = 2.0 * std::acos(-1.0);

    p[0].mass    = CENTRAL_MASS;
    p[0].pos[0]  = cx;
    p[0].pos[1]  = cy;
    q.add_child(&p[0]);

    for (int i = 1; i < n; ++i) {
        double radius = radius_min + (std::rand() / (double)RAND_MAX) * (radius_max - radius_min);
        double angle  = (std::rand() / (double)RAND_MAX) * two_pi;

        p[i].mass      = ORBITER_MASS;
        p[i].pos[0]    = cx + radius * std::cos(angle);
        p[i].pos[1]    = cy + radius * std::sin(angle);

        double speed   = std::sqrt(G * CENTRAL_MASS / radius);
        p[i].velocity[0] = -speed * std::sin(angle);
        p[i].velocity[1] =  speed * std::cos(angle);
        q.add_child(&p[i]);
    }
}

// CPU: flatten pointer-tree into flat arrays

// Recursively writes `quad` (and its subtree) into `nodes` and returns the
// index it was assigned.  Must be called with a reserved vector to avoid
// reallocation invalidating indices mid-recursion.
static int flatten_node(Quad *quad, std::vector<GpuNode> &nodes, Particle *base) {
    int idx = (int)nodes.size();
    nodes.push_back(GpuNode{});

    nodes[idx].com[0] = quad->get_com()[0];
    nodes[idx].com[1] = quad->get_com()[1];
    nodes[idx].mass = quad->get_total_mass();
    nodes[idx].size = quad->get_size();
    nodes[idx].child_particle = -1;
    for (int i = 0; i < 4; ++i)
        nodes[idx].children[i] = -1;

    if (quad->has_subquads()) {
        for (int i = 0; i < 4; ++i) {
            Quad *sub = quad->get_subquad(i);
            if (sub)
                nodes[idx].children[i] = flatten_node(sub, nodes, base);
        }
    } else if (quad->get_child()) {
        nodes[idx].child_particle = (int)(quad->get_child() - base);
    }

    return idx;
}

void NBody::flatten_tree() {
    nodes_h.clear();
    nodes_h.reserve(4 * n); // upper bound avoids reallocation mid-recursion
    flatten_node(&q, nodes_h, p.data());
}

// GPU: device-side gravity helper

__device__ static void accumulate_bh(double *res,
                                     double my_x, double my_y,
                                     double src_x, double src_y, double mass) {
    double dx = src_x - my_x;
    double dy = src_y - my_y;
    double dist_sq = dx*dx + dy*dy + (double)SOFTENING*(double)SOFTENING;
    double dist = sqrt(dist_sq);
    double f = (double)G * mass / (dist_sq * dist);
    res[0] += dx * f;
    res[1] += dy * f;
}

// GPU: force kernel
// One thread per particle. Each thread traverses the flattened quad-tree
// using a local stack (no recursion, no host pointers needed on device).

__global__ void comp_force_kernel(Particle *p, GpuNode *nodes, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double my_x = p[idx].pos[0];
    double my_y = p[idx].pos[1];
    double res[2] = {0.0, 0.0};

    int stack[BH_STACK_DEPTH];
    int sp = 0;
    stack[sp++] = 0; // root node index

    while (sp > 0) {
        int ni = stack[--sp];
        GpuNode node = nodes[ni]; // load node into registers

        bool is_leaf = (node.children[0] == -1 && node.children[1] == -1 &&
                        node.children[2] == -1 && node.children[3] == -1);

        if (is_leaf) {
            // Single body: accumulate directly (skip if this is our own particle)
            if (node.child_particle != -1 && node.child_particle != idx) {
                accumulate_bh(res, my_x, my_y,
                              p[node.child_particle].pos[0],
                              p[node.child_particle].pos[1],
                              p[node.child_particle].mass);
            }
        } else {
            double dx = (double)node.com[0] - my_x;
            double dy = (double)node.com[1] - my_y;
            double dist = sqrt(dx*dx + dy*dy);

            // Theta criterion: if node is far enough, treat as single mass
            if (dist > 0.0 && (double)node.size / dist < (double)BH_THETA) {
                accumulate_bh(res, my_x, my_y,
                              node.com[0], node.com[1], node.mass);
            } else {
                // Too close: push children for traversal
                for (int i = 0; i < 4; ++i) {
                    if (node.children[i] != -1)
                        stack[sp++] = node.children[i];
                }
            }
        }
    }

    p[idx].force[0] = res[0];
    p[idx].force[1] = res[1];
}

// GPU: motion kernel

__global__ void comp_motion_kernel(Particle *p, int n, Particle *history, int step) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    p[idx].velocity[0] += p[idx].force[0] * DT;
    p[idx].velocity[1] += p[idx].force[1] * DT;
    p[idx].pos[0] += p[idx].velocity[0] * DT;
    p[idx].pos[1] += p[idx].velocity[1] * DT;

    history[step * n + idx] = p[idx];
}

// Host: simulation loop

void run(const SimConfig &cfg) {
    std::srand(static_cast<unsigned>(std::time(nullptr)));

    int n = cfg.n > 0 ? cfg.n : DEFAULT_N;

    NBody nbody(n);
    nbody.q.set_boundaries(0, 0, WIDTH, HEIGHT);
    nbody.assign_pos(); // builds positions + initial quad tree

    // Persistent device buffers
    Particle *p_d;
    cudaMalloc(&p_d, n * sizeof(Particle));
    cudaMemcpy(p_d, nbody.p.data(), n * sizeof(Particle), cudaMemcpyHostToDevice);

    GpuNode *nodes_d = nullptr;
    int nodes_cap = 0; // capacity of nodes_d in elements

    Particle *history_d;
    cudaMalloc(&history_d, (size_t)cfg.num_steps * n * sizeof(Particle));
    Particle *history_h = (Particle *)malloc((size_t)cfg.num_steps * n * sizeof(Particle));

    dim3 dim_block(BLOCK_SIZE);
    dim3 dim_grid((n + BLOCK_SIZE - 1) / BLOCK_SIZE);

    cudaEvent_t ev0, ev1, ev2, ev3;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventCreate(&ev2);
    cudaEventCreate(&ev3);

    using clk = std::chrono::high_resolution_clock;

    if (cfg.profile)
        std::printf("impl,n,step,tree_build_ms,h2d_ms,force_ms,motion_ms,d2h_ms\n");

    double tot_tree = 0, tot_h2d = 0, tot_force = 0, tot_motion = 0, tot_d2h = 0;

    for (int step = 0; step < cfg.num_steps; ++step) {
        // Flatten the current CPU tree into a flat array
        auto t_tree0 = clk::now();
        nbody.flatten_tree();
        double tree_ms = std::chrono::duration<double, std::milli>(clk::now() - t_tree0).count();

        // Grow device node buffer on demand
        int node_count = (int)nbody.nodes_h.size();
        if (node_count > nodes_cap) {
            if (nodes_d) cudaFree(nodes_d);
            nodes_cap = node_count * 2;
            cudaMalloc(&nodes_d, nodes_cap * sizeof(GpuNode));
        }

        // Upload particles + tree to GPU
        auto t_h2d0 = clk::now();
        cudaMemcpy(p_d, nbody.p.data(), n * sizeof(Particle), cudaMemcpyHostToDevice);
        cudaMemcpy(nodes_d, nbody.nodes_h.data(), node_count * sizeof(GpuNode), cudaMemcpyHostToDevice);
        double h2d_ms = std::chrono::duration<double, std::milli>(clk::now() - t_h2d0).count();

        // Compute forces (GPU) then integrate (GPU)
        cudaEventRecord(ev0);
        comp_force_kernel <<<dim_grid, dim_block>>>(p_d, nodes_d, n);
        cudaEventRecord(ev1);
        comp_motion_kernel<<<dim_grid, dim_block>>>(p_d, n, history_d, step);
        cudaEventRecord(ev2);

        // Download updated particles so CPU can rebuild the tree next step
        cudaEventSynchronize(ev2);
        auto t_d2h0 = clk::now();
        cudaMemcpy(nbody.p.data(), p_d, n * sizeof(Particle), cudaMemcpyDeviceToHost);
        double d2h_ms = std::chrono::duration<double, std::milli>(clk::now() - t_d2h0).count();

        // Rebuild CPU tree with new positions
        nbody.q.clear();
        for (int i = 0; i < n; ++i)
            nbody.q.add_child(&nbody.p[i]);

        if (cfg.profile) {
            float force_ms = 0, motion_ms = 0;
            cudaEventElapsedTime(&force_ms, ev0, ev1);
            cudaEventElapsedTime(&motion_ms, ev1, ev2);
            tot_tree += tree_ms;
            tot_h2d += h2d_ms;
            tot_force += force_ms;
            tot_motion += motion_ms;
            tot_d2h += d2h_ms;
            std::printf("bh-gpu,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                        n, step, tree_ms, h2d_ms, force_ms, motion_ms, d2h_ms);
        }
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaEventDestroy(ev2);
    cudaEventDestroy(ev3);

    if (cfg.profile)
        std::printf("# avg: tree=%.3f h2d=%.3f force=%.3f motion=%.3f d2h=%.3f ms over %d steps\n",
                    tot_tree/cfg.num_steps, tot_h2d/cfg.num_steps,
                    tot_force/cfg.num_steps, tot_motion/cfg.num_steps,
                    tot_d2h/cfg.num_steps, cfg.num_steps);

    cudaDeviceSynchronize();
    cudaMemcpy(history_h, history_d,
               (size_t)cfg.num_steps * n * sizeof(Particle),
               cudaMemcpyDeviceToHost);

    if (cfg.gui) {
        cv::Mat frame;
        cv::namedWindow("N-Body Barnes-Hut (GPU)", cv::WINDOW_AUTOSIZE);
        for (int step = 0; step < cfg.num_steps; ++step) {
            render_frame(frame, history_h + step * n, n);
            cv::imshow("N-Body Barnes-Hut (GPU)", frame);
            if (cv::waitKey(10) == 27)
                break;
        }
    }

    cudaFree(p_d);
    cudaFree(nodes_d);
    cudaFree(history_d);
    free(history_h);
}

} // namespace nbody_bh_gpu
