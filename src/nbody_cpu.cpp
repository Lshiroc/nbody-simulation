#include "nbody_cpu.h"
#include "render.h"

#include <cmath>
#include <cstdlib>
#include <chrono>
#include <cstdio>
#include <opencv2/opencv.hpp>

namespace nbody_cpu {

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
}

void NBody::comp_force(int idx) {
    double res[DIM] = {0, 0};
    for (int i = 0; i < n; ++i) {
        if (idx == i)
            continue;

        double sub[DIM];
        sub[0] = p[i].pos[0] - p[idx].pos[0];
        sub[1] = p[i].pos[1] - p[idx].pos[1];

        double dist_sq = sub[0]*sub[0] + sub[1]*sub[1] + SOFTENING*SOFTENING;
        double dist = std::sqrt(dist_sq);
        double dist_cubed = dist_sq * dist;

        double f = G * p[i].mass / dist_cubed;
        res[0] += sub[0] * f;
        res[1] += sub[1] * f;
    }

    p[idx].force[0] = res[0];
    p[idx].force[1] = res[1];
}

void NBody::comp_velocity(int idx) {
    p[idx].velocity[0] += p[idx].force[0] * DT;
    p[idx].velocity[1] += p[idx].force[1] * DT;
}

void NBody::comp_pos(int idx) {
    p[idx].pos[0] += p[idx].velocity[0] * DT;
    p[idx].pos[1] += p[idx].velocity[1] * DT;
}

void NBody::comp_all() {
    for (int i = 0; i < n; ++i)
        comp_force(i);

    for (int i = 0; i < n; ++i) {
        comp_velocity(i);
        comp_pos(i);
    }
}

void run(const SimConfig &cfg) {
    using clk = std::chrono::high_resolution_clock;

    int n = cfg.n > 0 ? cfg.n : DEFAULT_N;

    NBody nbody(n);
    nbody.assign_pos();

    cv::Mat frame;
    if (cfg.gui)
        cv::namedWindow("N-Body CPU Brute-force", cv::WINDOW_AUTOSIZE);

    if (cfg.profile)
        std::printf("impl,n,step,step_ms\n");

    double total_ms = 0.0;
    for (int step = 0; step < cfg.num_steps; ++step) {
        auto t0 = clk::now();
        nbody.comp_all();
        double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        total_ms += ms;

        if (cfg.profile)
            std::printf("cpu,%d,%d,%.3f\n", n, step, ms);

        if (cfg.gui) {
            render_frame(frame, nbody.p.data(), n);
            cv::imshow("N-Body CPU Brute-force", frame);
            if (cv::waitKey(10) == 27)
                break;
        }
    }

    if (cfg.profile)
        std::printf("# avg step: %.3f ms over %d steps\n", total_ms / cfg.num_steps, cfg.num_steps);
}

} // namespace nbody_cpu
