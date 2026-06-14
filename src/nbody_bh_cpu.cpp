#include "quad.h"
#include "nbody_bh_cpu.h"
#include "nbody_common.h"
#include <cmath>
#include <cstdlib>
#include <opencv2/opencv.hpp>

namespace nbody_bh_cpu {

void NBody::assign_pos() {
    const double cx = WIDTH / 2.0;
    const double cy = HEIGHT / 2.0;
    const double radius_min = 40.0;
    const double radius_max = 120.0;
    const double two_pi = 2.0 * std::acos(-1.0);

    p[0].mass = CENTRAL_MASS;
    p[0].pos[0] = cx;
    p[0].pos[1] = cy;
    q.add_child(&p[0]);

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
        q.add_child(&p[i]);
    }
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
    q.clear();
    for (int i = 0; i < n; ++i)
        q.add_child(&p[i]);

    for (int i = 0; i < n; ++i) {
        p[i].force[0] = 0;
        p[i].force[1] = 0;
        q.apply_force(&p[i]);
    }

    for (int i = 0; i < n; ++i) {
        comp_velocity(i);
        comp_pos(i);
    }
}

void run(const SimConfig &cfg) {
    int n = cfg.n > 0 ? cfg.n : DEFAULT_N;

    NBody nbody(n);
    nbody.q.set_boundaries(0, 0, WIDTH, HEIGHT);
    nbody.assign_pos();

    cv::Mat frame;
    if (cfg.gui)
        cv::namedWindow("N-Body Simulation (CPU)", cv::WINDOW_AUTOSIZE);

    for (int step = 0; step < cfg.num_steps; ++step) {
        nbody.comp_all();

        if (cfg.gui) {
            frame = cv::Mat::zeros(HEIGHT, WIDTH, CV_8UC3);
            for (int i = 0; i < n; ++i) {
                const Particle &part = nbody.p[i];
                cv::Point center(static_cast<int>(part.pos[0]), static_cast<int>(part.pos[1]));
                cv::circle(frame, center, 2, cv::Scalar(255, 255, 255), cv::FILLED);
            }

            cv::imshow("N-Body Simulation (CPU)", frame);
            if (cv::waitKey(10) == 27) // ESC to quit
                break;
        }
    }
}
} // namespace nbody_quad_cpu