#ifndef RENDER_H
#define RENDER_H

#include "nbody_common.h"
#include <cmath>
#include <opencv2/opencv.hpp>

// Renders one frame of the simulation into `frame`.
// - Orbiters (i > 0) are coloured by speed: blue (slow) -> yellow-white (fast)
// - Central mass (i = 0) is drawn larger in gold-white
// - A Gaussian glow pass is applied for a bloom effect
inline void render_frame(cv::Mat &frame, const Particle *p, int n) {
    frame = cv::Mat::zeros(HEIGHT, WIDTH, CV_8UC3);

    // find max orbiter speed for normalisation (skip i=0, the central mass)
    float max_speed = 1.0f;
    for (int i = 1; i < n; ++i) {
        float s = std::sqrt((float)(p[i].velocity[0]*p[i].velocity[0]
                                  + p[i].velocity[1]*p[i].velocity[1]));
        if (s > max_speed) max_speed = s;
    }

    // draw orbiters
    for (int i = 1; i < n; ++i) {
        int cx = static_cast<int>(p[i].pos[0]);
        int cy = static_cast<int>(p[i].pos[1]);
        if (cx < 0 || cx >= WIDTH || cy < 0 || cy >= HEIGHT) continue;

        float speed = std::sqrt((float)(p[i].velocity[0]*p[i].velocity[0]
                                       + p[i].velocity[1]*p[i].velocity[1]));
        float t = std::min(speed / max_speed, 1.0f);

        // blue (180,30,0) -> yellow-white (150,255,255) in BGR
        cv::Scalar color(
            (int)(180 - t * 30),
            (int)(30  + t * 225),
            (int)(t   * 255)
        );
        cv::circle(frame, cv::Point(cx, cy), 2, color, cv::FILLED);
    }

    // draw central mass larger, in bright gold-white
    int cx0 = static_cast<int>(p[0].pos[0]);
    int cy0 = static_cast<int>(p[0].pos[1]);
    if (cx0 >= 0 && cx0 < WIDTH && cy0 >= 0 && cy0 < HEIGHT)
        cv::circle(frame, cv::Point(cx0, cy0), 5, cv::Scalar(200, 230, 255), cv::FILLED);

    // bloom: blur a copy and blend it back in
    cv::Mat glow;
    cv::GaussianBlur(frame, glow, cv::Size(0, 0), 5.0);
    cv::addWeighted(frame, 1.0, glow, 0.8, 0, frame);
}

#endif
