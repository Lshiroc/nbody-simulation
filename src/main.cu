#include "nbody_common.h"
#include "nbody_cpu.h"
#include "nbody_gpu_naive.h"
#include "nbody_gpu_tiled.h"
#include "nbody_bh_cpu.h"
#include "nbody_bh_gpu.h"

#include <iostream>
#include <string>

namespace {

void print_usage(const char *prog) {
    std::cerr << "Usage: " << prog << " --impl=<cpu|gpu-naive|gpu-tiled|bh-cpu|bh-gpu> [options]\n"
              << "Options:\n"
              << "  --impl=<name>    Implementation to run (default: cpu)\n"
              << "  -n, --n=<N>      Number of particles (default: implementation-specific)\n"
              << "  --steps=<N>      Number of simulation steps (default: 2000)\n"
              << "  --no-gui         Run without visualization\n"
              << "  --profile        Print per-step CSV timing to stdout\n"
              << "  -h, --help       Show this help message\n";
}

// Returns the value after '=' in "--flag=value", or the next argv entry for "--flag value".
std::string take_value(int argc, char const *argv[], int &i, const std::string &arg) {
    auto eq = arg.find('=');
    if (eq != std::string::npos)
        return arg.substr(eq + 1);

    if (i + 1 < argc)
        return argv[++i];

    throw std::runtime_error("Missing value for " + arg);
}

} // namespace

int main(int argc, char const *argv[]) {
    std::string impl = "cpu";
    SimConfig cfg;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];

        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--impl" || arg.rfind("--impl=", 0) == 0) {
            impl = take_value(argc, argv, i, arg);
        } else if (arg == "-n" || arg == "--n" || arg.rfind("--n=", 0) == 0) {
            cfg.n = std::stoi(take_value(argc, argv, i, arg));
        } else if (arg == "--steps" || arg.rfind("--steps=", 0) == 0) {
            cfg.num_steps = std::stoi(take_value(argc, argv, i, arg));
        } else if (arg == "--no-gui") {
            cfg.gui = false;
        } else if (arg == "--profile") {
            cfg.profile = true;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (impl == "cpu") {
        nbody_cpu::run(cfg);
    } else if (impl == "gpu-naive") {
        nbody_gpu_naive::run(cfg);
    } else if (impl == "gpu-tiled") {
        nbody_gpu_tiled::run(cfg);
    } else if (impl == "bh-cpu") {
        nbody_bh_cpu::run(cfg);
    } else if (impl == "bh-gpu") {
        nbody_bh_gpu::run(cfg);
    } else {
        std::cerr << "Unknown implementation: " << impl << "\n";
        print_usage(argv[0]);
        return 1;
    }

    return 0;
}
