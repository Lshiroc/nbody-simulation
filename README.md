# N-Body Simulation

Parallel N-body gravitational simulation with five implementations compared across performance.

## Implementations

| Flag | Description |
|------|-------------|
| `cpu` | Naive O(N²) CPU |
| `gpu-naive` | O(N²) CUDA, one thread per particle |
| `gpu-tiled` | O(N²) CUDA with shared-memory tiling |
| `bh-cpu` | Barnes-Hut O(N log N) CPU |
| `bh-gpu` | Barnes-Hut O(N log N) CUDA |

## Requirements

- CUDA Toolkit (sm_86)
- OpenCV
- g++-12 / gcc-12
- CMake ≥ 3.22

## Build

```bash
mkdir build && cd build
cmake ..
make -j$(nproc)
```

## Run

```bash
./build/final_project --impl=<name> [options]

Options:
  --impl=<name>    Implementation (default: cpu)
  -n, --n=<N>      Number of particles
  --steps=<N>      Simulation steps (default: 2000)
  --no-gui         Disable visualization
  --profile        Print per-step CSV timing to stdout
```

## Benchmark

```bash
bash benchmark.sh
```

Results are saved to `results/` as CSV files. Use `plot_results.py` to regenerate the figures.
