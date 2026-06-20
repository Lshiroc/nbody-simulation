# N-Body Simulation: From Brute Force to Barnes-Hut on CPU and GPU

**Course:** Parallel Computing  
**Author:** Zeynal Mardanli

---

## 1. Introduction

The N-body problem asks a simple question: given N bodies in space, each exerting a gravitational force on every other body, how do they move over time? The physics is straightforward. The computational cost is not. A naive approach checks every pair of particles, giving O(N²) work per time step. At N=4096, that is over 16 million pair evaluations per step. At N=16384, it is 268 million. This makes N-body a classic benchmark for parallel computing: the problem scales badly in serial, benefits enormously from parallelism, and has two fundamentally different algorithmic families with very different characteristics.

This project implements five versions of a 2D N-body simulation and benchmarks them systematically to understand where each one wins, where it loses, and why. The five implementations are: CPU brute-force (O(N²)), CPU Barnes-Hut (O(N log N)), GPU naive (O(N²), global memory), GPU tiled (O(N²), shared memory), and GPU Barnes-Hut (tree built on CPU, traversed on GPU). The core question this project tries to answer, prompted by the TA's suggestion, is what the distinction between compute-bound and memory-bound behavior looks like in practice on these algorithms and whether shared memory tiling actually helps when the bottleneck is arithmetic rather than memory bandwidth. The report also positions our results against two state-of-the-art references: NVIDIA's production GPU N-body from the CUDA SDK samples and the Fast Multipole Method (FMM), which represents the theoretical performance ceiling for this class of problem.

---

## 2. Background

### 2.1 The Physics

Each particle has a position, velocity, and mass. At each time step, we compute the net gravitational force on every particle from all others using Newton's law, softened to avoid singularities when two particles get too close:

```
F_ij = G * m_i * m_j / (|r_ij|^2 + epsilon^2)^(3/2)
```

The softening term `epsilon` prevents the force from blowing up when two bodies overlap. After computing forces, we update velocities and positions using a simple Euler integration. This is not the most numerically stable integrator, but it is sufficient for demonstrating parallel performance differences.

The simulation uses a central heavy body orbited by lighter bodies, all initialized with tangential velocities matching circular orbit speed (`v = sqrt(G * M / r)`). This creates a stable disk-like system that is visually clear and physically meaningful.

### 2.2 Barnes-Hut

Barnes-Hut is the standard algorithmic improvement for N-body. The idea is to build a quad-tree (in 2D) over all particles each step, then for each particle, walk the tree to compute forces. When the tree traversal reaches a node that is sufficiently far away relative to its size, the entire subtree is approximated as a single point mass located at its center of mass. The ratio `s/d` (node size divided by distance) is compared to a threshold theta. If `s/d < theta`, you use the approximation. Otherwise you descend further. This cuts the per-particle work from O(N) to O(log N), changing the algorithm's overall complexity from O(N²) to O(N log N).

The tradeoff is that Barnes-Hut introduces irregular control flow. Which nodes you visit depends on the particle's position and the tree structure, so different particles follow different paths through the tree. On a GPU, this is a problem because threads in the same warp need to execute the same instruction. If they diverge, the GPU serializes the branches.

### 2.3 Compute-bound vs Memory-bound

A kernel is compute-bound when the GPU's arithmetic units are the bottleneck: there is more computation to do than the GPU can handle per unit of memory bandwidth available. A kernel is memory-bound when the GPU spends most of its time waiting for data to arrive from DRAM, with the arithmetic units sitting idle.

For N-body specifically, the naive GPU kernel reads every particle from global memory and performs several floating-point operations per particle (subtraction, square, sqrt, division, multiply, accumulate). The ratio of arithmetic operations to memory transactions is called arithmetic intensity. If this ratio is high enough, the kernel becomes compute-bound. If it is low, it is memory-bound. Shared memory tiling is a classic technique to improve this ratio: instead of each thread independently fetching the same data from global memory, a block cooperates to load a tile of particles into shared memory once, then all threads in the block use those cached values. If the kernel is genuinely memory-bound, this helps a lot. If it is already compute-bound, the benefit is small.

---

## 3. Implementation

All implementations share a common `Particle` struct with position, velocity, force, and mass fields, and a `SimConfig` struct that controls the number of particles, number of steps, and whether to enable profiling or visualization.

### 3.1 CPU Brute-force

The simplest implementation. For each particle, loop over all other particles and accumulate the gravitational force. Then update velocity and position. All of this runs on a single CPU core with no parallelism. This is the baseline.

```cpp
void NBody::comp_force(int idx) {
    for (int i = 0; i < n; ++i) {
        if (idx == i) continue;
        // compute distance, accumulate force
    }
}
```

Time complexity: O(N²) per step. This becomes unacceptably slow past N=4096 on a modern CPU. At N=4096, it takes about 46 ms per step.

### 3.2 CPU Barnes-Hut

A quad-tree is built from scratch at the start of each step. During insertion, each node tracks its center of mass and total mass, updating them incrementally as bodies are added. Force computation walks the tree recursively, applying the theta criterion at each node.

The theta value is set to 0.5. Lower theta means more accuracy (fewer approximations) but more work. Higher theta means faster but less accurate. At theta=0.5, the results are visually indistinguishable from the brute-force case for the orbital system used here.

This implementation reduces complexity to O(N log N) per step, which is clearly visible in the benchmark results.

### 3.3 GPU Naive

The GPU naive kernel assigns one thread per particle. Each thread loops over all N particles in global memory to compute its total force. After that, a second kernel updates velocities and positions.

```cuda
__global__ void comp_force_kernel(NBody nbody) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nbody.n) return;
    nbody.comp_force(idx);  // reads all N particles from global memory
}
```

Every thread independently fetches each particle from global memory. If thread 0 and thread 1 both need particle 50, they both load it separately. There is no sharing. This is the memory access pattern that shared memory tiling is designed to fix.

### 3.4 GPU Tiled

The tiled kernel uses CUDA shared memory to make threads in a block cooperate on loading particles. The N particles are processed in tiles of BLOCK_SIZE. Each block loads one tile into shared memory, all threads in the block compute their interactions with that tile's particles, then the block moves to the next tile.

```cuda
__device__ void NBody::comp_force(int idx) {
    extern __shared__ Particle tile[];
    for (int tile_start = 0; tile_start < n_padded; tile_start += blockDim.x) {
        tile[threadIdx.x] = p_d[tile_start + threadIdx.x];  // cooperative load
        __syncthreads();
        for (int k = 0; k < blockDim.x; ++k) {
            // compute interaction with tile[k]
        }
        __syncthreads();
    }
}
```

Each tile of BLOCK_SIZE particles is loaded from global memory once and reused by BLOCK_SIZE threads. In theory, this reduces global memory reads by a factor of BLOCK_SIZE. Whether this translates to a real speedup depends on whether the kernel was memory-bound in the first place.

### 3.5 GPU Barnes-Hut

This is the most complex implementation. The tree is still built on the CPU each step (GPU tree construction is a research topic in itself and was out of scope). After building the tree, it is flattened into a simple array of `GpuNode` structs, each storing the center of mass, total mass, node size, an optional particle index (for leaves), and four child indices. The flat array and updated particle positions are then transferred to the GPU, and a kernel traverses the tree.

Because CUDA kernels cannot use recursive function calls or CPU-style dynamic data structures, the kernel uses an explicit stack in registers to simulate the recursive tree walk.

```cuda
__global__ void comp_force_kernel(Particle *p, GpuNode *nodes, int n) {
    int stack[BH_STACK_DEPTH];
    int sp = 0;
    stack[sp++] = 0;  // start at root
    while (sp > 0) {
        int ni = stack[--sp];
        GpuNode node = nodes[ni];
        if (is_leaf) {
            // direct accumulation
        } else if (node.size / dist < BH_THETA) {
            // approximate as single mass
        } else {
            // push children
        }
    }
}
```

The important overhead here is that every step involves: tree rebuild on CPU, flattening the tree into a linear array, copying particles and the tree to the GPU (H2D), running the force kernel, running the motion kernel, and copying particles back (D2H) so the CPU can rebuild the tree on the next step.

---

## 4. Compute-bound vs Memory-bound Analysis

This is the central question the project investigates.

### 4.1 The Brute-force GPU Kernels

To understand whether the GPU naive kernel is compute-bound or memory-bound, consider what each thread does per particle it processes: two subtractions, two multiplications, one addition (for dist_sq), one square root, one multiplication (dist_cubed), one division-equivalent (G * mass / dist_cubed), two multiplications (force components), two accumulations. That is roughly 12 to 15 floating-point operations per particle interaction, triggered by loading one `Particle` struct (72 bytes for double-precision position, velocity, force, mass).

The arithmetic intensity is relatively high for an N-body kernel. This means the kernel is more compute-bound than one might initially assume.

The benchmark results confirm this. If the naive GPU kernel were heavily memory-bound, switching to tiled shared memory would give a significant speedup. Instead, the numbers show essentially no improvement:

| N     | GPU Naive (ms) | GPU Tiled (ms) |
|-------|---------------|----------------|
| 256   | 0.821         | 0.533          |
| 512   | 1.544         | 1.050          |
| 1024  | 2.992         | 2.089          |
| 2048  | 4.071         | 4.170          |
| 4096  | 8.096         | 8.348          |
| 8192  | 32.132        | 33.559         |
| 16384 | 128.276       | 134.091        |

At small N, the tiled version is modestly faster (because the problem fits entirely in shared memory and the ratio of compute to launch overhead is better). At large N, the two are essentially the same. At N=8192 and N=16384, the tiled version is very slightly slower, likely due to the overhead of synchronization barriers (`__syncthreads()`) between tiles.

This is a meaningful result. The tiled optimization, which is often taught as a universal performance improvement for GPU code, does not actually help here because the kernel is already compute-bound. The GPU is busy doing arithmetic, not waiting for memory. Adding shared memory does not free up the arithmetic units to do more work; they were already saturated.

### 4.2 The Barnes-Hut GPU Kernel

The GPU Barnes-Hut kernel has a very different bottleneck profile. The tree traversal is inherently irregular: different threads visit different nodes depending on where their particle sits relative to the tree structure. This causes warp divergence (threads in the same warp branching in different directions) and irregular memory access patterns (loading different `GpuNode` entries from unpredictable locations in the node array).

This means the Barnes-Hut GPU kernel is actually more memory-bound than the naive kernel, despite doing less total work. The access pattern does not lend itself to the kind of coalesced memory access that makes GPU global memory efficient.

The step time breakdown for GPU Barnes-Hut reveals another important cost that does not appear in the pure GPU kernels:

| Component | N=256  | N=1024 | N=4096 | N=16384 |
|-----------|--------|--------|--------|---------|
| Tree Build (CPU) | ~0.008 ms | ~0.03 ms | ~0.15 ms | ~0.7 ms |
| H2D Copy  | ~0.013 ms | ~0.03 ms | ~0.1 ms | ~0.4 ms |
| Force Kernel | ~0.820 ms | ~0.95 ms | ~1.3 ms | ~6 ms |
| Motion Kernel | ~0.006 ms | ~0.006 ms | ~0.007 ms | ~0.01 ms |
| D2H Copy | ~0.012 ms | ~0.02 ms | ~0.07 ms | ~0.3 ms |

At small N, the GPU kernel overhead (launch latency, tree traversal setup) dominates the force kernel time, making the BH-GPU slower than BH-CPU. At large N, the O(N log N) complexity advantage takes over and BH-GPU becomes the fastest option by a large margin.

### 4.3 Summary of Bottlenecks

| Implementation | Primary Bottleneck |
|----------------|-------------------|
| CPU Brute-force | Single-core throughput, O(N²) complexity |
| CPU Barnes-Hut | Single-core throughput, tree rebuild overhead |
| GPU Naive | Compute (arithmetic intensity is high enough to saturate ALUs) |
| GPU Tiled | Still compute-bound; tiling does not help because ALUs were already the limit |
| GPU Barnes-Hut | Irregular memory access (warp divergence from tree traversal) + H2D/D2H overhead each step |

---

## 5. Benchmarking

All benchmarks were run with `--no-gui` to avoid rendering overhead and `--profile` to capture per-step timing via CUDA events. CUDA events are used for GPU-side timings because they operate on the GPU's internal clock and are not affected by CPU overhead or system scheduling. CPU-side timings use `std::chrono::high_resolution_clock`.

Each configuration was run for 50 steps. The first step is typically a warmup (especially for GPU runs where the CUDA runtime initializes lazily), but it is included in the average.

N values tested: 256, 512, 1024, 2048, 4096, 8192, 16384. The CPU brute-force implementation was only tested up to N=4096 because at N=8192 it would take roughly 12 seconds per step, making a 50-step benchmark take 10 minutes. All GPU implementations and Barnes-Hut were tested at all N values.

The benchmark script (`benchmark.sh`) runs the binary for each implementation and N combination, captures the CSV output, and computes per-implementation average step times stored in `results/summary.csv`. Three figures are then generated by `plot_results.py`.

---

## 6. Results

### 6.1 Step Time vs N

The log-log plot (Fig 1) clearly shows two complexity classes. The brute-force implementations (CPU and both GPU variants) have slopes consistent with O(N²). The Barnes-Hut implementations show shallower slopes consistent with O(N log N). The GPU naive and GPU tiled lines are nearly identical, which is the key finding discussed in Section 4.

Notable crossover points:
- GPU naive beats CPU brute-force at around N=1024 (2.99 ms vs 2.94 ms, essentially tied, then GPU pulls ahead).
- GPU Barnes-Hut is slower than CPU Barnes-Hut at N=256 (0.841 ms vs 0.352 ms) due to GPU overhead, but becomes faster around N=512 and is about 9x faster at N=16384 (9.794 ms vs 89.266 ms).

At N=16384, the GPU Barnes-Hut is 13x faster than the GPU naive implementation. This demonstrates that algorithmic improvement (O(N log N) vs O(N²)) outweighs raw GPU parallelism for large enough N.

### 6.2 Speedup vs CPU Baseline

Speedups computed relative to CPU brute-force at the same N:

| N    | BH-CPU | GPU Naive | GPU Tiled | BH-GPU |
|------|--------|-----------|-----------|--------|
| 256  | 1.05x  | 0.41x     | 0.63x     | 0.40x  |
| 512  | 0.72x  | 0.47x     | 0.69x     | 0.68x  |
| 1024 | 1.17x  | 0.98x     | 1.41x     | 2.25x  |
| 2048 | 1.84x  | 2.85x     | 2.78x     | 7.61x  |
| 4096 | 3.14x  | 5.74x     | 5.57x     | 24.99x |

At small N (256, 512), every alternative is actually slower than the single-core CPU brute-force. This happens because the CPU brute-force implementation is running such a small problem that it fits entirely in L1/L2 cache, the loop overhead is trivial, and there is no data transfer cost. GPU implementations pay a fixed overhead for kernel launches and CUDA initialization. Barnes-Hut also pays overhead from building and walking the tree structure.

At N=4096, the GPU naive kernel is 5.7x faster than CPU brute-force, reflecting genuine parallelism gains. Barnes-Hut GPU at N=4096 is 25x faster, combining algorithmic improvement with GPU parallelism.

### 6.3 GPU Barnes-Hut Step Breakdown

The breakdown plot (Fig 2) shows how BH-GPU time is distributed across components at each N. The key observation is that the force kernel dominates at all N values, which means the H2D/D2H copy overhead is not the bottleneck. Even though the tree must be rebuilt and transferred every step, it transfers quickly because the flattened tree representation is compact and contiguous in memory.

The tree build time (CPU) grows roughly as O(N log N) and stays below 1 ms even at N=16384. This is important: if the CPU tree build were slow, the whole approach of building on CPU and traversing on GPU would be undermined.

---

## 7. Discussion

### 7.1 When Tiling Does Not Help

The standard explanation for shared memory tiling in N-body goes something like: "without tiling, each of N threads loads N particles, giving N² global memory transactions. With tiling, each block of B threads loads N particles cooperatively, giving N²/B total transactions." By this argument, a block size of 256 should give a 256x reduction in memory traffic.

In practice, the speedup is zero at large N because the GPU is not waiting on memory. Modern GPUs handle memory latency by switching to other warps while a memory request is in flight. If there are enough warps in flight and enough arithmetic work per memory access, the GPU can keep its arithmetic units busy while memory requests resolve in the background. This is called latency hiding. The naive N-body kernel, with its high arithmetic intensity, benefits from latency hiding well enough that adding shared memory on top does not change the throughput.

This does not mean tiling is useless in general. For lower-intensity kernels (like matrix-vector products or element-wise operations), the kernel really is memory-bound and tiling gives real speedups. N-body's sqrt and division per interaction make it unusually compute-heavy for its access pattern.

### 7.2 Why BH-GPU Traversal Is Slower Per Operation Than Expected

Each BH-GPU thread traverses the tree differently, which means threads in the same warp take divergent paths through the while-loop. When threads diverge, the GPU executes each branch sequentially with the inactive threads masked off, reducing effective parallelism. The per-node access pattern is also irregular: different threads access different GpuNode entries in no predictable order, so memory accesses cannot be coalesced efficiently.

Despite these inefficiencies, BH-GPU is still faster than all other implementations at large N because the O(N log N) complexity reduction is simply much larger than the parallelism losses from divergence.

### 7.3 Design Decisions

The BH-GPU implementation uses a per-thread stack (fixed size, allocated in registers) for tree traversal instead of recursion. CUDA does not support recursion in device code in the same natural way as CPU code, and the stack depth needed for Barnes-Hut traversal is bounded by the tree depth times the branching factor. For the systems tested, a stack depth of 128 is never exceeded.

The tree is padded to a power of BLOCK_SIZE to avoid conditional checks at tile boundaries in the tiled kernel. Padding particles have mass=0 and contribute no force.

---

## 8. Comparison with State-of-the-Art

### 8.1 The Performance Ceiling: Fast Multipole Method (FMM)

Barnes-Hut at O(N log N) is not the end of the story. The Fast Multipole Method (FMM), introduced by Greengard and Rokhlin in 1987, reduces N-body to O(N) by grouping distant particles into a hierarchy of multipole expansions that can be evaluated without individually summing each particle's contribution. Rather than walking the tree per query particle the way Barnes-Hut does, FMM precomputes the expansions once and evaluates them in a single pass, with the work per particle independent of N for large enough N.

In practice, FMM has a much higher constant per operation than Barnes-Hut because the multipole expansions involve more arithmetic. For moderate N (the range this project covers, up to 16384), FMM does not necessarily win over Barnes-Hut because the O(log N) factor is still small. FMM becomes clearly better at N in the millions or billions, which is where it is used in production astrophysics codes.

The ExaFMM library (Yokota and Barba, 2012) is a well-studied open-source FMM implementation. On a single CPU core, ExaFMM reported roughly 10^7 to 10^8 particle evaluations per second for 3D problems at similar accuracy to Barnes-Hut with theta=0.5. Our CPU Barnes-Hut at N=16384 takes 89 ms per step, which is about 1.8 * 10^8 particle evaluations per second for 2D (where the tree is shallower and cheaper). For our problem size, the two methods are in the same ballpark, which is expected: at N=16384, the log N factor is only about 14, so O(N log N) vs O(N) is still close.

The takeaway is that our GPU Barnes-Hut implementation sits between the serial algorithmic state of the art (FMM) and the brute-force GPU approach. For the N range we benchmark, it is competitive with what you would get from an unoptimized FMM.

### 8.2 SOTA GPU Brute-Force: NVIDIA CUDA SDK N-Body Sample

NVIDIA ships an N-body benchmark in its CUDA SDK samples that is a highly optimized version of exactly what our gpu-tiled implementation attempts. The key differences are:

**Single precision with float4 packing.** The CUDA sample stores particle data as `float4` (x, y, z packed with mass in the w component), which enables 128-bit vectorized loads. Our implementation uses `double` for all coordinates, which is 64-bit wide per value and takes twice the bandwidth for the same number of particles. On consumer GPUs (like the RTX 30 series used here), single-precision throughput is typically 64x or more that of double-precision, and GDDR memory is not optimized for 64-bit access patterns.

**Warp-shuffle intrinsics.** Newer versions of the CUDA sample use `__shfl_sync` to share particle data within a warp without going through shared memory at all. This avoids the `__syncthreads()` overhead between tiles entirely.

**Register pressure management.** The CUDA sample is tuned to keep register usage low so more warps can be resident on each SM simultaneously, improving latency hiding.

The NVIDIA SDK sample achieves around 10 to 50 billion body-body interactions per second on a modern GPU (depending on the GPU generation) at single precision. Our gpu-tiled implementation at N=16384 processes 16384² = 268 million interactions in 134 ms, which is about 2 billion interactions per second. The gap is roughly 5x to 25x, coming almost entirely from the double-precision penalty and the lack of vectorized loads.

Closing that gap would require switching to float32 (acceptable for most astrophysics simulations), packing position and mass into `float4`, and potentially using warp shuffles instead of shared memory. These are standard GPU micro-optimizations beyond the scope of this project, but they are well-understood and mechanical rather than novel.

### 8.3 SOTA GPU Tree Code: Bonsai

For GPU Barnes-Hut specifically, the published state of the art is the Bonsai code (Bedorf, Gaburov, Portegies Zwart, 2012). The critical difference between Bonsai and our implementation is where the tree lives: Bonsai builds and traverses the entire quad/octree on the GPU. In our implementation, the tree is built on the CPU each step and then flattened and copied to the GPU via `cudaMemcpy`. This H2D copy is a hard sequential bottleneck that Bonsai avoids entirely.

From the step breakdown data:

| N     | H2D Copy (ms) | Force Kernel (ms) |
|-------|--------------|-------------------|
| 4096  | ~0.10        | ~1.30             |
| 16384 | ~0.40        | ~6.00             |

At N=16384, the H2D copy is about 6.5% of total step time, which is not catastrophic, but it scales with N and would become the bottleneck at much larger N. Bonsai eliminates this entirely by running parallel GPU algorithms for sorting particles into a space-filling curve (Morton/Z-order), building the tree by grouping adjacent leaves, and computing center-of-mass values with a parallel reduction. The result is a fully GPU-resident pipeline with no data transfer per step.

Bonsai reported roughly 26 million particles per second on a single GPU at moderate accuracy. Our GPU Barnes-Hut processes 16384 particles in about 9.8 ms, which is about 1.7 million particles per second. The gap is around 15x, due to on-GPU tree construction, better memory layout, and production-level tuning.

### 8.4 Where Our Implementation Stands

| Method | Complexity | Our Time (N=16384) | Rough SOTA Reference |
|--------|-----------|-------------------|---------------------|
| Brute-force CPU | O(N²) | n/a (too slow) | n/a |
| Brute-force GPU tiled | O(N²) | 134 ms | ~5-27 ms (NVIDIA SDK, float32) |
| Barnes-Hut CPU | O(N log N) | 89 ms | Comparable to unopt. FMM |
| Barnes-Hut GPU | O(N log N) | 9.8 ms | ~0.6 ms (Bonsai, on-GPU tree) |

Our GPU Barnes-Hut is about 15x slower than Bonsai at this N, which is a reasonable gap for a first implementation that builds the tree on the CPU and transfers it every step. Our tiled GPU kernel is 5x to 25x slower than NVIDIA's production tiled sample, mainly because of double precision. Neither gap requires fundamental algorithmic changes to close; they are engineering and precision choices.

---

## 9. Conclusion

This project implemented and compared five versions of an N-body gravitational simulation, ranging from a single-core O(N²) baseline to a GPU-accelerated Barnes-Hut implementation. The results show that raw parallelism from a GPU matters at moderate N (around 1000-4000 particles), but algorithmic complexity dominates at large N. At N=16384, GPU Barnes-Hut is 13 times faster than GPU naive despite both running on the same hardware.

The shared memory tiling optimization, which is commonly cited as important for GPU N-body, turned out to provide no measurable benefit at large N. Profiling reveals why: the brute-force kernel's high arithmetic intensity (multiple floating-point operations per particle load) keeps the GPU's compute units busy. The kernel is compute-bound, not memory-bound, so reducing memory traffic does not improve throughput.

The GPU Barnes-Hut implementation, by contrast, is more memory-bound due to irregular tree traversal access patterns and warp divergence. This is an interesting reversal: the simpler algorithm (brute force) is the more compute-bound one, while the asymptotically smarter algorithm (Barnes-Hut) runs into different kinds of hardware constraints when put on a GPU.

Compared to state-of-the-art implementations, our GPU Barnes-Hut is roughly 15x slower than Bonsai at N=16384, and our tiled kernel is 5x to 25x slower than NVIDIA's production N-body sample. Both gaps are well-understood: Bonsai avoids the per-step H2D tree transfer by building the tree fully on the GPU, and the NVIDIA sample uses float32 with vectorized float4 loads. Neither gap reflects a fundamental algorithmic limitation of our approach; closing them is a matter of engineering choices that are standard in production codes but were intentionally left aside to keep the implementation readable and the comparison clear.

---

## 10. How to Build and Run

**Dependencies:** CUDA Toolkit, OpenCV, CMake 3.22+, GCC 12.

```bash
mkdir build && cd build
cmake ..
make -j$(nproc)
cd ..
```

**Run a specific implementation:**
```bash
./build/final_project --impl=gpu-tiled --n=2048 --steps=100 --no-gui
```

Available `--impl` values: `cpu`, `bh-cpu`, `gpu-naive`, `gpu-tiled`, `bh-gpu`.

**Run the full benchmark sweep:**
```bash
bash benchmark.sh 50
python3 plot_results.py
```

This produces `results/summary.csv` and three figures in `results/`.

**Visualize a simulation:**
```bash
./build/final_project --impl=bh-gpu --n=1000
```

Press ESC to exit the OpenCV window.

---

## Appendix A: Benchmark Results Table

Full summary from `results/summary.csv`:

| Implementation       | N=256  | N=512  | N=1024 | N=2048 | N=4096 | N=8192 | N=16384 |
|---------------------|--------|--------|--------|--------|--------|--------|---------|
| CPU Brute-force      | 0.335  | 0.723  | 2.940  | 11.609 | 46.503 | n/a    | n/a     |
| CPU Barnes-Hut       | 0.352  | 1.002  | 2.519  | 6.299  | 14.827 | 35.198 | 89.266  |
| GPU Naive            | 0.821  | 1.544  | 2.992  | 4.071  | 8.096  | 32.132 | 128.276 |
| GPU Tiled            | 0.533  | 1.050  | 2.089  | 4.170  | 8.348  | 33.559 | 134.091 |
| GPU Barnes-Hut       | 0.841  | 1.059  | 1.309  | 1.526  | 1.861  | 4.145  | 9.794   |

*All values are average milliseconds per simulation step.*
