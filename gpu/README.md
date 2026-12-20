# HD 4600 training feasibility

Box: i5-4590S (4C/4T, AVX2+FMA), 10GiB, Intel HD Graphics 4600 (Haswell GT2, Gen7.5), Debian 13.

## Routes
- **Intel NEO OpenCL: no.** NEO supports Gen8+ (Broadwell+); HD4600 is Gen7.5.
- **Beignet OpenCL 1.2: dead.** Unmaintained since ~2017, dropped by distros; do not build on Debian 13.
- **Mesa OpenCL (rusticl/clover): maybe.** `mesa-opencl-icd` ships pipe_crocus; whether a device
  enumerates on Haswell is a 2-minute check (`clinfo -l`), not a promise.
- **HASVK Vulkan compute: possible, incomplete.** Mesa legacy driver for Haswell, not Vulkan 1.0
  conformant; compute shaders exist but expect quirks.
- **OpenGL compute via Mesa crocus: best bet.** Crocus exposes OpenGL 4.6 on Haswell; compute
  shaders + SSBOs are core 4.3. `gl_matmul_bench.c` in this folder tests exactly that.

## Honest math
- HD4600 peak FP32 ~384 GFLOPS (20 EU, ~1.2GHz on the S SKU); i5-4590S peak ~384 GFLOPS
  (4 cores, AVX2 FMA). Same silicon budget, same shared DDR3 bandwidth (~25GB/s).
- tok-ai-mini medium step (batch 8 x seq 128, 1.024M params) is only ~6.3 GFLOP fwd+bwd,
  split into many small matmuls (1024x204x612 etc). At those sizes neither CPU nor iGPU
  saturates; dispatch/launch overhead and Python overhead dominate.
- Realistic iGPU gain: 0-2x on big matmuls, likely a wash or loss at model sizes unless the
  whole step is fused on-GPU (big rewrite). Bigger batch (32x256) helps GPU more than CPU.
- Cheaper CPU win first: make sure numpy uses OpenBLAS (`libopenblas0-pthread`), not reference
  BLAS — that alone can be 5-20x on matmul. Check with cpu_matmul_bench.py.

## Box check (one paste, terminal on Joel's box)
    sudo apt install -y mesa-utils libegl1 libgl1 clinfo mesa-opencl-icd libopenblas0-pthread
    glxinfo -B | grep -E "OpenGL renderer|OpenGL version"
    clinfo -l
    cd /media/infektedpc/1TB/Workspace/tok-ai-mini/gpu
    gcc -O2 -o gl_matmul_bench gl_matmul_bench.c -lEGL -lGL -lm && ./gl_matmul_bench
    python3 cpu_matmul_bench.py
Success: renderer says HD Graphics 4600 (not llvmpipe), rows say OK, verdict last line.
Then compare GFLOPS rows GPU vs CPU at 1024x204x612 (model size) and 4096x2048x2048 (ceiling).
