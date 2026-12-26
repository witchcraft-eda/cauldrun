# AMD HIP Dynamic FFI Soundness, `ds_float2` Error Bounds, and Live `gfx1201` Certification

**Test Workstation:**
- **CPU:** AMD Ryzen 7 9800X3D (Zen 5, 8C/16T, `AVX-512F` + `AVX2+FMA`)
- **GPU:** AMD Radeon RX 9070 XT (RDNA 4, `gfx1201`, wave32, 32 multiprocessors, 64 KiB LDS, 15.92 GiB VRAM)
- **Runtime:** AMD ROCm / HIP SDK `7.2.60201` (loaded dynamically at runtime; zero build-time SDK dependency)
- **Toolchain:** Rust `1.101.0` (`edition = "2024"`, MSRV `1.100.1`)

---

## 1. Dynamic C ABI FFI Soundness & Zero-SDK Stub Parity

All `unsafe` dynamic library loading, raw HIP/HIPRTC calls, and handle lifecycles are quarantined inside `crates/cauldrun-hip/src/ffi.rs` under `#![deny(unsafe_op_in_unsafe_fn)]`, while `cauldrun-core` and `cauldrun-hip/src/ds.rs` retain `#![forbid(unsafe_code)]`.

### 1.1 Zero Build-Time Dependency & Identical Cross-Platform API
- **Runtime discovery:** On Windows, `ffi.rs` probes `amdhip64_7.dll`, `amdhip64_6.dll`, `amdhip64.dll` (plus `%HIP_PATH%\bin` and `C:\Program Files\AMD\ROCm\*\bin`) and `hiprtc0702.dll` / `hiprtc*.dll` via `LoadLibraryExW` and `GetProcAddress`. On Linux, it probes `libamdhip64.so.7` / `libamdhip64.so.6` / `libamdhip64.so` and `libhiprtc.so.7` / `libhiprtc.so.6` / `libhiprtc.so` via `dlopen(RTLD_LAZY | RTLD_LOCAL)` and `dlsym`.
- **Stub parity:** On macOS, Miri, non-GPU Linux, `docs.rs`, and whenever `CAULDRUN_DISABLE_HIP=1` is set in the environment, `cauldrun-hip` exposes the exact same public types (`HipContext`, `HipDeviceInfo`, `HipPipeline`, `HipBuffer`, `PinnedHostBuffer`, `HipArena`, `HipFlight`, `HipEvent`, `HipKernelArgs`, `HipError`, `DS_FLOAT2_HIP_HEADER`). `HipContext::global()` returns `None`, `HipContext::devices()` returns `Vec::new()`, and fallible entry points deterministically return `Err(HipError::Unavailable)`.
- **ABI safety:**
  - `RawHipDevicePropR0600` matches ROCm 6.0+/7.x `hipDeviceProp_tR0600` (`hipGetDevicePropertiesR0600`) with conservative trailing slack bytes to guard against minor-version struct growth.
  - `HipPod` is an `unsafe trait` requiring initialized, padding-free plain data where all bit patterns are valid; compile-fail doctests in `buffer.rs` verify that padded structs, `NonZeroU32`, and `bool` are rejected at compile time.
  - `HipKernelArgs` stores packed 8-byte-aligned device addresses and POD scalars inside a heap-backed `Vec<u64>` and constructs the `void*[]` `kernelParams` pointer table immediately before `hipModuleLaunchKernel`, eliminating dangling stack pointers.
  - Every `RawDeviceBuffer`, `RawPinnedBuffer`, `RawStream`, `RawEvent`, and `RawModule` implements `Drop` holding an `Arc<HipSymbols>`, guaranteeing the shared library remains mapped until all GPU resources are freed via `hipFree`, `hipHostFree`, `hipStreamDestroy`, `hipEventDestroy`, and `hipModuleUnload`.

### 1.2 Multi-Stream Visibility & Multi-Thread Enqueue Proof
During parallel GPU verification (`furrier-hip`, 6 concurrent test threads), two ROCm/HIP driver hazards were isolated and structurally closed inside `cauldrun-hip/src/ffi.rs`:

1. **Stream-0 Visibility Hazard (`hipMemset` / small `hipMemcpy` H2D vs `hipStreamNonBlocking`):**
   In AMD HIP/ROCm, `hipMemset` and small host-to-device `hipMemcpy` calls execute asynchronously on the null stream (stream 0) and return to the host before completion. Non-blocking streams created with `hipStreamCreateWithFlags(..., hipStreamNonBlocking)` — used by every `HipFlight` — do **not** implicitly synchronize with stream 0. Consequently, a `HipFlight` launching on a freshly allocated or host-copied `HipBuffer` could read stale or zero-racing VRAM contents.
   - **Invariant enforced:** `RawDeviceBuffer::alloc`, `RawDeviceBuffer::zero_fill`, and `RawDeviceBuffer::copy_from_host` unconditionally execute `hipStreamSynchronize(NULL)` before returning, establishing a happens-before memory barrier visible to every subsequent non-blocking `HipFlight`.
2. **Concurrent `hipModuleLaunchKernel` on Shared `hipFunction_t`:**
   Multiple worker threads sharing a cached `Arc<HipPipeline>` concurrently enqueueing kernels onto distinct streams can contend on internal per-function host launch state inside the HIP runtime.
   - **Invariant enforced:** `RawFunction` guards host-side `hipModuleLaunchKernel` enqueue with `launch_lock: Mutex<()>` (released immediately after asynchronous enqueue returns; GPU kernels still execute concurrently across streams).
   - **Empirical verification:** 20 consecutive 6-thread parallel runs of the full `furrier-hip` GPU test suite (`120/120` concurrent GPU test executions on `gfx1201`) passed with zero data corruption or driver errors.

---

## 2. Double-Single (`DS_FLOAT2_HIP_HEADER`) Error Analysis & Live `gfx1201` Accuracy

### 2.1 Architecture-Aware Precision Policy
Consumer/workstation RDNA GPUs (`gfx10xx`, `gfx11xx`, `gfx12xx` including RX 9070 XT `gfx1201`) throttle native IEEE-754 `FP64` throughput to `1/16`–`1/64` of `FP32`, whereas datacenter CDNA GPUs (`gfx906`, `gfx908`, `gfx90a`, `gfx94x`, `gfx95x`) provide full- or half-rate native `FP64`. `HipDeviceInfo::fp64_preference()` inspects `gcnArchName` and returns:
- `HipFp64Preference::NativeFp64` on CDNA (`gfx9`),
- `HipFp64Preference::DoubleSingle` on RDNA (`gfx10`/`gfx11`/`gfx12`).

### 2.2 Error-Free Transformations & Strict IEEE Compilation
A double-single value $x = x_{\text{hi}} + x_{\text{lo}}$ is stored as `float2(hi, lo)` with $|x_{\text{lo}}| \le \frac{1}{2}\operatorname{ulp}(x_{\text{hi}})$, giving an effective significand of `48` bits (unit roundoff $u_{\text{ds}} = 2^{-48} \approx 3.55 \times 10^{-15}$).

Correctness of Knuth's `TwoSum` and Dekker's `TwoProd` requires that the compiler **never** contract separate floating-point operations into a single FMA or reassociate sums:
- `DS_FLOAT2_HIP_HEADER` emits `#pragma clang fp contract(off)` and implements every error-free transformation using explicit round-to-nearest-even intrinsics (`__fadd_rn`, `__fmul_rn`, `__fmaf_rn`).
- `HipCompileOptions::strict_ieee()` passes `-O3 -ffp-contract=off` to `hiprtcCompileProgram` and hashes the flags into the SHA-256 HSACO cache key so strict and fast-math binaries never collide.

Under strict IEEE-754 rounding (no overflow/underflow):
- `ds_two_sum(a, b)` satisfies $s + e = a + b$ **exactly**.
- `ds_two_prod(a, b)` uses $p = \operatorname{fl}(a \cdot b)$ and $e = \operatorname{fma}(a, b, -p)$, satisfying $p + e = a \cdot b$ **exactly**.
- `ds_add` / `ds_sub` achieve relative error $\le 3 u_{32}^2 \approx 1.07 \times 10^{-14}$; `ds_mul` achieves $\le 4 u_{32}^2$; `ds_div` uses 3-term compensated long division ($\le 1.5 \times 10^{-14}$); `ds_sqrt` applies one Heron step to `sqrtf` ($\le 10^{-14}$).
- `ds_exp` reduces $x = k \ln 2 + r$ ($|r| \le \frac{1}{2}\ln 2$) with a 48-bit split of $\ln 2$ and evaluates a degree-11 Horner polynomial; `ds_log` uses exponent extraction + Halley/Newton refinement against `ds_exp`; `ds_sin`/`ds_cos`/`ds_sincos` use Payne-Hanek / Cody-Waite 3-limb $\frac{\pi}{2}$ reduction + degree-13/14 minimax polynomials; `dsc_div` uses overflow-safe Smith's formula (tested up to $|b| = 2 \times 10^{20}$).

### 2.3 Measured Accuracy on Live AMD Radeon RX 9070 XT (`gfx1201`)
Command: `cargo test --release -p cauldrun-hip --offline --test ds_gpu -- --nocapture --test-threads=1`

| Category | Operation | Test Domain / Edge Cases | Max Measured Error vs `f64` | Certified Bound |
| :--- | :--- | :--- | ---: | ---: |
| Real | `ds_add` | 256 pairs across `[0.05, 40.05]` | `3.712e-15` | `< 1e-13` |
| Real | `ds_sub` | 256 pairs across `[0.05, 40.05]` | `4.064e-15` | `< 1e-13` |
| Real | `ds_mul` | 256 pairs + overflow/Inf guard | `8.764e-15` | `< 1e-13` |
| Real | `ds_div` | 256 pairs across `[0.012, 7.51]` | `3.194e-15` | `< 1e-13` |
| Real | `ds_sqrt` | 256 positive inputs | `4.076e-15` | `< 1e-13` |
| Real | `ds_fma` | 256 triples (`a*b + c`) | `1.824e-14` | `< 1e-13` |
| Real | `ds_ldexp` | exponents `[-8, +8]` | `0.000e0` | `< 1e-13` |
| Real | `ds_exp` | `[-40.0, +88.5]` | `9.807e-14` | `< 1e-13` |
| Real | `ds_log` | `[f32::MIN_POSITIVE, f32::MAX]`, `1 ± 2^-30` | `6.359e-15` | `< 1e-13` |
| Real | `ds_sin` | `0`, `pi/2`, `pi`, `1e-7`, `100*pi + 0.123`, `[-50, 50]` | `2.331e-15` | `< 1e-13` |
| Real | `ds_cos` | `0`, `pi/2`, `pi`, `1e-7`, `100*pi + 0.123`, `[-50, 50]` | `2.554e-15` | `< 1e-13` |
| Real | `ds_sincos` | fused sin & cos over full trig set | `2.331e-15` / `2.554e-15` | `< 1e-13` |
| Complex | `dsc_add` | 128 complex pairs | `3.864e-15` | `< 1e-13` |
| Complex | `dsc_sub` | 128 complex pairs | `3.159e-15` | `< 1e-13` |
| Complex | `dsc_mul` | 128 complex pairs | `6.848e-15` | `< 1e-13` |
| Complex | `dsc_div` | 128 pairs incl. `|b| ~ 2e20` (Smith's) | `5.871e-15` | `< 1e-13` |
| Complex | `dsc_conj` | 128 complex inputs | `0.000e0` | `< 1e-13` |
| Complex | `dsc_abs` | 128 complex inputs | `4.511e-15` | `< 1e-13` |
| Complex | `dsc_fma` | 128 complex triples | `7.745e-15` | `< 1e-13` |
| Complex | `dsc_exp_i` | 128 real phases `[-12, +13]` | `2.939e-15` | `< 1e-13` |

---

## 3. 100,000-Dispatch HIP Soak Test Certification (`gfx1201`)

Command: `cargo test --release -p cauldrun-hip --offline --test soak_100k -- --ignored --nocapture`

The soak test executes `100,000` short `ds_add` kernel dispatches (`n = 4,096` `float2` lanes per dispatch, `100` dispatches per `HipFlight`, `1,000` flights total) while periodically churning `HipArena` device and page-locked pinned leases and destroying/recreating `50` `HipFlight` instances (`50` streams + `100` timing events).

| Checkpoint | Host RSS (Working Set) | VRAM Used (`hipMemGetInfo`) | Open OS Handles | Max Single-Flight GPU Time |
| ---: | ---: | ---: | ---: | ---: |
| `10,000` (warm-up) | `137.26 MiB` | `176.56 MiB` | `295` | `0.446 ms` |
| `25,000` | `137.34 MiB` | `176.56 MiB` | `295` | `0.446 ms` |
| `50,000` | `137.29 MiB` | `176.56 MiB` | `295` | `0.446 ms` |
| `75,000` | `137.36 MiB` | `176.56 MiB` | `295` | `0.539 ms` |
| `100,000` | `137.29 MiB` | `176.56 MiB` | `295` | `0.539 ms` |

**Soak Summary:**
- **Throughput:** `100,000` dispatches in `1.31 s` (`76,091` dispatches/s); max single flight `0.539 ms` (`< 1.1%` of the `50 ms` Windows TDR safety budget).
- **Resource Stability:** Steady-state `ΔVRAM = 0.00 MiB`, `ΔHandles = 0`, steady-state checkpoint `ΔRSS = +0.03 MiB`, and `HipArena` allocations remained strictly constant (`dev: 3 -> 3`, `pin: 1 -> 1`, `49/49` pool reuses).
- **Cumulative Numerical Drift:** After `100,000` sequential `ds_add` accumulations across `4,096` lanes, maximum relative error against `f64` was `7.630e-11`, well within the deterministic Higham forward-error bound $K \cdot 4 \times 10^{-15} = 4.000 \times 10^{-10}$ (and ~`8` orders of magnitude tighter than `FP32`).

---

## 4. End-to-End Live Workstation Performance & Accuracy Tables

All measurements recorded on AMD Ryzen 7 9800X3D (Zen 5 `AVX-512F`) + AMD Radeon RX 9070 XT (`gfx1201`).

### 4.1 `furrier-hip` (Wave32 / 64 KiB-LDS Radix-4/8 FFT, RFFT, Torus, NUFFT)

| Workload | Zen 5 `f64` (µs) | `gfx1201` `FP32` dev (µs) | Speedup (`FP32` dev) | `gfx1201` `ds_float2` dev (µs) | Speedup (`ds_float2` dev) | Verified Rel L2 (`ds_float2`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1024 × 1024` (LDS radix-8/4) | `2186.9` | `109.8` | `19.9×` | `248.8` | `8.8×` | `< 1e-11` |
| `256 × 4096` (Stockham radix-8/4) | `1690.3` | `122.7` | `13.8×` | `232.7` | `7.3×` | `< 1e-11` |
| `64 × 16384` (Stockham radix-8/4) | `3804.2` | `152.4` | `25.0×` | `283.9` | `13.4×` | `< 1e-11` |

### 4.2 `gemmstone-hip` (Batched LU, GPU AMG SPD, RDNA 4 Hardware WMMA GMRES-IR)

| Solver / Kernel | Precision / Mode | GPU Kernel | Wall Time | Certified Accuracy |
| :--- | :--- | ---: | ---: | ---: |
| `HipBatchedDenseLu` (`B=1024, N=16` real) | `ds_float2` + Zen 5 `FP64` polish | `0.264 ms` | `34.75 ms` | `berr = 1.21e-14` (`1024/1024`) |
| `HipBatchedTapedLu` (`B=2048, N=36, 298 slots`) | `ds_float2` + Zen 5 `FP64` polish | `0.567 ms` | `36.94 ms` | `berr = 8.19e-15` (`2048/2048`) |
| `HipSpdSolver` `128×128` 2D Poisson (`N=16,384`) | GPU `FP32` AMG + CPU `FP64` `MixedPcg` | `144` V-cycles | `20.31 ms` prep / `343.65 ms` solve | `rel res = 8.68e-9` |
| `HipWmmaGemm` `1024×1024×1024` | `v_wmma_f32_16x16x16_f16_w32_gfx12` | `0.091 ms` (`23.55 TFLOP/s`) | `12.32 ms` | `< 1e-4` vs FP32 ref |
| `HipWmmaGemm` `1024×1024×1024` | `v_wmma_f32_16x16x16_bf16_w32_gfx12` | `0.052 ms` (`41.30 TFLOP/s`) | `12.96 ms` | `< 1e-4` vs FP32 ref |
| `HipWmmaGmresIr` `N=512` (row-scaled `1e4`) | `FP16` WMMA + `FP32` panel + `FP64` IR | `1` IR iter | `151.86 ms` | `berr = 1.14e-12` (`O(n ε_64)`) |
| `HipWmmaGmresIr` `N=512` (row-scaled `1e4`) | `BF16` WMMA + `FP32` panel + `FP64` IR | `2` IR iters | `187.60 ms` | `berr = 1.33e-15` (`O(n ε_64)`) |

### 4.3 `ginger-spice` (Monte Carlo `ds_float2` + `FP64` Polish, GPU Harmonic Balance, `benches_public`)

| Circuit / Analysis | HIP Path | GPU / Polish Time | Max Error vs CPU `FP64` | Verification |
| :--- | :--- | ---: | ---: | :--- |
| 1,024-trial 2-stage OTA Monte Carlo | `HipGpuWithFp64Polish` (`HipArena` + 2× `HipFlight`) | `1.32 ms` GPU / `0.20 ms` `FP64` polish | `5.434e-16` (`KCL = 5.42e-19`) | `1023` GPU + `1` `SER-PTA` |
| 2,048-trial 2-stage OTA Monte Carlo | `HipGpuWithFp64Polish` (`HipArena` + 2× `HipFlight`) | `4.31 ms` GPU / `0.37 ms` `FP64` polish | `5.419e-16` (`KCL = 5.15e-19`) | `2047` GPU + `1` `SER-PTA` |
| 1-Tone BJT RF Amp HB (`H1=9`) | `furrier-hip` `HipTorusPlan<f64>` (`146` batches) | `4` Newton / `33` GMRES | `3.277e-15` | Identical iters vs CPU |
| 2-Tone BJT RF Amp HB (`H1=12, H2=8, OS=4`) | `furrier-hip` `HipTorusPlan<f64>` (auto, `5` batches) | `2` Newton / `6` GMRES | `7.583e-16` | Auto `>= 65,536` cutoff |
| 3-Tone Diode Mixer HB (`H=3,2,2`) | `furrier-hip` `HipTorusPlanNd<f64>` (`187` batches) | `5` Newton / `43` GMRES | `1.481e-16` | Identical iters vs CPU |
| `benches_public` (16 open-PDK circuits) | Release (`hip,compact-models,osdi-static`) | `2,496.35 ms` sum (`rf_lna_2tone_hb_iip3 = 9.63 ms`) | All physics tolerances | `16/16 PASS` |

---

## 5. Linux / WSL2 Cross-OS Verification (`Ubuntu 24.04` + ROCm `7.2.0` `--no-dkms`)

Verified on the same Zen 5 + RX 9070 XT workstation inside WSL2 (`Ubuntu 24.04`, kernel `6.6.87.2-microsoft-standard-WSL2`, ROCm `7.2.0` installed with `amdgpu-install --usecase=wsl,hip --no-dkms`, `/opt/rocm/lib/libamdhip64.so.7` + `libhiprtc.so.7`, Rust `1.101.0`, `gfortran 13.3.0`, `ngspice-47`):

- **`rocminfo` detection:** `gfx1201` (`AMD Radeon RX 9070 XT`, wave32, `64 KiB` LDS, `16,580,064 KiB` VRAM, `amdgcn-amd-amdhsa--gfx1201`).
- **Workspace suites on Linux Zen 5 + live WSL2 `gfx1201`:**
  - `cauldrun` (`cauldrun-scheduler` Linux `/sys/devices/system/cpu` + `sched_setaffinity` Zen 5 CCD/L3 pinning, `cauldrun-hip` live `gfx1201` + `CAULDRUN_DISABLE_HIP=1`): **100% PASS** (`ds_gpu` real max error `9.807e-14`, complex max error `7.745e-15`, `dsc_exp_i = 3.049e-15`, identical `< 1e-13` certification to Windows).
  - `broomstick`, `gemmstone` (incl. `gemmstone-hip`), `furrier` (incl. `furrier-hip`), `thaum`: **100% PASS**.
- **`gemmstone-oss-suites` (Linux Zen 5 `AVX-512F`, `gfortran 13.3.0`):**
  - **Netlib Reference BLAS-3 (`S/D/C/Z`):** Standard decks + extended `N <= 65` across all 5 backend configs (`auto:1`, `sme2:1`, `neon:1`, `scalar:1`, `auto:4`) — **100% PASS**.
  - **Netlib Reference LAPACK 3.12.1 `LIN` (`S/D/C/Z`):** All `210,616` tests (`GE`, `PO`, `QR`, `Q3`, drivers, error exits) — **100% PASS** with `0` warnings and `0` unexpected fallbacks.
  - **Netlib Reference LAPACK 3.12.1 `EIG` (`S/D/C/Z`):** `SVD`, `ES`, `GS` (`S/D/C/Z`) and `SEP` (`S/C`) — **100% PASS** (the two `N=70, type=9` `SEP` ratios `66.25`/`71.83` in `DST`/`ZST` occur in non-interposed Reference LAPACK `DSYEVR`/`ZHEEVR` and reproduce identically at `66.24`/`71.76` with pure Reference LAPACK without the shim).
  - **SuiteSparse (`63` square matrices, all 11 direct/iterative solvers):** **100% PASS (`0` failures)**.
- **`ginger-spice` Linux `benches_public` + `ngspice-47` Parity:**
  - `16/16 PASS` (`2,281.2 ms` sum of medians, peak RSS `10.2–103.5 MiB`, including Linux `x86_64` `mmap`/`mprotect` W^X Tier-1 Verilog-A JIT `ms_type2_pll_va_jit`, live `ngspice-47` comparisons on all 7 compatible circuits, and live WSL2 `gfx1201` `hip_batch_mc` + `furrier-hip` HB/QPSS tests).
