# Double-Single (`DS_FLOAT2_MSL_HEADER`) Error Bounds & 60-Digit Oracle Certification

**Modules:** `cauldrun-metal/src/ds.rs` (`#![forbid(unsafe_code)]`), `cauldrun-metal/tests/ds_gpu.rs`, `cauldrun-metal/tests/soak_and_oracle.rs`  
**Related Proof:** `docs/proofs/hip_ffi_and_ds_float2.md` (AMD `gfx1201` RDNA 4 companion bounds)

---

## 1. Representation & Strict IEEE-754 Compilation Invariant

A double-single value $x$ is represented as a Metal `float2(x.x, x.y)` $= (x_{\text{hi}}, x_{\text{lo}})$ satisfying the non-overlapping invariant:
$$|x_{\text{lo}}| \le \frac{1}{2}\operatorname{ulp}(x_{\text{hi}}), \qquad x = x_{\text{hi}} + x_{\text{lo}}$$
With binary32 unit roundoff $u = 2^{-24} \approx 5.96 \times 10^{-8}$, the pair carries $48$ significant bits with effective unit roundoff:
$$u_{\text{ds}} = u^2 = 2^{-48} \approx 3.55 \times 10^{-15}$$

### Critical Compiler Contract
Knuth's `TwoSum` and Dekker's `TwoProd` rely on exact IEEE-754 round-to-nearest-even semantics. Aggressive FP contraction or fast-math reassociation collapses $(s - a)$ and destroys the low-order residual $e$. `cauldrun-metal` enforces **two independent safeguards**:
1. `DS_FLOAT2_MSL_HEADER` opens with `#pragma clang fp contract(off)` and uses explicit `metal::fma(a, b, -p)` solely inside `ds_two_prod`.
2. Callers compile double-single libraries with `compile_library_kernels_with_options(..., fast_math = false)` (`MTLCompileOptions.fastMathEnabled = NO`).

---

## 2. Error-Free Transformations & Arithmetic Bounds

Within the normal binary32 exponent range (no overflow above $3.4 \times 10^{38}$ and no subnormal low-word underflow below $2^{24} \cdot \texttt{f32::MIN\_POSITIVE} \approx 1.97 \times 10^{-31}$):

| Primitive | Algorithm | Forward Relative Error Bound |
| :--- | :--- | :--- |
| `ds_two_sum(a, b)` | Knuth 6-FLOP EFT | **Exact**: $s + e = a + b$ |
| `ds_quick_two_sum(a, b)` | Dekker 3-FLOP EFT ($\|a\| \ge \|b\|$) | **Exact**: $s + e = a + b$ |
| `ds_two_prod(a, b)` | Hardware `metal::fma(a, b, -p)` | **Exact**: $p + e = a \cdot b$ (with `!isfinite(p)` guard preventing `Inf - Inf = NaN`) |
| `ds_add` / `ds_sub` | Sloppy/accurate two-sum + two-step renorm | $\le 3 u^2 \approx 1.07 \times 10^{-14}$ |
| `ds_mul` | `ds_two_prod` + cross-term FMA + renorm | $\le 4 u^2 \approx 1.42 \times 10^{-14}$ |
| `ds_fma(a, b, c)` | `ds_add(ds_mul(a, b), c)` | $\le 7 u^2 \cdot \frac{\|ab\| + \|c\|}{\|ab + c\|}$ |
| `ds_div(a, b)` | 3-term compensated long division ($q_1, q_2, q_3$) | $\le 6 u^2 \approx 2.13 \times 10^{-14}$ |
| `ds_sqrt(a)` | `metal::sqrt` + 1 double-single Heron step | $\le 4 u^2$ (quadratic convergence from $24 \to 48$ bits) |

---

## 3. Transcendental & Complex Bounds

### 3.1 `ds_exp(x)`
- Range reduction: $x = k \ln 2 + r$ with $k = \operatorname{rint}(x / \ln 2)$ and $|r| \le \frac{1}{2}\ln 2 \approx 0.3466$, using a 48-bit split of $\ln 2$.
- Degree-11 Horner Taylor series on $|r| \le 0.3466$: truncation remainder $|r|^{12} / 12! \le 5.8 \times 10^{-15} < 2 u^2$.
- Scaling via `ds_ldexp(poly, k)` is bit-exact for normal outputs ($x \in [-70.5, +88.5]$).

### 3.2 `ds_log(x)`
- Extracts binary exponent $k$ via `metal::frexp` and normalizes mantissa $m \in [0.75, 1.5)$ so $k = 0$ near $x = 1$ (avoiding catastrophic cancellation on $\ln(1 + 2^{-28})$).
- Applies one double-single Halley/Padé step $y' = y + 2 \frac{m - e^y}{m + e^y}$ starting from `metal::log(m.x)` (cubic convergence $O(\epsilon_{32}^3) \approx 2^{-72}$), then adds $k \cdot \text{DS\_LN2}$.

### 3.3 `ds_sincos(x)` / `ds_sin(x)` / `ds_cos(x)`
- **3-limb Cody–Waite reduction (72-bit $\pi/2$):**
  $$\frac{\pi}{2} = P_0 + P_1 + P_2 + \delta, \qquad |\delta| = 1.056 \times 10^{-23}$$
  where `P0 = 0x1.921fb6p+0f`, `P1 = -0x1.777a5cp-25f`, `P2 = -0x1.ee59dap-50f`.
- Computing $k = \operatorname{rint}(x \cdot \frac{2}{\pi})$ (exact integer in `f32` for $|x| \le 2.6 \times 10^7$) and subtracting `ds_two_prod(k, P0)`, `ds_two_prod(k, P1)`, `ds_two_prod(k, P2)` successively preserves exact 48-bit reduced angle $r \in [-\pi/4, \pi/4]$ (Sterbenz cancellation on `x.x - t0.x`).
- Degree-17 odd Horner polynomial for $\sin(r)$ (truncation error $(\pi/4)^{19}/19! < 8 \times 10^{-20}$) and degree-16 even Horner polynomial for $\cos(r)$ (truncation error $(\pi/4)^{18}/18! < 2 \times 10^{-18}$), followed by exact quadrant rotation $q = \text{int}(k) \mathbin{\&} 3$.

### 3.4 Complex Operations (`ds_complex` / `dsc_*`)
- `dsc_add`, `dsc_sub`, `dsc_conj`, `dsc_mul`, `dsc_fma`, and `dsc_exp_i` inherit componentwise ~48-bit bounds directly from `ds_*` and `ds_sincos`.
- **Overflow/underflow-safe `dsc_abs` and `dsc_div`:** Both extract the maximum component binary exponent via `metal::frexp` and scale operands by exact powers of two via `ds_ldexp(..., -e)` before squaring/dividing, restoring the exponent via `ds_ldexp(..., ea - eb)` at the end. Power-of-two scaling introduces **zero mantissa rounding error** and keeps intermediate squares strictly in $[0.25, 2.0]$ across inputs spanning $[10^{-25}, 10^{30}]$.

---

## 4. Subnormal-Flush Caveats & 60-Digit Live Metal Certification

- **Low-word subnormal boundary:** If $|x| < 2^{24} \cdot \texttt{f32::MIN\_POSITIVE} \approx 1.97 \times 10^{-31}$ (e.g., $\exp(-80.25) \approx 1.4 \times 10^{-35}$), the low word $x_{\text{lo}} \approx 8 \times 10^{-43}$ enters FP32 subnormal territory (or flushes to zero on FTZ GPUs), smoothly degrading from 48-bit to 24-bit precision without producing `NaN`.
- **Certified hardware verification (`crates/cauldrun-metal/tests/soak_and_oracle.rs`):** Every real and complex operation (`ds_add`, `ds_sub`, `ds_mul`, `ds_div`, `ds_sqrt`, `ds_fma`, `ds_exp`, `ds_log`, `ds_sin`, `ds_cos`, `ds_sincos`, `dsc_add`, `dsc_sub`, `dsc_mul`, `dsc_div`, `dsc_conj`, `dsc_abs`, `dsc_fma`, `dsc_exp_i`) is verified on live Apple M6 Metal hardware under `MTL_DEBUG_LAYER=1` against 110-digit Python `decimal` reference vectors (encoded as exact 106-bit `(ref_hi, ref_lo)` `f64` pairs) across normal, cancellation-heavy, large-angle ($\pm 10^5$), and extreme-scale ($10^{-25}, 10^{30}$) inputs with `< 1e-13` relative error.
