# Apple Metal Objective-C FFI & `MetalFlight` Safety Proofs

**Modules:** `cauldrun-metal/src/{ffi,context,buffer,arena,dispatch}.rs` (`#![deny(unsafe_op_in_unsafe_fn)]`), `cauldrun-metal/src/sha256.rs` (`#![forbid(unsafe_code)]`)  
**Mechanical Verification:** `MTL_DEBUG_LAYER=1` full suite + `100,000`-dispatch flat-RSS soak (`tests/soak_and_oracle.rs`), `CAULDRUN_DISABLE_METAL=1` fallback, compile-fail borrow/POD doctests, cross-target `x86_64-unknown-linux-gnu` stub checks

---

## 1. Quarantined Objective-C ABI Invariants

All raw `unsafe extern "C"` declarations (`MTLCreateSystemDefaultDevice`, `objc_getClass`, `sel_registerName`, `objc_msgSend`, `objc_autoreleasePoolPush`, `objc_autoreleasePoolPop`, `dispatch_data_create`, `dispatch_release`, `sysctlbyname`) are strictly confined to `crates/cauldrun-metal/src/ffi.rs` under `#[cfg(all(target_vendor = "apple", not(miri)))]`.

1. **Exact non-variadic `objc_msgSend` casts:** Every message send transmutes `objc_msgSend` to the exact non-variadic `unsafe extern "C" fn(Receiver, Sel, ...Args) -> Ret` signature matching Apple's arm64 and x86_64 ABIs, including by-value `#[repr(C)] MtlSize` (3 × `usize`) and `f64` (`CFTimeInterval` returned in `d0`/`xmm0`).
2. **Optional selector guards:** Every versioned Metal/Foundation property or method (`hasUnifiedMemory`, `maxThreadgroupMemoryLength`, `GPUStartTime`, `GPUEndTime`, `memoryBarrierWithScope:`, `newBinaryArchiveWithDescriptor:error:`, `newComputePipelineStateWithDescriptor:options:reflection:error:`) is probed via `-[NSObject respondsToSelector:]` before invocation, preventing unrecognized-selector `NSInvalidArgumentException` throws.

---

## 2. Retain/Release Ownership & `@autoreleasepool` Balance

Every Objective-C object created in `ffi.rs` follows strict Cocoa ownership rules:

| Handle / Helper | Creation Method | Retain Count | Release Guarantee |
| :--- | :--- | :--- | :--- |
| `AutoreleasePool` | `objc_autoreleasePoolPush()` | Scoped stack frame | `Drop` pops exact token on same thread (including unwind) |
| `OwnedId` | `alloc`/`init` / `new*` | `+1` | `Drop` calls `-[obj release]` unless transferred via `into_raw()` |
| `RawDevice` | `MTLCreateSystemDefaultDevice` + `newCommandQueue` | `+1` each | `Drop` releases `queue` then `device` inside `AutoreleasePool` |
| `RawLibrary` | `newLibraryWithSource:` / `newLibraryWithData:` | `+1` | `Drop` releases inside `AutoreleasePool`; `dispatch_data_t` freed via `dispatch_release` |
| `RawPipeline` | `newComputePipelineStateWith*` | `+1` | `Drop` releases inside `AutoreleasePool` |
| `RawSharedBuffer` | `newBufferWithLength:options:` | `+1` | Zero-initialized on alloc; `Drop` releases inside `AutoreleasePool` |
| `RawFlight` | `-[queue commandBuffer]` + `-[cmd retain]` | `+1` | `Drop` waits until completed if unwaited, then releases inside `AutoreleasePool` |

**Empirical Proof (100k-Dispatch Soak):** `tests/soak_and_oracle.rs::metal_autoreleasepool_soak_maintains_flat_rss` executes `100,000` live Metal compute dispatches (both synchronous and double-buffered `MetalFlight` async flights) under `MTL_DEBUG_LAYER=1` and samples live Mach `MACH_TASK_BASIC_INFO.resident_size` before and after, confirming flat resident memory (`ΔRSS << 16 MiB`) and zero ObjC/Metal validation warnings.

---

## 3. Pre-`objc_msgSend` Validation Eliminating `NSException` Unwinds

Throwing an Objective-C `NSException` across an `extern "C"` Rust boundary is immediate undefined behavior. Before encoding any pass, `dispatch::validate_dispatch_pass` rejects all invalid states with `Err(MetalError::InvalidArgument)`:
- Any zero dimension in `grid` or `threadgroup`, or 3D threadgroup volume overflow / exceeding `pipeline.max_threads_per_threadgroup()`.
- Any buffer, inline bytes, or threadgroup memory slot index $\ge 31$ (Metal's compute argument table limit).
- Any buffer offset $\ge \text{byte\_len}$ or non-zero offset $\ge \text{logical\_bytes}$.
- Any inline `setBytes` slice with length $0$ or $> 4,096$ bytes.
- Any threadgroup memory length not a multiple of `16` bytes, or cumulative length exceeding `device.maxThreadgroupMemoryLength`.

---

## 4. `MetalFlight<'a>` Async Lifetime & `mem::forget` Soundness

### Theorem 4.1 (Zero CPU↔GPU Data Races & Unwind Soundness)
1. **Compile-time borrow enforcement:** `dispatch_1d_async<'a>` and `dispatch_batch_async<'a>` tie the returned `MetalFlight<'a>` via `PhantomData<&'a ()>` to `&'a MetalContext`, `&'a MetalPipeline`, and every `&'a SharedMetalBuffer` bound in `buffers`. While `flight` is alive, Rust's borrow checker statically forbids `as_mut_slice` or dropping any bound buffer (verified by compile-fail doctest on `MetalFlight`).
2. **Early-return & panic-unwind safety:** If a `MetalFlight<'a>` is dropped without calling `.wait()`, `RawFlight::drop` calls `wait_command_buffer_cooperative(self.cmd)` (which itself uses an inner `WaitOnDrop` guard calling `waitUntilCompleted`) **before** releasing the command buffer and before the `'a` borrow ends.
3. **`std::mem::forget` resilience:** `encode_and_commit_async` allocates command buffers via `-[MTLCommandQueue commandBuffer]` (**retained** references, unlike synchronous `commandBufferWithUnretainedReferences`). Even if a caller deliberately leaks a `MetalFlight<'a>` with `std::mem::forget(flight)` and subsequently drops a bound `SharedMetalBuffer`, Metal retains the underlying `MTLBuffer` and `MTLComputePipelineState` until the GPU completes, preventing GPU use-after-free. $\square$

---

## 5. `MetalPod` Zero-Copy Unified Memory Soundness

`SharedMetalBuffer` allocations are rounded to `METAL_PAGE_ALIGN` (`16 KiB`), verified to satisfy `ptr % LANE_ALIGN == 0`, and zero-initialized across full page capacity immediately upon allocation. `as_slice<T: MetalPod>` and `as_mut_slice<T: MetalPod>` enforce `count * size_of::<T>() <= logical_bytes` and pointer alignment, while `MetalPod` statically rejects padded structs and types with invalid bit patterns (`bool`, `NonZeroU32` — verified by compile-fail doctests in `buffer.rs`).
