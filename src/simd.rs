//! SIMD-accelerated lookup-table jumps (AVX2), layered on top of the
//! existing bit-batched lookup table ([`crate::sieve`]) and on top of the
//! existing multi-core parallelism ([`crate::verify`], via `rayon`). This
//! is additive, not a replacement: each CPU core, in addition to running
//! independently across cores (rayon), now also processes [`LANES`]
//! independent starting numbers at once *per core* via AVX2 instructions
//! operating on 4-lane 64-bit vectors.
//!
//! ## Why u64 lanes, not u128
//!
//! AVX2 has no native 128-bit-lane arithmetic, and emulating full 128-bit
//! SIMD multiply would be substantial additional unsafe code for a dubious
//! correctness/complexity trade-off at the scale this project actually
//! verifies. Instead, this engine uses 64-bit lanes with a *provably* safe
//! envelope: given a (deliberately small) window size `k`, [`SimdSieve::new`]
//! computes an exact `safe_max_n` such that `n * mult + add < u64::MAX` is
//! guaranteed for every table entry whenever `n <= safe_max_n` (computed
//! from the table's actual max multiplier/additive-constant, not assumed).
//! Every SIMD jump checks this bound *before* it is issued; any lane whose
//! value would exceed it - or that lands on the terminal `{1, 2}` cycle -
//! is handed off to the already cross-verified, fully general u128 scalar
//! engine ([`crate::sieve::Sieve`]) for the rest of its trajectory. So
//! correctness never depends on the SIMD path being used at all - only
//! performance does.
//!
//! ## Runtime feature detection
//!
//! AVX2 is never assumed to be present. [`verify_range_simd`] checks
//! `is_x86_feature_detected!("avx2")` and transparently falls back to the
//! scalar accelerated engine (same result, just without the SIMD speedup)
//! when it isn't - so this crate still runs correctly on any x86_64 CPU,
//! and on non-x86_64 targets entirely (where the AVX2 code doesn't even
//! compile; see the `#[cfg(target_arch = "x86_64")]` gates below).
//!
//! ## Mandatory cross-verification
//!
//! See `tests/simd_cross_verification.rs`: this SIMD path must agree
//! exactly with the scalar accelerated engine (itself already gated
//! against the naive reference - see `tests/cross_verification.rs`) before
//! being trusted for anything, the same discipline as everywhere else in
//! this project.

use crate::sieve::{build_table, Sieve};
use crate::verify::{verify_range_accelerated, BatchReport};
use rayon::prelude::*;

/// AVX2 processes four 64-bit lanes per 256-bit register.
pub const LANES: usize = 4;

/// A SIMD-accelerated engine: a small lookup table (window size `k`, kept
/// deliberately small so its entries stay u64-safe) plus a computed safe
/// envelope, plus a scalar fallback engine for anything outside that
/// envelope or that reaches the terminal cycle.
pub struct SimdSieve {
    k: u32,
    mask: u64,
    mult: Vec<u64>,
    add: Vec<u64>,
    shift: Vec<u32>,
    /// Any `n <= safe_max_n` is guaranteed (by exact construction, not
    /// assumption) to satisfy `n * mult + add < u64::MAX` for every table
    /// entry.
    safe_max_n: u64,
    /// Proven-correct scalar engine (u128, no overflow risk at any scale
    /// this project reaches) used for: (a) any lane whose value exceeds
    /// `safe_max_n`, and (b) any lane whose jump lands on the terminal
    /// `{1, 2}` cycle, reusing the already-correct cycle-handling logic
    /// there instead of reimplementing it for SIMD.
    fallback: Sieve,
}

impl SimdSieve {
    /// `k` should be kept small (16 is a good default) so the table's
    /// entries are comfortably u64-safe; `k_fallback` sizes the scalar
    /// fallback engine's own table independently (can be larger, since it
    /// runs on u128 with no overflow concern).
    pub fn new(k: u32, k_fallback: u32) -> Self {
        assert!(
            k <= 24,
            "k={k} is too large for the SIMD engine's u64-lane safety envelope - keep it small (16-20)"
        );
        let table = build_table(k);
        let mut mult = Vec::with_capacity(table.len());
        let mut add = Vec::with_capacity(table.len());
        let mut shift = Vec::with_capacity(table.len());
        for e in &table {
            assert!(e.mult <= u64::MAX as u128, "mult overflowed u64 for k={k}");
            assert!(e.add <= u64::MAX as u128, "add overflowed u64 for k={k}");
            mult.push(e.mult as u64);
            add.push(e.add as u64);
            shift.push(e.shift);
        }
        let max_mult = *mult.iter().max().unwrap();
        let max_add = *add.iter().max().unwrap();
        // Exact: the largest n for which n*max_mult + max_add < 2^64 is
        // guaranteed to also satisfy n*mult+add < 2^64 for every table
        // entry, since every entry's mult <= max_mult and add <= max_add.
        let safe_max_n = ((u64::MAX as u128 - max_add as u128) / max_mult as u128) as u64;

        SimdSieve {
            k,
            mask: (1u64 << k) - 1,
            mult,
            add,
            shift,
            safe_max_n,
            fallback: Sieve::new(k_fallback),
        }
    }

    /// Exposed for tests: the computed safe envelope boundary.
    pub fn safe_max_n(&self) -> u64 {
        self.safe_max_n
    }
}

/// Run one group of up to [`LANES`] independent numbers to completion
/// (every active lane reaches 1), using scalar logic only - no SIMD
/// intrinsics. This is the portable reference the AVX2 path below must
/// match exactly, and is also what actually runs on non-x86_64 targets or
/// when AVX2 isn't detected at runtime.
fn run_group_scalar(simd: &SimdSieve, n: [u64; LANES], mut active: [bool; LANES]) -> [u64; LANES] {
    let mut n = n;
    let mut steps = [0u64; LANES];
    loop {
        if active.iter().all(|&a| !a) {
            break;
        }
        for i in 0..LANES {
            if !active[i] {
                continue;
            }
            if n[i] == 1 {
                active[i] = false;
                continue;
            }
            if n[i] > simd.safe_max_n {
                let r = simd.fallback.verify_one(n[i] as u128);
                steps[i] += r.stopping_time;
                active[i] = false;
                continue;
            }
            let r = (n[i] & simd.mask) as usize;
            let next = (n[i] * simd.mult[r] + simd.add[r]) >> simd.shift[r];
            if next == 1 || next == 2 {
                let r = simd.fallback.verify_one(n[i] as u128);
                steps[i] += r.stopping_time;
                active[i] = false;
            } else {
                n[i] = next;
                steps[i] += simd.k as u64;
            }
        }
    }
    steps
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    /// One vectorized jump for 4 lanes: `(n * mult + add) >> shift`,
    /// computed via 32x32->64 partial products (`n` split into hi/lo
    /// 32-bit halves since AVX2 has no native 64x64 multiply), which is
    /// exact precisely because [`SimdSieve::safe_max_n`] guarantees the
    /// true product never exceeds 64 bits for any lane this is called on.
    #[target_feature(enable = "avx2")]
    unsafe fn simd_jump(n: __m256i, mult: __m256i, add: __m256i, shift: __m256i) -> __m256i {
        let mask32 = _mm256_set1_epi64x(0xFFFF_FFFFu32 as i64);
        let n_hi = _mm256_srli_epi64(n, 32);
        let n_lo = _mm256_and_si256(n, mask32);
        let hi_prod = _mm256_mul_epu32(n_hi, mult);
        let lo_prod = _mm256_mul_epu32(n_lo, mult);
        let hi_shifted = _mm256_slli_epi64(hi_prod, 32);
        let sum = _mm256_add_epi64(_mm256_add_epi64(hi_shifted, lo_prod), add);
        _mm256_srlv_epi64(sum, shift)
    }

    /// AVX2 version of [`super::run_group_scalar`]: must produce bit-for-bit
    /// identical results (that's exactly what
    /// `tests/simd_cross_verification.rs` checks).
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn run_group_avx2(
        simd: &SimdSieve,
        mut n: [u64; LANES],
        mut active: [bool; LANES],
    ) -> [u64; LANES] {
        let mut steps = [0u64; LANES];
        loop {
            if active.iter().all(|&a| !a) {
                break;
            }
            let mut mult_arr = [0u64; LANES];
            let mut add_arr = [0u64; LANES];
            let mut shift_arr = [0u64; LANES];
            for i in 0..LANES {
                if !active[i] {
                    continue;
                }
                if n[i] == 1 {
                    active[i] = false;
                    continue;
                }
                if n[i] > simd.safe_max_n {
                    let r = simd.fallback.verify_one(n[i] as u128);
                    steps[i] += r.stopping_time;
                    active[i] = false;
                    continue;
                }
                let r = (n[i] & simd.mask) as usize;
                mult_arr[i] = simd.mult[r];
                add_arr[i] = simd.add[r];
                shift_arr[i] = simd.shift[r] as u64;
            }
            if active.iter().all(|&a| !a) {
                break;
            }

            let n_vec = _mm256_loadu_si256(n.as_ptr() as *const __m256i);
            let mult_vec = _mm256_loadu_si256(mult_arr.as_ptr() as *const __m256i);
            let add_vec = _mm256_loadu_si256(add_arr.as_ptr() as *const __m256i);
            let shift_vec = _mm256_loadu_si256(shift_arr.as_ptr() as *const __m256i);
            let next_vec = simd_jump(n_vec, mult_vec, add_vec, shift_vec);
            let mut next_arr = [0u64; LANES];
            _mm256_storeu_si256(next_arr.as_mut_ptr() as *mut __m256i, next_vec);

            for i in 0..LANES {
                if !active[i] {
                    continue;
                }
                let next = next_arr[i];
                if next == 1 || next == 2 {
                    let r = simd.fallback.verify_one(n[i] as u128);
                    steps[i] += r.stopping_time;
                    active[i] = false;
                } else {
                    n[i] = next;
                    steps[i] += simd.k as u64;
                }
            }
        }
        steps
    }
}

fn run_group(simd: &SimdSieve, n: [u64; LANES], active: [bool; LANES]) -> [u64; LANES] {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            // Safety: AVX2 support was just confirmed at runtime.
            return unsafe { avx2::run_group_avx2(simd, n, active) };
        }
    }
    run_group_scalar(simd, n, active)
}

/// Verify `[lo, hi)` using the SIMD-accelerated engine where AVX2 is
/// available, parallelized across cores with rayon on top (additive to,
/// not a replacement for, the existing multi-core path). Falls back to
/// [`crate::verify::verify_range_accelerated`] (the scalar accelerated
/// engine) wherever AVX2 isn't available at runtime, or on non-x86_64
/// targets - always correct, with performance the only thing that varies.
pub fn verify_range_simd(simd: &SimdSieve, lo: u64, hi: u64) -> BatchReport {
    #[cfg(target_arch = "x86_64")]
    {
        if !is_x86_feature_detected!("avx2") {
            return verify_range_accelerated(&simd.fallback, lo, hi);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        return verify_range_accelerated(&simd.fallback, lo, hi);
    }

    #[cfg(target_arch = "x86_64")]
    {
        let total = hi - lo;
        let num_groups = total.div_ceil(LANES as u64);
        let (max_stopping_time, count) = (0..num_groups)
            .into_par_iter()
            .map(|g| {
                let base = lo + g * LANES as u64;
                let mut n_arr = [1u64; LANES];
                let mut active = [false; LANES];
                let mut local_count = 0u64;
                for (i, slot) in n_arr.iter_mut().enumerate() {
                    let v = base + i as u64;
                    if v < hi {
                        *slot = v;
                        active[i] = true;
                        local_count += 1;
                    }
                }
                let steps = run_group(simd, n_arr, active);
                let mut local_max = 0u64;
                for i in 0..LANES {
                    if active[i] {
                        local_max = local_max.max(steps[i]);
                    }
                }
                (local_max, local_count)
            })
            .reduce(|| (0u64, 0u64), |a, b| (a.0.max(b.0), a.1 + b.1));
        BatchReport {
            count,
            max_stopping_time,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safe_max_n_is_computed_and_sane() {
        let simd = SimdSieve::new(16, 20);
        // For k=16, mult tops out at 3^16 = 43,046,721, so safe_max_n
        // should be in the hundreds of billions - comfortably above any
        // range this project verifies in a single session.
        assert!(simd.safe_max_n() > 100_000_000_000);
    }

    #[test]
    fn scalar_group_runner_matches_naive_shortcut_trace() {
        use crate::collatz::trace_shortcut;
        let simd = SimdSieve::new(14, 18);
        for base in (1u64..5000).step_by(LANES) {
            let mut n_arr = [1u64; LANES];
            let mut active = [false; LANES];
            for i in 0..LANES {
                n_arr[i] = base + i as u64;
                active[i] = true;
            }
            let steps = run_group_scalar(&simd, n_arr, active);
            for i in 0..LANES {
                let expected = trace_shortcut(n_arr[i] as u128).stopping_time;
                assert_eq!(steps[i], expected, "mismatch at n={}", n_arr[i]);
            }
        }
    }
}
