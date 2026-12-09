//! Bit-batched lookup table acceleration for the Collatz shortcut map.
//!
//! ## Provenance
//!
//! This technique belongs to the family of "bit-batched lookup table"
//! accelerations used in the published computational-verification literature
//! for the Collatz conjecture, most notably:
//!
//! - David Bařina, "Convergence verification of the Collatz problem",
//!   *The Journal of Supercomputing* 77, 2681-2688 (2021).
//!   DOI: 10.1007/s11227-020-03368-x.
//! - David Barina, "Improved verification limit for the convergence of the
//!   Collatz conjecture", *The Journal of Supercomputing* 81:810 (2025).
//!   DOI: 10.1007/s11227-025-07337-0.
//!
//! The core idea predates Barina's papers (it is the standard "k-bit batch"
//! trick used by earlier Collatz-verification efforts, e.g. Eric Roosendaal's
//! project) and Barina's 2021 paper explicitly frames its own contribution as
//! *replacing* the classic `O(2^k)`-sized precomputed table with a smaller
//! `O(k)`-sized construction. **We implement the classic `O(2^k)` table**,
//! not Barina's newer `O(k)` construction — the paper does not publish full
//! implementation-level pseudocode, and we are not willing to claim a
//! "faithful reproduction" of an optimization we have not independently
//! derived and verified. See the README "what this does and does not claim"
//! section for the explicit scope statement. The `O(2^k)` table still gives
//! a real, substantial, independently-verified speedup over naive
//! step-by-step simulation (see benches / the cross-verification gate),
//! which is the actual engineering claim this crate makes.
//!
//! ## The math
//!
//! For a window size `k`, and any starting value `n` with low bits
//! `r = n mod 2^k`, applying the shortcut map `k` times in a row produces a
//! result that can be written in closed form:
//!
//! ```text
//! advance_k(n) = (n * mult[r] + add[r]) >> shift[r]
//! ```
//!
//! where `mult[r]`, `add[r]`, `shift[r]` depend *only* on `r`, not on the
//! high-order bits of `n`. This holds because **every shortcut step ends in
//! a division by 2**:
//!
//! - An even shortcut step computes `n/2` directly.
//! - An odd shortcut step computes `(3n+1)/2` — and `3n+1` is guaranteed
//!   even whenever `n` is odd, so this division is exact too.
//!
//! Both branches therefore cost exactly one bit of "known low bits" per
//! step (the new low `(m-1)` bits are a function of the old low `m` bits
//! shifted right by one), and neither branch ever *depends on* any unknown
//! high bit to be computed correctly (multiplying and adding mod `2^m` only
//! touches the low `m` bits of the operands). This is the detail an earlier,
//! buggy version of this module got wrong — it modeled the odd branch on
//! the *standard* map's `3n+1` (no division, no precision cost), which
//! builds a table for the wrong function entirely and made
//! [`Sieve::verify_one`]'s jumps land on values the `{1, 2}`-cycle check
//! below could not recognize, spinning forever. The fix, and why it must be
//! both branches costing one bit, is what makes the following true: `k`
//! known low bits are always exactly enough information to determine the
//! parity decisions (and hence the exact closed-form multiplier/
//! additive-constant/shift) of the next `k` shortcut steps, regardless of
//! the magnitude of `n`. We precompute this closed form once per residue
//! `r in [0, 2^k)` by direct symbolic simulation (see [`build_table`]), then
//! reuse it for every `n` that shares that residue.
//!
//! ## Handling the terminal cycle (1 <-> 2)
//!
//! The shortcut map sends 1 -> 2 -> 1 -> 2 -> ... forever. A monolithic
//! `k`-step jump does not reveal *where inside* those `k` steps the
//! trajectory first reached 1 — only whether the endpoint landed in the
//! `{1, 2}` cycle. [`Sieve::verify_one`] detects a jump landing on 1 or 2
//! and falls back to an exact step-by-step re-simulation of just that last
//! batch (at most `k` extra steps, a one-time O(k) cost per verified
//! number) to recover the exact stopping time, so the accelerated path's
//! reported stopping times are bit-for-bit identical to the naive
//! reference's — this is exactly what the cross-verification gate in
//! `tests/cross_verification.rs` checks.

use crate::collatz::step_shortcut;

/// One precomputed table entry: advancing any `n` with `n mod 2^k == r` by
/// exactly `k` shortcut steps is `(n * mult + add) >> shift`.
#[derive(Debug, Clone, Copy)]
pub struct TableEntry {
    pub mult: u128,
    pub add: u128,
    pub shift: u32,
}

/// Build the `O(2^k)` bit-batched lookup table for window size `k`.
///
/// Costs `O(k * 2^k)` time and `O(2^k)` space; both are small for the
/// values of `k` this crate uses (k <= ~24).
pub fn build_table(k: u32) -> Vec<TableEntry> {
    assert!(
        (1..=30).contains(&k),
        "k out of a sane range for an in-memory O(2^k) table"
    );
    let size = 1usize << k;
    let mut table = Vec::with_capacity(size);
    for r in 0..size {
        let mut x: u128 = r as u128;
        // Number of low bits of `x` that are still a faithful
        // representation of the true trajectory value mod 2^cur_bits.
        // Both branches of the *shortcut* map end in a division by 2 (the
        // even branch directly; the odd branch via (3n+1)/2, and 3n+1 is
        // guaranteed even for odd n), so every single shortcut step - odd
        // or even - costs exactly one bit of precision. k bits are
        // therefore always enough to see exactly k shortcut steps.
        let mut cur_bits: u32 = k;
        let mut mult: u128 = 1;
        let mut add: u128 = 0;
        let mut shift: u32 = 0;
        for _ in 0..k {
            if x & 1 == 1 {
                // Odd shortcut step: real_{i+1} = (3*real_i + 1) / 2.
                mult = mult
                    .checked_mul(3)
                    .expect("table build: mult overflow (k too large)");
                add = add
                    .checked_mul(3)
                    .and_then(|v| v.checked_add(1u128 << shift))
                    .expect("table build: add overflow (k too large)");
                // (3x+1) is guaranteed even when x is odd, so >>1 is exact.
                x = (x.wrapping_mul(3).wrapping_add(1)) >> 1;
                cur_bits -= 1;
                shift += 1;
                x &= (1u128 << cur_bits) - 1;
            } else {
                // Even step: real_{i+1} = real_i / 2.
                x >>= 1;
                cur_bits -= 1;
                shift += 1;
            }
        }
        table.push(TableEntry { mult, add, shift });
    }
    table
}

/// The accelerated verification engine: a bit-batched lookup table over a
/// fixed window size `k`.
pub struct Sieve {
    pub k: u32,
    mask: u128,
    table: Vec<TableEntry>,
}

/// Outcome of verifying a single starting value against the sieve.
///
/// Deliberately does **not** include a peak value. A batched `k`-step jump
/// only ever computes the *endpoint* of the batch — it never materializes
/// the `k-1` intermediate values in between (that's the entire point of
/// batching: skipping their computation). Recovering an exact peak would
/// require inspecting every intermediate step, which defeats the purpose
/// of the lookup table. The naive reference implementation
/// ([`crate::collatz::trace_shortcut`] / `trace_full`) *does* see every
/// step and so *can* report an exact peak — that is intentionally the only
/// place in this crate peak/path-record tracking is claimed. The
/// project's mandatory cross-verification gate (and this type) is scoped
/// to exactly what the task requires: convergence (reaches 1) and exact
/// stopping time, nothing more. See the README "Lookup table acceleration"
/// and "mandatory cross-verification gate" sections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SieveResult {
    pub stopping_time: u64,
}

impl Sieve {
    pub fn new(k: u32) -> Self {
        Sieve {
            k,
            mask: (1u128 << k) - 1,
            table: build_table(k),
        }
    }

    /// Verify a single starting value `n0`, returning its exact stopping
    /// time (in shortcut-map steps — directly comparable to
    /// [`crate::collatz::trace_shortcut`]).
    ///
    /// # Panics
    /// Panics on arithmetic overflow (checked, never silently wraps) or if
    /// an implementation invariant is violated (would indicate a bug in the
    /// table construction, not a property of the conjecture).
    pub fn verify_one(&self, n0: u128) -> SieveResult {
        assert!(n0 >= 1);
        let mut n = n0;
        let mut steps: u64 = 0;

        if n == 1 {
            return SieveResult { stopping_time: 0 };
        }

        // Defense in depth: this is a hard cap on the number of k-sized
        // batch jumps, independent of the per-batch fallback cap below. If
        // the table math were ever wrong (as it briefly was during initial
        // development of this module — a mixed-up odd-step formula sent
        // numbers cycling through the wrong terminal value and this loop
        // spun forever, burning CPU silently instead of failing loudly), a
        // bad jump target could cycle without ever landing on 1 or 2. No
        // verified range in the published literature or in this crate's own
        // runs comes anywhere near needing this many batches; hitting it
        // means a bug (or, in the limit, a disproof of the conjecture), and
        // it must stop the program, not spin forever.
        let max_batches: u64 = 10_000_000;
        let mut batches: u64 = 0;

        loop {
            batches += 1;
            assert!(
                batches <= max_batches,
                "sieve did not converge within {max_batches} batches of k={} steps for n0={n0} — invariant violated",
                self.k
            );
            let r = (n & self.mask) as usize;
            let e = &self.table[r];
            let next = n
                .checked_mul(e.mult)
                .and_then(|v| v.checked_add(e.add))
                .map(|v| v >> e.shift)
                .expect("sieve overflow: n*mult+add exceeded u128 — see README overflow notes");

            if next == 1 || next == 2 {
                // The trajectory reaches the terminal {1,2} cycle somewhere
                // inside this batch of k steps. Re-simulate just this last
                // batch step-by-step (from the pre-jump `n`) to recover the
                // exact stopping time.
                let mut m = n;
                let mut local_steps = 0u64;
                let cap = (self.k as u64) * 4 + 8;
                loop {
                    if m == 1 {
                        steps += local_steps;
                        return SieveResult {
                            stopping_time: steps,
                        };
                    }
                    m = step_shortcut(m).expect("sieve fallback overflow");
                    local_steps += 1;
                    assert!(
                        local_steps <= cap,
                        "sieve fallback did not converge within {cap} steps for n0={n0} — invariant violated"
                    );
                }
            }

            n = next;
            steps += self.k as u64;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collatz::trace_shortcut;

    #[test]
    fn table_entries_are_internally_consistent_for_small_k() {
        // For a small k we can brute-force check every table entry against
        // direct step-by-step simulation using an arbitrary representative
        // n (we use several distinct high-bit paddings per residue to make
        // sure mult/add/shift truly don't depend on anything but the low
        // k bits).
        let k = 10;
        let table = build_table(k);

        for (r, entry) in table.iter().enumerate() {
            let entry = *entry;
            for pad in [0u128, 1, 7, 1000, 1_000_000] {
                let n0 = (pad << k) | (r as u128);
                if n0 == 0 {
                    continue;
                }
                // Direct step-by-step reference for k steps.
                let mut n = n0;
                for _ in 0..k {
                    n = step_shortcut(n).unwrap();
                }
                let via_table = (n0 * entry.mult + entry.add) >> entry.shift;
                assert_eq!(
                    via_table, n,
                    "table entry for r={r} disagrees with direct simulation at n0={n0}"
                );
            }
        }
    }

    #[test]
    fn sieve_matches_naive_shortcut_trace_small_range() {
        let sieve = Sieve::new(12);
        for n0 in 1u128..5000 {
            let naive = trace_shortcut(n0);
            let accel = sieve.verify_one(n0);
            assert_eq!(
                naive.stopping_time, accel.stopping_time,
                "stopping time mismatch at n0={n0}"
            );
        }
    }

    #[test]
    fn sieve_handles_k_larger_than_n() {
        // n0 smaller than 2^k must still work correctly.
        let sieve = Sieve::new(16);
        for n0 in 1u128..300 {
            let naive = trace_shortcut(n0);
            let accel = sieve.verify_one(n0);
            assert_eq!(naive.stopping_time, accel.stopping_time);
        }
    }

    #[test]
    fn sieve_handles_the_terminal_cycle_regression_case() {
        // n0=18 under k=12 was the exact case that exposed the original
        // odd-step bug (table built for the standard map instead of the
        // shortcut map): the correct shortcut trajectory is
        // 18,9,14,7,11,17,26,13,20,10,5,8,4,2,1 (14 steps), climbing
        // through 26 at step 6 - well inside the first k=12 batch jump.
        let sieve = Sieve::new(12);
        assert_eq!(sieve.verify_one(18).stopping_time, 14);
        assert_eq!(trace_shortcut(18).stopping_time, 14);
    }
}
