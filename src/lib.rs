//! collatz-verifier: a correctness-first computational verification tool for the
//! Collatz conjecture.
//!
//! This crate does **not** attempt to prove the Collatz conjecture. It verifies,
//! by direct computation, that every positive integer in a given range reaches 1
//! under repeated application of the Collatz map. See the README for the exact
//! scope and honesty notes, and for citations of the published verification
//! record this work is checked against.

pub mod checkpoint;
pub mod collatz;
pub mod coordinator;
pub mod distributed;
pub mod odd_sieve;
pub mod sieve;
pub mod simd;
pub mod verify;
