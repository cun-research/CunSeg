//! NEON as the kernels see it: 4 numbers per register, 6 registers per block.
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(not(target_arch = "aarch64"))]
use super::tests::arm::*;

pub type Int = int32x4_t;
pub type Float = float32x4_t;
pub const LANES: usize = 4;

macro_rules! operations { ($($item:item)*) => { $(#[inline] #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))] $item)* } }
operations! {
    pub fn zero() -> Int { vdupq_n_s32(0) }
    pub fn all_int(v: i32) -> Int { vdupq_n_s32(v) }
    pub fn all(v: f32) -> Float { vdupq_n_f32(v) }
    // SAFETY of the loads and stores: the caller has a pointer to LANES numbers (`group`: 4 bytes, `store_bytes`: BLOCK bytes)
    pub unsafe fn load_int<T>(p: *const T) -> Int { vreinterpretq_s32_u8(vld1q_u8(p.cast())) }
    pub unsafe fn load(p: *const f32) -> Float { vld1q_f32(p) }
    pub unsafe fn store(p: *mut f32, v: Float) { vst1q_f32(p, v) }
    pub unsafe fn group(p: *const u8) -> Int { vdupq_n_s32(p.cast::<i32>().read_unaligned()) }
    pub fn add_int(a: Int, b: Int) -> Int { vaddq_s32(a, b) }
    pub fn add(a: Float, b: Float) -> Float { vaddq_f32(a, b) }
    pub fn mul(a: Float, b: Float) -> Float { vmulq_f32(a, b) }
    pub fn relu(a: Float) -> Float { vmaxq_f32(a, vdupq_n_f32(0.0)) }
    /// a * b + sum
    pub fn fused(a: Float, b: Float, sum: Float) -> Float { vfmaq_f32(sum, a, b) }
    /// Sums -> rounded and limited floats (still without the zero point).
    pub fn rounded(sum: Int, scale: Float, lo: Float, hi: Float) -> Float {
        vrndnq_f32(vminq_f32(vmaxq_f32(vmulq_f32(vcvtq_f32_s32(sum), scale), lo), hi))
    }
    /// Rounds and writes one block as u8.
    pub unsafe fn store_bytes(o: *mut u8, v: [Float; 6]) {
        for k in 0..3 {
            let (a, b) = (vcvtnq_s32_f32(v[2 * k]), vcvtnq_s32_f32(v[2 * k + 1]));
            vst1_u8(o.add(8 * k), vqmovun_s16(vcombine_s16(vqmovn_s32(a), vqmovn_s32(b))));
        }
    }
}

/// sum += products of 4 unsigned bytes with 4 unsigned bytes
#[inline]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon,dotprod"))]
pub fn dot_unsigned(sum: Int, x: Int, w: Int) -> Int {
    udot(sum, x, w)
}

/// `vdotq_u32`: intrinsic is not in the stable library of older compilers.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn udot(mut sum: Int, x: Int, w: Int) -> Int {
    // SAFETY: only registers, and the caller has checked `dotprod`
    unsafe { std::arch::asm!("udot {0:v}.4s, {1:v}.16b, {2:v}.16b", inout(vreg) sum, in(vreg) x, in(vreg) w, options(pure, nomem, nostack, preserves_flags)) };
    sum
}
