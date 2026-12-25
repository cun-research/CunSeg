//! The two inner loops of the network, for INT8 and FP32 weights.
//!
//! * `dense`: one block of 24 output channels of a dilated convolution, for 1 to 4 time steps at once (3 registers
//!   times 4 steps, 3 of weights and 1 of input: all 16 that AVX2 has).
//! * `linear`: input rows times a matrix, added to the output rows; it skips inputs that are zero (after a ReLU
//!   more than 80% are).
//!
//! Both finish one block of outputs for all time steps before the next one, so its weights stay in the L1 cache.
//!
//! INT8 results are those of ONNX Runtime bit for bit: exact 32-bit sums, then the same float32 operations in the
//! same order. The AVX2 path has no VNNI and splits even and odd bytes, so `maddubs` cannot saturate; every path
//! gives the same numbers. FP32 sums are fused (one rounding) in every path but the portable one of x86-64.

/// Output channels per block of packed weights.
pub const BLOCK: usize = 24;
/// Time steps that `dense` computes together.
pub const STEPS: usize = 4;

/// Set of instructions. NEON alone has no path of its own: `Portable` is compiled to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa { Portable, Avx2, AvxVnni, NeonDot, NeonI8mm }

impl Isa {
    /// From the slowest to the fastest.
    pub const ALL: [Isa; 5] = [Isa::Portable, Isa::Avx2, Isa::AvxVnni, Isa::NeonDot, Isa::NeonI8mm];

    /// Does this processor have it?
    pub fn available(self) -> bool {
        match self {
            Isa::Portable => true,
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"),
            #[cfg(target_arch = "x86_64")]
            Isa::AvxVnni => Isa::Avx2.available() && is_x86_feature_detected!("avxvnni"),
            #[cfg(target_arch = "aarch64")]
            Isa::NeonDot => std::arch::is_aarch64_feature_detected!("dotprod"),
            #[cfg(target_arch = "aarch64")]
            Isa::NeonI8mm => std::arch::is_aarch64_feature_detected!("i8mm"),
            _ => false,
        }
    }

    /// The fastest set of instructions of this processor.
    pub fn detect() -> Isa { Isa::ALL.into_iter().rev().find(|i| i.available()).unwrap_or(Isa::Portable) }
}

/// "portable", "avx2", "avxvnni", "neondot", "neoni8mm", or "best".
impl std::str::FromStr for Isa {
    type Err = crate::Error;
    fn from_str(s: &str) -> crate::Result<Isa> {
        if s == "best" { return Ok(Isa::detect()); }
        Isa::ALL.into_iter().find(|i| format!("{i:?}").eq_ignore_ascii_case(s)).ok_or_else(|| crate::err(format!("{s}: unknown set of instructions")))
    }
}

/// Input of a kernel: INT8 layers read groups of 4 bytes, FP32 layers single floats.
pub trait Elem: Copy + Default + Send + Sync + 'static {
    type Weight: Copy + Default + Send + Sync + 'static;
    type Sum: Copy + Default + Send + Sync + 'static;
    /// Input channels that share one step of the inner loop.
    const GROUP: usize;
}
impl Elem for u8 { type Weight = i8; type Sum = i32; const GROUP: usize = 4; }
impl Elem for f32 { type Weight = f32; type Sum = f32; const GROUP: usize = 1; }

/// Weights of `taps` input rows, packed as [block][tap][group][24 outputs x GROUP].
pub struct Packed<E: Elem> {
    pub inputs: usize,
    pub outputs: usize,
    pub taps: usize,
    w: Vec<E::Weight>,
    /// First weight on a 32-byte line: an unaligned one costs a second cache access for every other register.
    start: usize,
    pub bias: Vec<E::Sum>,
    /// INT8 only: sum -> output step, limits of the rounded value, and the factor behind the rounding.
    pub scale: Vec<f32>,
    pub limits: (f32, f32),
    pub post: f32,
    /// INT8 only: zero point times weight sum, per tap; what a row of padding adds to the raw sum.
    pub pad: Vec<Vec<i32>>,
}

impl<E: Elem> Packed<E> {
    pub fn groups(&self) -> usize { self.inputs.div_ceil(E::GROUP) }
    /// Channels that the kernels read of an input row.
    fn row(&self) -> usize { self.groups() * E::GROUP }
    /// Distance between two input rows and between two output rows: whole blocks (a block is a multiple of GROUP).
    pub fn stride(&self) -> usize { self.inputs.next_multiple_of(BLOCK) }
    pub fn width(&self) -> usize { self.outputs.next_multiple_of(BLOCK) }
    fn weights(&self) -> &[E::Weight] { &self.w[self.start..] }
    fn block_len(&self) -> usize { self.taps * self.row() * BLOCK }

    /// `at(output, tap, input)` gives the weight.
    pub fn new(inputs: usize, outputs: usize, taps: usize, at: impl Fn(usize, usize, usize) -> E::Weight) -> Self {
        let mut p: Packed<E> = Packed { inputs, outputs, taps, w: vec![], start: 0, bias: vec![], scale: vec![], limits: (0.0, 0.0), post: 1.0, pad: vec![] };
        p.w = vec![E::Weight::default(); p.block_len() * p.width() / BLOCK + 32];
        p.start = p.w.as_ptr().align_offset(32).min(32);
        for o in 0..outputs {
            for tap in 0..taps {
                for i in 0..inputs {
                    let group = tap * p.groups() + i / E::GROUP;
                    let at_w = o / BLOCK * p.block_len() + group * BLOCK * E::GROUP + o % BLOCK * E::GROUP + i % E::GROUP;
                    let at_w = p.start + at_w;
                    p.w[at_w] = at(o, tap, i);
                }
            }
        }
        p
    }
}

impl Packed<u8> {
    /// `Isa::NeonDot` multiplies unsigned with unsigned bytes only: weights + 128, and the kernels take 128 times the
    /// sum of the inputs off again.
    pub fn flip(&mut self) { for w in &mut self.w { *w ^= i8::MIN; } }
}

pub trait Kernel: Elem {
    /// Block `b` of the output rows of 1 to 4 steps, from the taps `first..first + rows.len()`; `rows[tap][step]`.
    /// INT8 output: value after ReLU, quantized again (zero point 0). FP32 output: after ReLU.
    fn dense(isa: Isa, p: &Packed<Self>, b: usize, first: usize, rows: &[[&[Self]; STEPS]], steps: usize, bias: &[Self::Sum], out: &mut [Self]);
    /// out += rounded(rows * weights) * post
    fn linear(isa: Isa, p: &Packed<Self>, rows: &[Self], busy: &mut Busy, out: &mut [f32]);
}

/// The groups of every row that are not zero: `groups[ends[k - 1]..ends[k]]`.
#[derive(Default)]
pub struct Busy { groups: Vec<u32>, ends: Vec<usize> }

impl Busy {
    fn find<E: Elem>(&mut self, p: &Packed<E>, rows: &[E], zero: impl Fn(&[E]) -> bool) {
        self.ends.clear();
        self.groups.resize(rows.len() / E::GROUP, 0);
        let mut n = 0;
        for x in rows.chunks_exact(p.stride()) {
            for (g, x) in x[..p.row()].chunks_exact(E::GROUP).enumerate() {
                self.groups[n] = g as u32;
                n += usize::from(!zero(x));
            }
            self.ends.push(n);
        }
    }
    fn rows(&self) -> impl Iterator<Item = &[u32]> {
        self.ends.iter().scan(0, |start, end| Some(&self.groups[std::mem::replace(start, *end)..*end]))
    }
}

fn check<E: Elem>(p: &Packed<E>, b: usize, first: usize, rows: &[[&[E]; STEPS]], steps: usize, bias: usize, out: usize) {
    assert!((1..=STEPS).contains(&steps) && first + rows.len() <= p.taps && rows.iter().all(|r| r[..steps].iter().all(|x| x.len() >= p.row())));
    assert!(b < p.width() / BLOCK && bias >= p.width() && out >= steps * p.width() && p.weights().len() >= p.block_len() * p.width() / BLOCK);
}

fn check_linear<E: Elem>(p: &Packed<E>, rows: &[E], out: &[f32]) {
    assert!(p.taps == 1 && rows.len() % p.stride() == 0 && out.len() >= rows.len() / p.stride() * p.width());
    assert!(p.bias.len() >= p.width() && p.weights().len() >= p.block_len() * p.width() / BLOCK);
}

impl Kernel for u8 {
    fn dense(isa: Isa, p: &Packed<u8>, b: usize, first: usize, rows: &[[&[u8]; STEPS]], steps: usize, bias: &[i32], out: &mut [u8]) {
        check(p, b, first, rows, steps, bias.len(), out.len());
        assert!(p.scale.len() >= p.width());
        match isa {
            // SAFETY: `check` proved the lengths that the kernels rely on; `Net::load_for` refuses an `Isa` that the
            // processor does not have.
            #[cfg(target_arch = "x86_64")]
            Isa::AvxVnni => unsafe { avx_vnni::dense(p, b, first, rows, steps, bias, out) },
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => unsafe { avx2::dense(p, b, first, rows, steps, bias, out) },
            #[cfg(target_arch = "aarch64")]
            Isa::NeonDot => unsafe { neon_dot::dense(p, b, first, rows, steps, bias, out) },
            #[cfg(target_arch = "aarch64")]
            Isa::NeonI8mm => unsafe { neon_i8mm::dense(p, b, first, rows, steps, bias, out) },
            _ => {
                for (k, out) in out.chunks_exact_mut(p.width()).take(steps).enumerate() {
                    let mut sum = [0i32; BLOCK];
                    for (tap, row) in rows.iter().enumerate() {
                        let w = &p.weights()[b * p.block_len() + (first + tap) * p.row() * BLOCK..][..p.row() * BLOCK];
                        for (x, w) in row[k].chunks_exact(4).zip(w.chunks_exact(BLOCK * 4)) { add_group(&mut sum, x, w); }
                    }
                    for (o, sum) in sum.iter().enumerate() {
                        let at = b * BLOCK + o;
                        out[at] = (rounded(sum.wrapping_add(bias[at]), p.scale[at], p.limits) * p.post).round_ties_even().clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }
    }

    fn linear(isa: Isa, p: &Packed<u8>, rows: &[u8], busy: &mut Busy, out: &mut [f32]) {
        check_linear(p, rows, out);
        assert!(p.scale.len() >= p.width());
        busy.find(p, rows, |x| x == [0; 4]);
        match isa {
            // SAFETY: as in `dense`, with `check_linear`; `Busy::find` gives one list per row with indexes below `p.groups()`.
            #[cfg(target_arch = "x86_64")]
            Isa::AvxVnni => unsafe { avx_vnni::linear(p, rows, busy, out) },
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => unsafe { avx2::linear(p, rows, busy, out) },
            #[cfg(target_arch = "aarch64")]
            Isa::NeonDot => unsafe { neon_dot::linear(p, rows, busy, out) },
            #[cfg(target_arch = "aarch64")]
            Isa::NeonI8mm => unsafe { neon_i8mm::linear(p, rows, busy, out) },
            _ => for ((row, busy), out) in rows.chunks_exact(p.stride()).zip(busy.rows()).zip(out.chunks_exact_mut(p.width())) {
                for (b, out) in out.chunks_exact_mut(BLOCK).enumerate() {
                    let w = &p.weights()[b * p.block_len()..][..p.block_len()];
                    let mut sum = [0i32; BLOCK];
                    for &g in busy { let g = g as usize; add_group(&mut sum, &row[g * 4..g * 4 + 4], &w[g * BLOCK * 4..][..BLOCK * 4]); }
                    for o in 0..BLOCK {
                        let at = b * BLOCK + o;
                        out[o] += rounded(sum[o].wrapping_add(p.bias[at]), p.scale[at], p.limits) * p.post;
                    }
                }
            },
        }
    }
}

#[inline(always)]
fn add_group(sum: &mut [i32; BLOCK], x: &[u8], w: &[i8]) {
    let x: [i32; 4] = std::array::from_fn(|i| i32::from(x[i]));
    for (s, w) in sum.iter_mut().zip(w.chunks_exact(4)) {
        *s += x[0] * i32::from(w[0]) + x[1] * i32::from(w[1]) + x[2] * i32::from(w[2]) + x[3] * i32::from(w[3]);
    }
}

#[inline(always)]
fn rounded(sum: i32, scale: f32, (lo, hi): (f32, f32)) -> f32 { (sum as f32 * scale).max(lo).min(hi).round_ties_even() }

impl Kernel for f32 {
    fn dense(isa: Isa, p: &Packed<f32>, b: usize, first: usize, rows: &[[&[f32]; STEPS]], steps: usize, bias: &[f32], out: &mut [f32]) {
        check(p, b, first, rows, steps, bias.len(), out.len());
        match isa {
            // SAFETY: as for u8.
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 | Isa::AvxVnni => unsafe { fp32::dense(p, b, first, rows, steps, bias, out) },
            #[cfg(target_arch = "aarch64")]
            Isa::NeonDot | Isa::NeonI8mm => unsafe { fp32::dense(p, b, first, rows, steps, bias, out) },
            _ => for (k, out) in out.chunks_exact_mut(p.width()).take(steps).enumerate() {
                let out = &mut out[b * BLOCK..][..BLOCK];
                out.copy_from_slice(&bias[b * BLOCK..][..BLOCK]);
                for (tap, row) in rows.iter().enumerate() {
                    let w = &p.weights()[b * p.block_len() + (first + tap) * p.row() * BLOCK..][..p.row() * BLOCK];
                    for (x, w) in row[k].iter().zip(w.chunks_exact(BLOCK)) { for (o, w) in out.iter_mut().zip(w) { *o = fused(*x, *w, *o); } }
                }
                for o in out { *o = o.max(0.0); }
            },
        }
    }

    fn linear(isa: Isa, p: &Packed<f32>, rows: &[f32], busy: &mut Busy, out: &mut [f32]) {
        check_linear(p, rows, out);
        busy.find(p, rows, |x| x[0] == 0.0);
        match isa {
            // SAFETY: as for u8.
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 | Isa::AvxVnni => unsafe { fp32::linear(p, rows, busy, out) },
            #[cfg(target_arch = "aarch64")]
            Isa::NeonDot | Isa::NeonI8mm => unsafe { fp32::linear(p, rows, busy, out) },
            _ => for ((row, busy), out) in rows.chunks_exact(p.stride()).zip(busy.rows()).zip(out.chunks_exact_mut(p.width())) {
                for (b, out) in out.chunks_exact_mut(BLOCK).enumerate() {
                    let w = &p.weights()[b * p.block_len()..][..p.block_len()];
                    let mut sum = [0f32; BLOCK];
                    sum.copy_from_slice(&p.bias[b * BLOCK..][..BLOCK]);
                    for &i in busy { let i = i as usize; for (s, w) in sum.iter_mut().zip(&w[i * BLOCK..][..BLOCK]) { *s = fused(row[i], *w, *s); } }
                    for (o, s) in out.iter_mut().zip(sum) { *o += s; }
                }
            },
        }
    }
}

/// x * w + sum, with one rounding where that is one instruction.
#[inline(always)]
fn fused(x: f32, w: f32, sum: f32) -> f32 { if cfg!(any(target_arch = "aarch64", target_feature = "fma")) { x.mul_add(w, sum) } else { sum + x * w } }

/// x / scale -> u8, as QuantizeLinear of ONNX Runtime: divide, limit, round to even, add the zero point.
pub fn quantize(isa: Isa, x: &[f32], scale: f32, zero: u8, out: &mut [u8]) {
    #[inline(always)]
    fn go(x: &[f32], scale: f32, zero: u8, out: &mut [u8]) {
        let (lo, hi) = (-f32::from(zero), 255.0 - f32::from(zero));
        for (o, x) in out.iter_mut().zip(x) { *o = ((x / scale).max(lo).min(hi).round_ties_even() as i32 + i32::from(zero)) as u8; }
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn avx2(x: &[f32], scale: f32, zero: u8, out: &mut [u8]) { go(x, scale, zero, out) }
    match isa {
        // SAFETY: `Isa` says that the processor has AVX2.
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 | Isa::AvxVnni => unsafe { avx2(x, scale, zero, out) },
        _ => go(x, scale, zero, out),
    }
}

/// The inner loop of `dense` for 4 steps, one tap: `$sum[step][register] += x[step][group] * w[group]`.
/// In assembler because the compiler keeps one of the 12 sums in memory, which makes the loop twice as slow.
#[cfg(target_arch = "x86_64")]
macro_rules! four_steps { ($multiply:literal, $sum:ident, $x:ident, $w:ident, $groups:ident) => {
    std::arch::asm!(
        "2:",
        "vmovups ymm12, [{w}]", "vmovups ymm13, [{w} + 32]", "vmovups ymm14, [{w} + 64]",
        "vbroadcastss ymm15, [{a} + {g} * 4]",
        concat!($multiply, " ymm0, ymm15, ymm12"), concat!($multiply, " ymm1, ymm15, ymm13"), concat!($multiply, " ymm2, ymm15, ymm14"),
        "vbroadcastss ymm15, [{b} + {g} * 4]",
        concat!($multiply, " ymm3, ymm15, ymm12"), concat!($multiply, " ymm4, ymm15, ymm13"), concat!($multiply, " ymm5, ymm15, ymm14"),
        "vbroadcastss ymm15, [{c} + {g} * 4]",
        concat!($multiply, " ymm6, ymm15, ymm12"), concat!($multiply, " ymm7, ymm15, ymm13"), concat!($multiply, " ymm8, ymm15, ymm14"),
        "vbroadcastss ymm15, [{d} + {g} * 4]",
        concat!($multiply, " ymm9, ymm15, ymm12"), concat!($multiply, " ymm10, ymm15, ymm13"), concat!($multiply, " ymm11, ymm15, ymm14"),
        "add {w}, 96", "inc {g}", "cmp {g}, {n}", "jne 2b",
        w = inout(reg) $w, g = inout(reg) 0usize => _, n = in(reg) $groups,
        a = in(reg) $x[0], b = in(reg) $x[1], c = in(reg) $x[2], d = in(reg) $x[3],
        inout("ymm0") $sum[0][0], inout("ymm1") $sum[0][1], inout("ymm2") $sum[0][2],
        inout("ymm3") $sum[1][0], inout("ymm4") $sum[1][1], inout("ymm5") $sum[1][2],
        inout("ymm6") $sum[2][0], inout("ymm7") $sum[2][1], inout("ymm8") $sum[2][2],
        inout("ymm9") $sum[3][0], inout("ymm10") $sum[3][1], inout("ymm11") $sum[3][2],
        out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
        options(nostack, readonly),
    )
} }

/// The registers of AVX2, 3 per block.
#[cfg(target_arch = "x86_64")]
mod simd {
    use std::arch::x86_64::*;
    pub type Int = __m256i;
    pub type Float = __m256;
    pub const LANES: usize = 8;
    macro_rules! operations { ($($item:item)*) => { $(#[inline] #[target_feature(enable = "avx2")] $item)* } }
    operations! {
        pub fn zero() -> Int { _mm256_setzero_si256() }
        pub fn all_int(v: i32) -> Int { _mm256_set1_epi32(v) }
        pub fn all(v: f32) -> Float { _mm256_set1_ps(v) }
        // SAFETY of the loads and stores: the caller has a pointer to LANES numbers (`group`: 4 bytes, `store_bytes`: BLOCK bytes)
        pub unsafe fn load_int<T>(p: *const T) -> Int { _mm256_loadu_si256(p.cast()) }
        pub unsafe fn load(p: *const f32) -> Float { _mm256_loadu_ps(p) }
        pub unsafe fn store(p: *mut f32, v: Float) { _mm256_storeu_ps(p, v) }
        pub unsafe fn group(p: *const u8) -> Int { _mm256_set1_epi32(p.cast::<i32>().read_unaligned()) }
        pub fn add_int(a: Int, b: Int) -> Int { _mm256_add_epi32(a, b) }
        pub fn add(a: Float, b: Float) -> Float { _mm256_add_ps(a, b) }
        pub fn mul(a: Float, b: Float) -> Float { _mm256_mul_ps(a, b) }
        pub fn relu(a: Float) -> Float { _mm256_max_ps(a, _mm256_setzero_ps()) }
        /// Sums -> rounded and limited floats (still without the zero point).
        pub fn rounded(sum: Int, scale: Float, lo: Float, hi: Float) -> Float {
            let v = _mm256_mul_ps(_mm256_cvtepi32_ps(sum), scale);
            _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_min_ps(_mm256_max_ps(v, lo), hi))
        }
        /// Rounds and writes one block as u8.
        pub unsafe fn store_bytes(o: *mut u8, v: [Float; 3]) {
            let q = [_mm256_cvtps_epi32(v[0]), _mm256_cvtps_epi32(v[1]), _mm256_cvtps_epi32(v[2])];
            let bytes = _mm256_packus_epi16(_mm256_packs_epi32(q[0], q[1]), _mm256_packs_epi32(q[2], q[2]));
            let bytes = _mm256_permutevar8x32_epi32(bytes, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
            _mm_storeu_si128(o.cast(), _mm256_castsi256_si128(bytes));
            _mm_storel_epi64(o.add(16).cast(), _mm256_extracti128_si256::<1>(bytes));
        }
    }
    /// a * b + sum
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub fn fused(a: Float, b: Float, sum: Float) -> Float { _mm256_fmadd_ps(a, b, sum) }
}

/// The registers of NEON, 6 per block.
#[cfg(any(target_arch = "aarch64", all(test, target_arch = "x86_64")))]
#[path = "neon.rs"]
mod neon;

/// One copy of the INT8 kernels per way to add 4 products: `$dot(sum, input bytes, weight bytes)`. `$flipped`: the
/// weights went through `Packed::flip`. `$four`: sum[step][register] += x[step][group] * w[group] for 4 steps; returns
/// the weights behind these.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! int8_kernels { ($name:ident, $simd:ident, $features:literal, $flipped:literal, $dot:item, $four:item) => {
    mod $name {
        use super::{$simd::*, Busy, Packed, BLOCK, STEPS};
        const REGS: usize = BLOCK / LANES;

        #[inline]
        #[target_feature(enable = $features)]
        $dot

        #[inline]
        #[target_feature(enable = $features)]
        $four

        /// What flipped weights added too much to every sum over these inputs.
        fn excess(x: &[u8]) -> i32 { if $flipped { x.iter().map(|x| i32::from(*x)).sum::<i32>().wrapping_mul(-128) } else { 0 } }

        // SAFETY (both functions and their inner parts): the caller checked the features and, with `super::check`, that
        // the rows, the weights, `bias`, `scale` and `out` are as long as `Packed` says.
        #[target_feature(enable = $features)]
        pub unsafe fn dense(p: &Packed<u8>, b: usize, first: usize, rows: &[[&[u8]; STEPS]], steps: usize, bias: &[i32], out: &mut [u8]) {
            match steps {
                4 => block::<4>(p, first, rows, b, bias, out),
                3 => block::<3>(p, first, rows, b, bias, out),
                2 => block::<2>(p, first, rows, b, bias, out),
                _ => block::<1>(p, first, rows, b, bias, out),
            }
        }

        #[inline]
        #[target_feature(enable = $features)]
        unsafe fn block<const N: usize>(p: &Packed<u8>, first: usize, rows: &[[&[u8]; STEPS]], b: usize, bias: &[i32], out: &mut [u8]) {
            let mut sum = [[zero(); REGS]; N];
            let mut w = p.weights().as_ptr().add(b * p.block_len() + first * p.row() * BLOCK);
            for tap in rows {
                let x: [*const u8; N] = std::array::from_fn(|k| tap[k].as_ptr());
                if N == 4 {
                    w = four(&mut *sum.as_mut_ptr().cast(), &*x.as_ptr().cast(), w, p.groups());
                    continue;
                }
                for g in 0..p.groups() {
                    for k in 0..N {
                        let v = group(x[k].add(g * 4));
                        for c in 0..REGS { sum[k][c] = dot(sum[k][c], v, load_int(w.add(c * LANES * 4))); }
                    }
                    w = w.add(BLOCK * 4);
                }
            }
            let (lo, hi, post) = (all(p.limits.0), all(p.limits.1), all(p.post));
            for k in 0..N {
                let excess = all_int(rows.iter().fold(0, |s, tap| s.wrapping_add(excess(&tap[k][..p.row()]))));
                let mut v = [post; REGS];
                for c in 0..REGS {
                    let at = b * BLOCK + c * LANES;
                    let mut s = add_int(sum[k][c], load_int(bias.as_ptr().add(at)));
                    if $flipped { s = add_int(s, excess); }
                    v[c] = mul(rounded(s, load(p.scale.as_ptr().add(at)), lo, hi), post);
                }
                store_bytes(out.as_mut_ptr().add(k * p.width() + b * BLOCK), v);
            }
        }

        #[target_feature(enable = $features)]
        pub unsafe fn linear(p: &Packed<u8>, rows: &[u8], busy: &Busy, out: &mut [f32]) {
            let blocks = p.width() / BLOCK;
            let mut b = 0;
            while b < blocks {
                match blocks - b {
                    1 => part::<1>(p, rows, busy, b, out),
                    2 => part::<2>(p, rows, busy, b, out),
                    3 => part::<3>(p, rows, busy, b, out),
                    _ => part::<4>(p, rows, busy, b, out),
                }
                b += 4;
            }
        }

        #[inline]
        #[target_feature(enable = $features)]
        unsafe fn part<const N: usize>(p: &Packed<u8>, rows: &[u8], busy: &Busy, b: usize, out: &mut [f32]) {
            let w: [*const i8; N] = std::array::from_fn(|n| p.weights().as_ptr().add((b + n) * p.block_len()));
            let (lo, hi, post) = (all(p.limits.0), all(p.limits.1), all(p.post));
            for ((row, busy), out) in rows.chunks_exact(p.stride()).zip(busy.rows()).zip(out.chunks_exact_mut(p.width())) {
                let mut sum = [[zero(); REGS]; N];
                for &g in busy {
                    let g = g as usize;
                    let v = group(row.as_ptr().add(g * 4));
                    for n in 0..N {
                        for c in 0..REGS { sum[n][c] = dot(sum[n][c], v, load_int(w[n].add(g * BLOCK * 4 + c * LANES * 4))); }
                    }
                }
                let excess = all_int(excess(&row[..p.row()]));
                for n in 0..N {
                    for c in 0..REGS {
                        let at = (b + n) * BLOCK + c * LANES;
                        let mut s = add_int(sum[n][c], load_int(p.bias.as_ptr().add(at)));
                        if $flipped { s = add_int(s, excess); }
                        let o = out.as_mut_ptr().add(at);
                        store(o, add(load(o), mul(rounded(s, load(p.scale.as_ptr().add(at)), lo, hi), post)));
                    }
                }
            }
        }
    }
} }

#[cfg(target_arch = "x86_64")]
int8_kernels!(avx_vnni, simd, "avx2,avxvnni", false, fn dot(sum: Int, x: Int, w: Int) -> Int {
    std::arch::x86_64::_mm256_dpbusd_avx_epi32(sum, x, w)
}, unsafe fn four(sum: &mut [[Int; REGS]; 4], x: &[*const u8; 4], mut w: *const i8, groups: usize) -> *const i8 {
    four_steps!("{{vex}} vpdpbusd", sum, x, w, groups);
    w
});

#[cfg(target_arch = "x86_64")]
int8_kernels!(avx2, simd, "avx2", false, fn dot(sum: Int, x: Int, w: Int) -> Int {
    use std::arch::x86_64::*;
    let (low, ones) = (_mm256_set1_epi16(0xff), _mm256_set1_epi16(1));
    let even = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(low, x), w), ones);
    let odd = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_andnot_si256(low, x), w), ones);
    _mm256_add_epi32(sum, _mm256_add_epi32(even, odd))
}, unsafe fn four(sum: &mut [[Int; REGS]; 4], x: &[*const u8; 4], w: *const i8, groups: usize) -> *const i8 {
    for two in [0, 2] { // more sums do not fit into the registers next to the parts of `dot`
        for g in 0..groups {
            for k in two..two + 2 {
                let v = group(x[k].add(g * 4));
                for c in 0..REGS { sum[k][c] = dot(sum[k][c], v, load_int(w.add(g * BLOCK * 4 + c * LANES * 4))); }
            }
        }
    }
    w.add(groups * BLOCK * 4)
});

/// All sums stay in registers: 24 of the 32, next to 4 inputs and 1 weight.
#[cfg(any(target_arch = "aarch64", all(test, target_arch = "x86_64")))]
macro_rules! neon_kernels { ($name:ident, $features:literal, $flipped:literal, $dot:item) => {
    int8_kernels!($name, neon, $features, $flipped, $dot, unsafe fn four(sum: &mut [[Int; REGS]; 4], x: &[*const u8; 4], w: *const i8, groups: usize) -> *const i8 {
        let mut s = *sum;
        for g in 0..groups {
            let v = [group(x[0].add(g * 4)), group(x[1].add(g * 4)), group(x[2].add(g * 4)), group(x[3].add(g * 4))];
            for c in 0..REGS {
                let w = load_int(w.add(g * BLOCK * 4 + c * LANES * 4));
                for k in 0..4 { s[k][c] = dot(s[k][c], v[k], w); }
            }
        }
        *sum = s;
        w.add(groups * BLOCK * 4)
    });
} }

#[cfg(target_arch = "aarch64")]
neon_kernels!(neon_dot, "neon,dotprod", true, fn dot(sum: Int, x: Int, w: Int) -> Int { dot_unsigned(sum, x, w) });

#[cfg(target_arch = "aarch64")]
neon_kernels!(neon_i8mm, "neon,i8mm", false, fn dot(mut sum: Int, x: Int, w: Int) -> Int {
    // SAFETY: only registers; in assembler until `vusdotq_s32` is stable.
    unsafe { std::arch::asm!("usdot {s:v}.4s, {x:v}.16b, {w:v}.16b", s = inout(vreg) sum, x = in(vreg) x, w = in(vreg) w, options(pure, nomem, nostack, preserves_flags)); }
    sum
});

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! fp32_kernels { ($name:ident, $simd:ident, $features:literal, $four:item) => {
    mod $name {
        use super::{$simd::*, Busy, Packed, BLOCK, STEPS};
        const REGS: usize = BLOCK / LANES;

        #[inline]
        #[target_feature(enable = $features)]
        $four

        // SAFETY: as for the INT8 kernels.
        #[target_feature(enable = $features)]
        pub unsafe fn dense(p: &Packed<f32>, b: usize, first: usize, rows: &[[&[f32]; STEPS]], steps: usize, bias: &[f32], out: &mut [f32]) {
            match steps {
                4 => block::<4>(p, first, rows, b, bias, out),
                3 => block::<3>(p, first, rows, b, bias, out),
                2 => block::<2>(p, first, rows, b, bias, out),
                _ => block::<1>(p, first, rows, b, bias, out),
            }
        }

        #[inline]
        #[target_feature(enable = $features)]
        unsafe fn block<const N: usize>(p: &Packed<f32>, first: usize, rows: &[[&[f32]; STEPS]], b: usize, bias: &[f32], out: &mut [f32]) {
            let mut row = [all(0.0); REGS];
            for c in 0..REGS { row[c] = load(bias.as_ptr().add(b * BLOCK + c * LANES)); }
            let mut sum = [row; N];
            let mut w = p.weights().as_ptr().add(b * p.block_len() + first * p.row() * BLOCK);
            for tap in rows {
                let x: [*const f32; N] = std::array::from_fn(|k| tap[k].as_ptr());
                if N == 4 {
                    w = four(&mut *sum.as_mut_ptr().cast(), &*x.as_ptr().cast(), w, p.inputs);
                    continue;
                }
                for i in 0..p.inputs {
                    for k in 0..N {
                        let v = all(*x[k].add(i));
                        for c in 0..REGS { sum[k][c] = fused(v, load(w.add(c * LANES)), sum[k][c]); }
                    }
                    w = w.add(BLOCK);
                }
            }
            for k in 0..N {
                for c in 0..REGS { store(out.as_mut_ptr().add(k * p.width() + b * BLOCK + c * LANES), relu(sum[k][c])); }
            }
        }

        #[target_feature(enable = $features)]
        pub unsafe fn linear(p: &Packed<f32>, rows: &[f32], busy: &Busy, out: &mut [f32]) {
            let blocks = p.width() / BLOCK;
            let mut b = 0;
            while b < blocks {
                match blocks - b {
                    1 => part::<1>(p, rows, busy, b, out),
                    2 => part::<2>(p, rows, busy, b, out),
                    3 => part::<3>(p, rows, busy, b, out),
                    _ => part::<4>(p, rows, busy, b, out),
                }
                b += 4;
            }
        }

        #[inline]
        #[target_feature(enable = $features)]
        unsafe fn part<const N: usize>(p: &Packed<f32>, rows: &[f32], busy: &Busy, b: usize, out: &mut [f32]) {
            let w: [*const f32; N] = std::array::from_fn(|n| p.weights().as_ptr().add((b + n) * p.block_len()));
            for ((row, busy), out) in rows.chunks_exact(p.stride()).zip(busy.rows()).zip(out.chunks_exact_mut(p.width())) {
                let mut sum = [[all(0.0); REGS]; N];
                for n in 0..N {
                    for c in 0..REGS { sum[n][c] = load(p.bias.as_ptr().add((b + n) * BLOCK + c * LANES)); }
                }
                for &i in busy {
                    let v = all(*row.as_ptr().add(i as usize));
                    for n in 0..N {
                        for c in 0..REGS { sum[n][c] = fused(v, load(w[n].add(i as usize * BLOCK + c * LANES)), sum[n][c]); }
                    }
                }
                for n in 0..N {
                    for c in 0..REGS {
                        let o = out.as_mut_ptr().add((b + n) * BLOCK + c * LANES);
                        store(o, add(load(o), sum[n][c]));
                    }
                }
            }
        }
    }
} }

#[cfg(any(target_arch = "aarch64", all(test, target_arch = "x86_64")))]
macro_rules! neon_fp32 { ($name:ident, $features:literal) => {
    fp32_kernels!($name, neon, $features, unsafe fn four(sum: &mut [[Float; REGS]; 4], x: &[*const f32; 4], w: *const f32, inputs: usize) -> *const f32 {
        let mut s = *sum;
        for i in 0..inputs {
            let v = [all(*x[0].add(i)), all(*x[1].add(i)), all(*x[2].add(i)), all(*x[3].add(i))];
            for c in 0..REGS {
                let w = load(w.add(i * BLOCK + c * LANES));
                for k in 0..4 { s[k][c] = fused(v[k], w, s[k][c]); }
            }
        }
        *sum = s;
        w.add(inputs * BLOCK)
    });
} }

#[cfg(target_arch = "x86_64")]
fp32_kernels!(fp32, simd, "avx2,fma", unsafe fn four(sum: &mut [[Float; REGS]; 4], x: &[*const f32; 4], mut w: *const f32, inputs: usize) -> *const f32 {
    four_steps!("vfmadd231ps", sum, x, w, inputs);
    w
});
#[cfg(target_arch = "aarch64")]
neon_fp32!(fp32, "neon");

// The NEON kernels on x86-64, with `tests::arm` in place of the instructions: checks all of them but the assembler of
// `usdot`. Real ARM processors: example `kernels`.
#[cfg(all(test, target_arch = "x86_64"))]
neon_kernels!(neon_dot, "sse2", true, fn dot(sum: Int, x: Int, w: Int) -> Int { dot_unsigned(sum, x, w) });
#[cfg(all(test, target_arch = "x86_64"))]
neon_kernels!(neon_i8mm, "sse2", false, fn dot(sum: Int, x: Int, w: Int) -> Int {
    std::array::from_fn(|i| sum[i] + (0..4).map(|k| i32::from(x[i].to_le_bytes()[k]) * i32::from(w[i].to_le_bytes()[k] as i8)).sum::<i32>())
});
#[cfg(all(test, target_arch = "x86_64"))]
neon_fp32!(neon_fp32, "sse2");

#[cfg(test)]
mod tests {
    use super::*;

    /// The instructions of ARM that neon.rs uses.
    #[cfg(not(target_arch = "aarch64"))]
    #[allow(non_camel_case_types)]
    pub mod arm {
        use std::array::from_fn;
        pub type int32x4_t = [i32; 4];
        pub type float32x4_t = [f32; 4];
        pub fn vdupq_n_s32(v: i32) -> [i32; 4] { [v; 4] }
        pub fn vdupq_n_f32(v: f32) -> [f32; 4] { [v; 4] }
        pub unsafe fn vld1q_u8(p: *const u8) -> [u8; 16] { p.cast::<[u8; 16]>().read_unaligned() }
        pub unsafe fn vld1q_f32(p: *const f32) -> [f32; 4] { p.cast::<[f32; 4]>().read_unaligned() }
        pub unsafe fn vst1q_f32(p: *mut f32, v: [f32; 4]) { p.cast::<[f32; 4]>().write_unaligned(v) }
        pub unsafe fn vst1_u8(p: *mut u8, v: [u8; 8]) { p.cast::<[u8; 8]>().write_unaligned(v) }
        pub fn vreinterpretq_s32_u8(v: [u8; 16]) -> [i32; 4] { from_fn(|i| i32::from_le_bytes([v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]])) }
        pub fn udot(s: [i32; 4], x: [i32; 4], w: [i32; 4]) -> [i32; 4] {
            from_fn(|i| (0..4).fold(s[i], |s, k| s.wrapping_add(i32::from(x[i].to_le_bytes()[k]) * i32::from(w[i].to_le_bytes()[k]))))
        }
        pub fn vaddq_s32(a: [i32; 4], b: [i32; 4]) -> [i32; 4] { from_fn(|i| a[i].wrapping_add(b[i])) }
        pub fn vaddq_f32(a: [f32; 4], b: [f32; 4]) -> [f32; 4] { from_fn(|i| a[i] + b[i]) }
        pub fn vmulq_f32(a: [f32; 4], b: [f32; 4]) -> [f32; 4] { from_fn(|i| a[i] * b[i]) }
        pub fn vmaxq_f32(a: [f32; 4], b: [f32; 4]) -> [f32; 4] { from_fn(|i| a[i].max(b[i])) }
        pub fn vminq_f32(a: [f32; 4], b: [f32; 4]) -> [f32; 4] { from_fn(|i| a[i].min(b[i])) }
        pub fn vfmaq_f32(s: [f32; 4], a: [f32; 4], b: [f32; 4]) -> [f32; 4] { from_fn(|i| a[i].mul_add(b[i], s[i])) }
        pub fn vrndnq_f32(a: [f32; 4]) -> [f32; 4] { a.map(f32::round_ties_even) }
        pub fn vcvtq_f32_s32(a: [i32; 4]) -> [f32; 4] { a.map(|x| x as f32) }
        pub fn vcvtnq_s32_f32(a: [f32; 4]) -> [i32; 4] { a.map(|x| x.round_ties_even() as i32) }
        pub fn vqmovn_s32(a: [i32; 4]) -> [i16; 4] { a.map(|x| x.clamp(-32768, 32767) as i16) }
        pub fn vcombine_s16(a: [i16; 4], b: [i16; 4]) -> [i16; 8] { from_fn(|i| if i < 4 { a[i] } else { b[i - 4] }) }
        pub fn vqmovun_s16(a: [i16; 8]) -> [u8; 8] { a.map(|x| x.clamp(0, 255) as u8) }
    }

    /// xorshift
    struct Random(u64);
    impl Random {
        fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 }
        fn unit(&mut self) -> f32 { (self.next() % 20001) as f32 / 10000.0 - 1.0 }
        /// Often an end of the range, often zero.
        fn byte(&mut self) -> u8 { match self.next() % 8 { 0 => 255, 1 => 128, 2 => 127, 3 | 4 => 0, _ => self.next() as u8 } }
    }

    fn layer<E: Elem>(r: &mut Random, weight: impl Fn(&mut Random) -> E::Weight, bias: impl Fn(&mut Random) -> E::Sum, linear: bool) -> Packed<E> {
        let (inputs, outputs, taps) = (1 + r.next() as usize % 70, 1 + r.next() as usize % 200, if linear { 1 } else { 3 });
        let all: Vec<E::Weight> = (0..inputs * outputs * taps).map(|_| weight(r)).collect();
        let mut p = Packed::new(inputs, outputs, taps, |o, k, i| all[(o * taps + k) * inputs + i]);
        p.bias = (0..p.width()).map(|_| bias(r)).collect();
        p.scale = (0..p.width()).map(|_| 0.001 + r.unit().abs() / 100.0).collect();
        (p.limits, p.post) = ((0.0, 200.0), 1.3);
        p
    }

    type Dense<'a, E> = dyn Fn(&Packed<E>, usize, usize, &[[&[E]; STEPS]], usize, &mut [E]) + 'a;
    fn dense<E: Elem>(p: &Packed<E>, x: &[E], first: usize, steps: usize, f: &Dense<E>) -> Vec<E> {
        let rows: Vec<[&[E]; STEPS]> = (first..3).map(|k| std::array::from_fn(|s| &x[(k * STEPS + s) * p.stride()..][..p.stride()])).collect();
        let mut out = vec![E::default(); steps * p.width()];
        for b in 0..p.width() / BLOCK { f(p, b, first, &rows, steps, &mut out); }
        out
    }

    #[test]
    fn every_path_gives_the_same_int8_numbers() {
        let mut r = Random(88172645463325252);
        for round in 0..200 {
            let p = layer::<u8>(&mut r, |r| r.byte() as i8, |r| r.next() as i32 >> 12, round % 2 == 1);
            let mut flipped = layer::<u8>(&mut Random(1), |_| 0, |_| 0, true);
            (flipped.inputs, flipped.outputs, flipped.taps, flipped.start) = (p.inputs, p.outputs, p.taps, p.start);
            (flipped.w, flipped.bias, flipped.scale, flipped.limits, flipped.post) = (p.w.clone(), p.bias.clone(), p.scale.clone(), p.limits, p.post);
            flipped.flip();
            let x: Vec<u8> = (0..12 * p.stride()).map(|_| r.byte()).collect();
            let isas = Isa::ALL.into_iter().filter(|i| i.available()).map(|i| (i, if i == Isa::NeonDot { &flipped } else { &p }));
            if round % 2 == 0 {
                let (first, steps) = (r.next() as usize % 3, 1 + r.next() as usize % 4);
                let want = dense(&p, &x, first, steps, &|p, b, f, x, n, o| u8::dense(Isa::Portable, p, b, f, x, n, &p.bias, o));
                for (isa, p) in isas { assert_eq!(want, dense(p, &x, first, steps, &move |p, b, f, x, n, o| u8::dense(isa, p, b, f, x, n, &p.bias, o)), "{isa:?}"); }
                #[cfg(not(target_arch = "aarch64"))]
                unsafe { // SAFETY: the lengths are those of `Packed`
                    assert_eq!(want, dense(&flipped, &x, first, steps, &|p, b, f, x, n, o| neon_dot::dense(p, b, f, x, n, &p.bias, o)));
                    assert_eq!(want, dense(&p, &x, first, steps, &|p, b, f, x, n, o| neon_i8mm::dense(p, b, f, x, n, &p.bias, o)));
                }
            } else {
                let (mut want, mut busy) = (vec![0.5f32; 12 * p.width()], Busy::default());
                u8::linear(Isa::Portable, &p, &x, &mut busy, &mut want);
                for (isa, p) in isas {
                    let mut got = vec![0.5f32; want.len()];
                    u8::linear(isa, p, &x, &mut busy, &mut got);
                    assert_eq!(want, got, "{isa:?}");
                }
                #[cfg(not(target_arch = "aarch64"))]
                unsafe { // SAFETY: as above
                    let mut got = [vec![0.5f32; want.len()], vec![0.5f32; want.len()]];
                    neon_dot::linear(&flipped, &x, &busy, &mut got[0]);
                    neon_i8mm::linear(&p, &x, &busy, &mut got[1]);
                    assert!(want == got[0] && want == got[1]);
                }
            }
        }
    }

    #[test]
    fn every_path_gives_the_same_fp32_numbers() {
        let mut r = Random(362436069);
        for _ in 0..60 {
            let (p, q) = (layer::<f32>(&mut r, Random::unit, Random::unit, false), layer::<f32>(&mut r, Random::unit, Random::unit, true));
            let x: Vec<f32> = (0..12 * p.stride()).map(|_| r.unit().max(0.0)).collect();
            let y: Vec<f32> = (0..5 * q.stride()).map(|_| r.unit().max(0.0)).collect();
            let (first, steps) = (r.next() as usize % 3, 1 + r.next() as usize % 4);
            let mut all = vec![];
            for isa in Isa::ALL.into_iter().filter(|i| i.available()) {
                let mut out = dense(&p, &x, first, steps, &move |p, b, f, x, n, o| f32::dense(isa, p, b, f, x, n, &p.bias, o));
                let at = out.len();
                out.resize(at + 5 * q.width(), 0.5);
                f32::linear(isa, &q, &y, &mut Busy::default(), &mut out[at..]);
                all.push(out);
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let mut busy = Busy::default();
                busy.find(&q, &y, |x| x[0] == 0.0);
                // SAFETY: the lengths are those of `Packed`
                let mut out = dense(&p, &x, first, steps, &|p, b, f, x, n, o| unsafe { neon_fp32::dense(p, b, f, x, n, &p.bias, o) });
                let at = out.len();
                out.resize(at + 5 * q.width(), 0.5);
                unsafe { neon_fp32::linear(&q, &y, &busy, &mut out[at..]) };
                all.push(out);
            }
            // fused paths are equal; the portable one is only near where it has no fused multiply
            assert!(all[0].iter().zip(&all[all.len() - 1]).all(|(a, b)| (a - b).abs() < 1e-4));
            assert!(all[1..].windows(2).all(|w| w[0] == w[1]));
        }
    }
}
