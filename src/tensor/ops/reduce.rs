//! Reductions along a single axis.
//!
//! Every reduction views the tensor as `[outer, axis, inner]` and assigns one unit
//! per `(outer, inner)` pair. That is simple, correct for any axis, and good enough
//! while the axis is short (state dims, head dims, chunk lengths). Full-tensor
//! reductions iterate the same kernel in a tree so no single unit walks the whole
//! buffer.
//!
//! # Vectorisation
//!
//! Which axis is being reduced decides how a unit can use a vector register:
//!
//! * `inner > 1` — neighbouring lanes are independent reductions over the same
//!   `axis`, so a unit can own `line` of them at once and keep a vector
//!   accumulator. This is the "reduce a middle axis" case.
//! * `inner == 1` — the reduced axis is the contiguous one. A unit strides it
//!   `line` elements at a time into a vector accumulator and folds the lanes
//!   together at the end. This is the case softmax and RMS norm hit.
//!
//! Anything that divides evenly falls into one of the two; everything else runs the
//! scalar kernel, which is what all three compile to at a width of `1`. The second
//! case reassociates the sum — lane `j` accumulates every `j`-th element and the
//! lanes are folded at the end — so a wide `sum_dim` can differ from a narrow one in
//! the last bits.

use cubecl_runtime::runtime::Runtime;
use cubecl::prelude::*;

use crate::backend::{FloatElem, launch_1d, line_size_for};
use crate::error::{Error, Result};
use crate::tensor::base::Tensor;
use crate::tensor::shape::Shape;

/// Output elements below which a reduction is not wide enough to fill a GPU.
///
/// One unit per output element is the right shape when there are plenty of them, and
/// the wrong one when there are not: a gradient reduced down to a `[64]` gain vector
/// runs sixteen lanes over the whole device no matter how many elements it reads.
const MIN_OUTPUTS: usize = 8 * 1024;

/// Outputs at or above this run one unit each (K9).
///
/// Measured with `bench/reduce.sh` on the CPU runtime (release; µs/call for
/// 200 calls): `[3840, 128]` axis 1 — the batch-32 form of the entity model's
/// `[15360, 128]` reduction — costs 127 µs in 3 launches split and 93 µs in 1
/// launch single-pass; the other model shapes (`[15360, 128]`, `[128, 120,
/// 128]`, `[7680, 101]`) are single-pass either way and agree to the printed
/// digit. Below this threshold the device still idles enough to be worth a
/// second pass. Re-measure on a discrete GPU before moving this: the split
/// exists for weekday-wide devices, and the CPU runtime favours single-pass
/// everywhere (even `[2048, 1024]`: 153 µs single vs 173 µs split).
const SINGLE_PASS_OUTPUTS: usize = 4096;

/// Loads a reducing unit keeps in flight along the axis.
const UNROLL: usize = 8;

/// Axes this long or shorter are walked by one unit (K9).
///
/// Same measurement: axes ≤ 512 never split now (the `[3840, 128]` case
/// above). Longer axes with few outputs — the RMS-norm gain gradient,
/// `[32768, 64]` summed over the rows — still split, as does the `[2048,
/// 1024]` probe (2 launches either way under the new rule).
const SINGLE_PASS_AXIS: usize = 512;

/// Elements one lane should still walk after a split, so the second pass and the
/// extra launch are worth paying for.
const MIN_STEPS: usize = 32;

/// How many partials to split a reduction of `axis_len` into when it only produces
/// `outputs` of them, or `None` when one pass is already wide enough.
///
/// The factor has to divide `axis_len` exactly — the split is a reshape, and a
/// remainder would need a padded tail — so it is taken as a power of two, which is
/// what every axis this crate reduces happens to be.
fn split_factor(outputs: usize, axis_len: usize) -> Option<usize> {
    if outputs == 0 || outputs >= SINGLE_PASS_OUTPUTS || axis_len <= SINGLE_PASS_AXIS {
        return None;
    }
    if split_override() == Some(false) {
        return None;
    }
    let want = SINGLE_PASS_OUTPUTS.div_ceil(outputs);
    let mut groups = 1;
    while groups * 2 <= want
        && axis_len.is_multiple_of(groups * 2)
        && axis_len / (groups * 2) >= MIN_STEPS
    {
        groups *= 2;
    }
    (groups > 1).then_some(groups)
}

/// Legacy split decision (pre-K9): split when `outputs < 8192` and
/// `axis_len >= 64`. Kept for `bench/reduce.sh` A/B measurements
/// (`MAMBA3_REDUCE_SPLIT=1` forces it); the default is [`split_factor`].
fn split_factor_legacy(outputs: usize, axis_len: usize) -> Option<usize> {
    if outputs == 0 || outputs >= MIN_OUTPUTS || axis_len < 2 * MIN_STEPS {
        return None;
    }
    let want = MIN_OUTPUTS.div_ceil(outputs);
    let mut groups = 1;
    while groups * 2 <= want
        && axis_len.is_multiple_of(groups * 2)
        && axis_len / (groups * 2) >= MIN_STEPS
    {
        groups *= 2;
    }
    (groups > 1).then_some(groups)
}

/// `MAMBA3_REDUCE_SPLIT` override, read once: `0` never splits, `1` uses the
/// legacy decision, unset uses [`split_factor`].
fn split_override() -> Option<bool> {
    static OVERRIDE: core::sync::atomic::AtomicI8 = core::sync::atomic::AtomicI8::new(2);
    use core::sync::atomic::Ordering;
    match OVERRIDE.load(Ordering::Relaxed) {
        2 => {
            let flag = match std::env::var("MAMBA3_REDUCE_SPLIT").as_deref() {
                Ok("0") => Some(false),
                Ok("1") => Some(true),
                _ => None,
            };
            OVERRIDE.store(flag.map_or(-1, |b| b as i8), Ordering::Relaxed);
            flag
        }
        -1 => None,
        flag => Some(flag == 1),
    }
}

/// Whether the legacy split decision is forced for measurement.
fn legacy_split_forced() -> bool {
    split_override() == Some(true)
}

/// Every kernel seeds its accumulator with the first element of the axis and starts
/// the loop at one, rather than with an identity constant.
///
/// That is not a micro-optimisation, it is what makes the same source compile on
/// every backend. `max_dim`'s identity is negative infinity, and an infinite float
/// *literal* is a shader-creation error in WGSL; passing it as a runtime scalar
/// instead compiles, but a vector splat of a runtime scalar that is then mutated in
/// a loop makes CubeCL's MLIR pipeline emit IR that fails its own dominance check.
/// A seed read from the buffer sidesteps both, and is exact for infinite inputs too.
/// The identity survives only on the host, for the empty-axis case.
macro_rules! reduce_op {
    ($(#[$meta:meta])* $name:ident, $scaled:ident, $kernel:ident, $folded:ident, $init:expr, |$acc:ident, $v:ident| $body:expr) => {
        /// One unit per output element, reducing `axis_len` strided values.
        ///
        /// With a vector width of `N` a unit owns `N` adjacent `inner` lanes.
        #[cube(launch_unchecked)]
        fn $kernel<F: Float + CubeElement + LaunchArg<RuntimeArg = F>, N: Size>(
            input: &[Vector<F, N>],
            output: &mut [Vector<F, N>],
            scale: F,
            axis_len: usize,
            inner: usize,
        ) {
            if ABSOLUTE_POS < output.len() {
                let o = ABSOLUTE_POS / inner;
                let i = ABSOLUTE_POS % inner;
                let base = o * axis_len * inner + i;
                let mut $acc = input[base];
                // Eight loads in flight per block: a unit walking the axis one load
                // at a time waits out the full memory latency on every step.
                let blocks = (axis_len - 1) / UNROLL;
                let mut buf = Array::<Vector<F, N>>::new(UNROLL);
                for blk in 0..blocks {
                    let s0 = base + (1 + blk * UNROLL) * inner;
                    #[unroll]
                    for u in 0..UNROLL {
                        buf[u] = input[s0 + u * inner];
                    }
                    #[unroll]
                    for u in 0..UNROLL {
                        let $v = buf[u];
                        $acc = $body;
                    }
                }
                for step in 1 + blocks * UNROLL..axis_len {
                    let $v = input[base + step * inner];
                    $acc = $body;
                }
                output[ABSOLUTE_POS] = $acc * Vector::<F, N>::new(scale);
            }
        }

        /// The `inner == 1` case: the reduced axis is contiguous, so a unit walks it
        /// `N` elements at a time and folds the lanes at the end.
        #[cube(launch_unchecked)]
        fn $folded<F: Float + CubeElement + LaunchArg<RuntimeArg = F>, N: Size>(
            input: &[Vector<F, N>],
            output: &mut [F],
            scale: F,
            axis_lines: usize,
        ) {
            if ABSOLUTE_POS < output.len() {
                let base = ABSOLUTE_POS * axis_lines;
                let mut lanes = input[base];
                let blocks = (axis_lines - 1) / UNROLL;
                let mut buf = Array::<Vector<F, N>>::new(UNROLL);
                for blk in 0..blocks {
                    let s0 = base + 1 + blk * UNROLL;
                    #[unroll]
                    for u in 0..UNROLL {
                        buf[u] = input[s0 + u];
                    }
                    #[unroll]
                    for u in 0..UNROLL {
                        let $acc = lanes;
                        let $v = buf[u];
                        lanes = $body;
                    }
                }
                for step in 1 + blocks * UNROLL..axis_lines {
                    let $acc = lanes;
                    let $v = input[base + step];
                    lanes = $body;
                }
                let mut folded = lanes.extract(0usize);
                #[unroll]
                for lane in 1..N::value() {
                    let $acc = folded;
                    let $v = lanes.extract(lane);
                    folded = $body;
                }
                output[ABSOLUTE_POS] = folded * scale;
            }
        }

        $(#[$meta])*
        pub fn $name<R: Runtime, E: FloatElem>(
            input: &Tensor<R, E>,
            axis: usize,
        ) -> Result<Tensor<R, E>> {
            $scaled(input, axis, 1.0)
        }

        /// The same reduction, with the result scaled before it is written.
        ///
        /// The scale is free — one multiply on a value the unit already holds — and
        /// it saves the separate elementwise pass a mean would otherwise need.
        pub fn $scaled<R: Runtime, E: FloatElem>(
            input: &Tensor<R, E>,
            axis: usize,
            scale: f32,
        ) -> Result<Tensor<R, E>> {
            let _op = crate::backend::tally_op_scope(stringify!($name));
            if axis >= input.rank() {
                return Err(Error::shape(format!(
                    "axis {axis} out of range for shape {}",
                    input.shape
                )));
            }
            crate::backend::trace_shape!("TRACE {} {} axis={axis}", stringify!($name), input.shape);
            let axis_len = input.shape.dim(axis);
            let inner = input.shape.inner(axis);
            let outer = input.shape.num_elements() / (axis_len * inner).max(1);
            let split = if legacy_split_forced() {
                split_factor_legacy(outer * inner, axis_len)
            } else {
                split_factor(outer * inner, axis_len)
            };
            if let Some(groups) = split {
                // One unit per output element leaves the device idle when there are
                // few outputs and a long axis: the gain gradient of an RMS norm is
                // `[32768, 64]` summed over the rows, which is sixty-four units
                // walking half a million elements each. Reduce it in two passes
                // instead — `groups` partials per output first, then the partials —
                // and the first pass runs `groups` times as wide.
                let split = Shape::new(vec![outer, groups, axis_len / groups, inner]);
                let partial = $scaled(&input.reshape(split)?, 2, 1.0)?;
                let stacked = Shape::new(vec![outer, groups, inner]);
                let folded = $scaled(&partial.reshape(stacked)?, 1, scale)?;
                return folded.reshape(input.shape.with_dim(axis, 1));
            }
            let out_shape = input.shape.with_dim(axis, 1);
            let out = Tensor::empty(out_shape, input.device());
            let n = out.len();
            if n == 0 {
                return Ok(out);
            }
            if axis_len == 0 {
                // Nothing to seed from; the identity is only ever needed here.
                crate::tensor::ops::elemwise::fill_(&out, $init * scale);
                return Ok(out);
            }
            if inner == 1 {
                let line = line_size_for::<E>(input.client(), axis_len);
                let (count, dim) = launch_1d(input.client(), n, axis_len);
                unsafe {
                    $folded::launch_unchecked::<E>(
                        input.client(),
                        count,
                        dim,
                        line,
                        input.arg(),
                        out.arg(),
                        E::from_scalar(scale),
                        axis_len / line,
                    );
                }
            } else {
                let line = line_size_for::<E>(input.client(), inner);
                let (count, dim) = launch_1d(input.client(), n / line, axis_len * line);
                unsafe {
                    $kernel::launch_unchecked::<E>(
                        input.client(),
                        count,
                        dim,
                        line,
                        input.arg(),
                        out.arg(),
                        E::from_scalar(scale),
                        axis_len,
                        inner / line,
                    );
                }
            }
            Ok(out)
        }
    };
}

reduce_op!(
    /// Sum along `axis`, keeping it with size 1.
    sum_dim, sum_dim_scaled, sum_dim_kernel, sum_dim_folded_kernel, 0.0_f32, |acc, v| acc + v);
reduce_op!(
    /// Maximum along `axis`, keeping it with size 1.
    max_dim, max_dim_scaled, max_dim_kernel, max_dim_folded_kernel, f32::NEG_INFINITY, |acc, v| acc.max(v));
reduce_op!(
    /// Minimum along `axis`, keeping it with size 1.
    min_dim, min_dim_scaled, min_dim_kernel, min_dim_folded_kernel, f32::INFINITY, |acc, v| acc.min(v));
reduce_op!(
    /// Product along `axis`, keeping it with size 1.
    prod_dim, prod_dim_scaled, prod_dim_kernel, prod_dim_folded_kernel, 1.0_f32, |acc, v| acc * v);

/// Mean along `axis`, keeping it with size 1.
///
/// One launch, not two: the division rides along inside the reduction.
pub fn mean_dim<R: Runtime, E: FloatElem>(
    input: &Tensor<R, E>,
    axis: usize,
) -> Result<Tensor<R, E>> {
    let len = input.shape.dim(axis).max(1) as f32;
    sum_dim_scaled(input, axis, 1.0 / len)
}

/// One unit per partial sum, each striding the whole buffer.
///
/// The stride is the *number of partials*, so on every step neighbouring units read
/// neighbouring addresses — the grid-stride pattern — and a length that divides by
/// nothing in particular is covered without a byte of padding. That last property is
/// the point: the tree this replaced could only reduce a whole multiple of its chunk
/// size, so a two-element tail was rounded up to five hundred and twelve with a
/// `zeros` and a `cat`, and adding two numbers cost five launches.
///
/// The accumulator is seeded from the buffer rather than from a zero literal, for the
/// reason given above [`reduce_op`]; `partials <= lines` is what makes that in range,
/// and the caller guarantees it.
#[cube(launch_unchecked)]
fn sum_all_partial_kernel<F: Float + CubeElement + LaunchArg<RuntimeArg = F>, N: Size>(
    input: &[Vector<F, N>],
    output: &mut [F],
    lines: usize,
    scale: F,
) {
    let partials = output.len();
    if ABSOLUTE_POS < partials {
        let mut lanes = input[ABSOLUTE_POS];
        let mut i = ABSOLUTE_POS + partials;
        while i < lines {
            lanes += input[i];
            i += partials;
        }
        let mut folded = lanes.extract(0usize);
        #[unroll]
        for lane in 1..N::value() {
            folded += lanes.extract(lane);
        }
        output[ABSOLUTE_POS] = folded * scale;
    }
}

/// Elements one unit should walk before a second unit is worth the share of a launch
/// it costs. Also the factor each pass shrinks the buffer by, so two passes cover a
/// megabyte and three cover a gigabyte.
const ELEMS_PER_PARTIAL: usize = 32;

/// Most partials a pass will leave behind, so the pass after it is always a short
/// one. The cap is what bounds the whole reduction at three launches.
const MAX_PARTIALS: usize = 1024;

/// Sum every element into a rank-0 tensor.
///
/// Two launches for anything up to a million elements, three up to a billion: each
/// pass divides the length by [`ELEMS_PER_PARTIAL`] until one value is left, and the
/// last pass writes it. Nothing is padded and nothing is concatenated.
///
/// The sum is reassociated — partial `j` accumulates every `j`-th element — so it can
/// differ in the last bits from a serial sum, exactly as a wide [`sum_dim`] differs
/// from a narrow one.
pub fn sum_all<R: Runtime, E: FloatElem>(input: &Tensor<R, E>) -> Result<Tensor<R, E>> {
    sum_all_scaled(input, 1.0)
}

/// [`sum_all`], with the result scaled before it is written.
///
/// The scale rides along inside the last pass — one multiply on a value the unit
/// already holds — which is what lets [`mean_all`] cost no more than a sum.
pub fn sum_all_scaled<R: Runtime, E: FloatElem>(
    input: &Tensor<R, E>,
    scale: f32,
) -> Result<Tensor<R, E>> {
    // The sum of nothing is zero. Reducing an empty buffer used to be a shape error,
    // which is a poor answer to a question that has a good one.
    if input.is_empty() {
        return Ok(Tensor::zeros(Shape::scalar(), input.device()));
    }
    let mut current = input.flatten();
    while current.len() > 1 {
        let n = current.len();
        let line = line_size_for::<E>(current.client(), n);
        let lines = n / line;
        // `ceil(n / 32)` is strictly less than `n` for every `n > 1`, so the buffer
        // always shrinks and the loop always ends.
        let partials = n
            .div_ceil(ELEMS_PER_PARTIAL)
            .clamp(1, MAX_PARTIALS)
            .min(lines);
        let out = Tensor::empty(Shape::new(vec![partials]), current.device());
        let last = partials == 1;
        let (count, dim) = launch_1d(current.client(), partials, (lines / partials) * line);
        unsafe {
            sum_all_partial_kernel::launch_unchecked::<E>(
                current.client(),
                count,
                dim,
                line,
                current.arg(),
                out.arg(),
                lines,
                E::from_scalar(if last { scale } else { 1.0 }),
            );
        }
        current = out;
    }
    current.reshape(Shape::scalar())
}

/// Mean of every element as a rank-0 tensor.
///
/// The same launches as [`sum_all`]: the division is the last pass's scale.
pub fn mean_all<R: Runtime, E: FloatElem>(input: &Tensor<R, E>) -> Result<Tensor<R, E>> {
    sum_all_scaled(input, 1.0 / input.len().max(1) as f32)
}

#[cube(launch_unchecked)]
fn argmax_kernel<F: Float + CubeElement + LaunchArg<RuntimeArg = F>>(
    input: &[F],
    output: &mut [u32],
    axis_len: usize,
    inner: usize,
) {
    if ABSOLUTE_POS < output.len() {
        let o = ABSOLUTE_POS / inner;
        let i = ABSOLUTE_POS % inner;
        let base = o * axis_len * inner + i;
        let mut best = F::cast_from(input[base]);
        let mut best_idx = u32::cast_from(0u32);
        for step in 1..axis_len {
            let v = input[base + step * inner];
            if v > best {
                best = v;
                best_idx = step as u32;
            }
        }
        output[ABSOLUTE_POS] = best_idx;
    }
}

/// Index of the maximum along `axis`, as `u32` ids.
///
/// Stays scalar: the answer is a position, and folding lanes back into a position
/// would cost more than the vector load saves at the widths ids are used at.
pub fn argmax<R: Runtime, E: FloatElem>(
    input: &Tensor<R, E>,
    axis: usize,
) -> Result<crate::tensor::ops::index::IdTensor<R>> {
    let axis_len = input.shape.dim(axis);
    let inner = input.shape.inner(axis);
    let out_shape = input.shape.without(axis);
    let out = crate::tensor::ops::index::IdTensor::empty(out_shape, input.device());
    let n = out.len();
    if n == 0 {
        return Ok(out);
    }
    let (count, dim) = launch_1d(input.client(), n, axis_len);
    unsafe {
        argmax_kernel::launch_unchecked::<E>(
            input.client(),
            count,
            dim,
            input.arg(),
            out.arg(),
            axis_len,
            inner,
        );
    }
    Ok(out)
}
