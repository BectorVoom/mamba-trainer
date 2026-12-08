//! The Mamba-3 token mixer and residual block.
//!
//! One fused input projection produces everything the layer needs:
//!
//! ```text
//! u -> in_proj -> [ z | x | B | C | dt | lambda | theta ]
//! ```
//!
//! `x`, `B` and `C` optionally pass through a short causal convolution; `B` and `C`
//! then get per-head channel biases and an RMS normalisation (the paper's analogue
//! of QK-norm, and the reason the post-gate norm can be dropped). `dt` becomes
//! positive through a softplus, `lambda` is squashed into `[0, 1]`, and `theta`
//! feeds the rotational state transition. The scan runs, the output is gated by
//! `silu(z)`, and one more projection returns to the residual stream.

use cubecl_runtime::runtime::Runtime;

use crate::autograd::Var;
use crate::backend::{Device, FloatElem};
use crate::error::{Error, Result};
use crate::nn::conv::{CausalConv1d, CausalConv1dConfig};
use crate::nn::init::Initializer;
use crate::nn::linear::{Linear, LinearConfig};
use crate::nn::lora::LoraConfig;
use crate::nn::module::{Layer, Module, ModuleVisitor};
use crate::nn::norm::{RmsNorm, RmsNormConfig};
use crate::nn::param::Param;
use crate::nn::quant::QuantConfig;
use crate::ssm::config::{SsmConfig, StateDynamics};
use crate::ssm::scan::{ScanInputs, SsmState, mamba3_scan, mamba3_step};
use crate::tensor::Tensor;
use crate::tensor::ops::mixer_step::{
    MixerStepBuffers, MixerStepCarry, MixerStepInputs, MixerStepLayer, MixerStepShape, mixer_step,
    mixer_step_carry, mixer_step_gather_supported, mixer_step_in_place, mixer_step_supported,
};
use crate::tensor::ops::index::{IdTensor, gather_rows};
use crate::tensor::ops::movement::RaggedLengths;
use crate::tensor::ops::random::Rng;

/// One `AtomicI8`-backed rollout-fusion toggle: `-1` not yet read from the
/// environment, `0` off, `1` on. Every fused/composed pair in this module produces
/// identical values — `tests/autograd.rs` and `tests/model.rs` check that — so
/// these change only how many launches the rollout step costs, and exist so the
/// two paths can be A/B'd inside one process (`examples/profile_rollout.rs`),
/// where wall-clock noise run-to-run is several times the effect being measured.
macro_rules! fusion_toggle {
    ($flag:ident, $enabled:ident, $setter:ident, $env:literal) => {
        static $flag: core::sync::atomic::AtomicI8 = core::sync::atomic::AtomicI8::new(-1);

        fn $enabled() -> bool {
            use core::sync::atomic::Ordering;
            match $flag.load(Ordering::Relaxed) {
                -1 => {
                    let on = std::env::var($env).as_deref() != Ok("0");
                    $flag.store(on as i8, Ordering::Relaxed);
                    on
                }
                flag => flag == 1,
            }
        }

        #[doc = concat!(
                    "Choose whether the fused path is used; both compute the same value. ",
                    "On by default, and `", $env, "=0` (or `", stringify!($setter), "(false)`) ",
                    "restores the composed form.",
                )]
        pub fn $setter(on: bool) {
            $flag.store(on as i8, core::sync::atomic::Ordering::Relaxed);
        }
    };
}

fusion_toggle!(
    FUSED_GATE,
    fused_gate_enabled,
    set_fused_gate,
    "MAMBA3_FUSED_GATE"
);
fusion_toggle!(FUSED_DT, fused_dt_enabled, set_fused_dt, "MAMBA3_FUSED_DT");
fusion_toggle!(FUSED_BC, fused_bc_enabled, set_fused_bc, "MAMBA3_FUSED_BC");
fusion_toggle!(
    FUSED_SILU_SPLIT,
    fused_silu_split_enabled,
    set_fused_silu_split,
    "MAMBA3_FUSED_SILU_SPLIT"
);
fusion_toggle!(
    FUSED_STEP,
    fused_step_enabled,
    set_fused_step,
    "MAMBA3_FUSED_STEP"
);

/// What a windowed call returns: the output, and the state to carry forward when
/// the caller asked for one.
pub type Windowed<R, E> = (Var<R, E>, Option<MixerCache<R, E>>);

/// Per-layer state carried between decoding steps.
pub struct MixerCache<R: Runtime, E: FloatElem> {
    /// Recurrent SSM state.
    pub ssm: SsmState<R, E>,
    /// The last `kernel_size - 1` convolution inputs, if the mixer has a convolution.
    pub conv: Option<Var<R, E>>,
}

impl<R: Runtime, E: FloatElem> MixerCache<R, E> {
    /// Drop every tape link, so a cached state cannot keep a graph alive across
    /// decoding steps.
    pub fn detach(&self) -> Self {
        Self {
            ssm: self.ssm.detach(),
            conv: self.conv.as_ref().map(|c| c.detach()),
        }
    }

    /// Elements held on the device by this cache.
    pub fn num_elements(&self) -> usize {
        self.ssm.num_elements()
            + self
                .conv
                .as_ref()
                .map(|c| c.shape().num_elements())
                .unwrap_or(0)
    }
}

impl<R: Runtime, E: FloatElem> Clone for MixerCache<R, E> {
    fn clone(&self) -> Self {
        Self {
            ssm: self.ssm.clone(),
            conv: self.conv.clone(),
        }
    }
}

/// Builder-friendly configuration for [`Mamba3Mixer`].
#[derive(Debug, Clone)]
pub struct Mamba3MixerConfig {
    ssm: SsmConfig,
    lora: Option<LoraConfig>,
    weight_quant: Option<QuantConfig>,
    activation_quant: Option<QuantConfig>,
    /// Residual-branch rescaling for the output projection.
    n_layers: usize,
    bidirectional: bool,
}

impl Mamba3MixerConfig {
    /// Wrap an [`SsmConfig`].
    pub fn new(ssm: SsmConfig) -> Self {
        Self {
            ssm,
            lora: None,
            weight_quant: None,
            activation_quant: None,
            n_layers: 1,
            bidirectional: false,
        }
    }

    /// Run the second half of the heads right-to-left.
    ///
    /// This is the fused form of a bidirectional layer: rather than two mixers
    /// applied one after the other — twice the kernel launches, each at half the
    /// work — one mixer owns both directions' parameters, direction-major along
    /// the head, group and channel axes. Every per-position operation (the
    /// projections, the gate, the biases) is direction-blind and runs once at
    /// double width; only the direction-sensitive inputs — `x`, `B`, `C`, `dt`,
    /// `lambda`, `theta` — have their backward halves reversed in time before the
    /// convolution and the scan, and the backward heads' output is reversed back
    /// afterwards. Requires even `n_heads` and `n_groups`; callers double both to
    /// keep the per-direction capacity of the two-mixer form.
    pub fn with_bidirectional(mut self, bidirectional: bool) -> Self {
        self.bidirectional = bidirectional;
        self
    }

    /// Attach LoRA adapters to the input and output projections.
    pub fn with_lora(mut self, lora: LoraConfig) -> Self {
        self.lora = Some(lora);
        self
    }

    /// Fake-quantize projection weights.
    pub fn with_weight_quant(mut self, config: QuantConfig) -> Self {
        self.weight_quant = Some(config);
        self
    }

    /// Fake-quantize projection inputs.
    pub fn with_activation_quant(mut self, config: QuantConfig) -> Self {
        self.activation_quant = Some(config);
        self
    }

    /// Number of blocks in the surrounding stack; used to scale the output
    /// projection's initialisation.
    pub fn with_depth(mut self, n_layers: usize) -> Self {
        self.n_layers = n_layers;
        self
    }

    /// The underlying SSM configuration.
    pub fn ssm(&self) -> &SsmConfig {
        &self.ssm
    }

    fn linear(&self, d_in: usize, d_out: usize, init: Initializer) -> LinearConfig {
        let mut cfg = LinearConfig::new(d_in, d_out)
            .with_bias(self.ssm.bias)
            .with_initializer(init);
        if let Some(lora) = self.lora {
            cfg = cfg.with_lora(lora);
        }
        if let Some(q) = self.weight_quant {
            cfg = cfg.with_weight_quant(q);
        }
        if let Some(q) = self.activation_quant {
            cfg = cfg.with_activation_quant(q);
        }
        cfg
    }

    /// Instantiate on a device.
    pub fn init<R: Runtime, E: FloatElem>(
        &self,
        device: &Device<R>,
        rng: &mut Rng,
    ) -> Result<Mamba3Mixer<R, E>> {
        let cfg = &self.ssm;
        cfg.validate()?;
        if self.bidirectional {
            if !cfg.n_heads.is_multiple_of(2) || !cfg.n_groups.is_multiple_of(2) {
                return Err(Error::config(
                    "a bidirectional mixer needs even n_heads and n_groups: half of each runs backward"
                        .to_string(),
                ));
            }
            if cfg.post_gate_norm {
                return Err(Error::config(
                    "post_gate_norm would normalise across both directions at once; use bc_norm with a bidirectional mixer"
                        .to_string(),
                ));
            }
        }

        let heads = cfg.n_heads;
        let state = cfg.d_state;

        // dt_bias is set so that softplus(dt_bias) is log-uniform over
        // [dt_min, dt_max], the standard Mamba initialisation.
        let dt_bias: Vec<f32> = rng
            .uniform_vec(heads, cfg.dt_min.ln(), cfg.dt_max.ln())
            .into_iter()
            .map(|log_dt| {
                let dt = log_dt.exp().max(cfg.dt_init_floor);
                // inverse softplus
                dt + (-(-dt).exp_m1()).ln()
            })
            .collect();

        // A = -exp(a_log) with a_log ~ log(U(a_min, a_max)).
        let a_log: Vec<f32> = rng
            .uniform_vec(heads, cfg.a_init_min, cfg.a_init_max)
            .into_iter()
            .map(|v| v.max(1e-4).ln())
            .collect();

        let conv_channels = cfg.d_inner() + 2 * cfg.bc_width();

        Ok(Mamba3Mixer {
            in_proj: self
                .linear(
                    cfg.d_model,
                    cfg.in_proj_width(),
                    Initializer::Normal {
                        mean: 0.0,
                        std: 0.02,
                    },
                )
                .init(device, rng),
            out_proj: self
                .linear(
                    cfg.d_inner(),
                    cfg.d_model,
                    Initializer::ResidualScaled {
                        std: 0.02,
                        n_layers: self.n_layers,
                    },
                )
                .init(device, rng),
            conv: cfg
                .conv_kernel
                .map(|k| CausalConv1dConfig::new(conv_channels, k).init(device, rng)),
            dt_bias: Param::new(Tensor::from_f32(&dt_bias, vec![heads], device)?),
            a_log: Param::new(Tensor::from_f32(&a_log, vec![heads], device)?),
            d_skip: cfg
                .skip_connection
                .then(|| Param::new(Tensor::ones(vec![heads], device))),
            b_bias: cfg
                .bc_bias
                .then(|| Param::new(Tensor::zeros(vec![heads, state], device))),
            c_bias: cfg
                .bc_bias
                .then(|| Param::new(Tensor::zeros(vec![heads, state], device))),
            bc_norm: cfg
                .bc_norm
                .then(|| RmsNormConfig::new(state).init(device, rng)),
            post_gate_norm: cfg
                .post_gate_norm
                .then(|| RmsNormConfig::new(cfg.d_inner()).init(device, rng)),
            bidirectional: self.bidirectional,
            config: cfg.clone(),
        })
    }
}

/// The Mamba-3 token mixer.
pub struct Mamba3Mixer<R: Runtime, E: FloatElem> {
    in_proj: Linear<R, E>,
    out_proj: Linear<R, E>,
    conv: Option<CausalConv1d<R, E>>,
    dt_bias: Param<R, E>,
    a_log: Param<R, E>,
    d_skip: Option<Param<R, E>>,
    b_bias: Option<Param<R, E>>,
    c_bias: Option<Param<R, E>>,
    bc_norm: Option<RmsNorm<R, E>>,
    post_gate_norm: Option<RmsNorm<R, E>>,
    bidirectional: bool,
    config: SsmConfig,
}

impl<R: Runtime, E: FloatElem> core::fmt::Debug for Mamba3Mixer<R, E> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "Mamba3Mixer(d_model={}, heads={}, head_dim={}, state={}, {:?}, {:?}, {:?})",
            self.config.d_model,
            self.config.n_heads,
            self.config.head_dim,
            self.config.d_state,
            self.config.discretization,
            self.config.dynamics,
            self.config.mode,
        )
    }
}

/// The pieces the fused projection produces, already shaped for the scan.
struct Projected<R: Runtime, E: FloatElem> {
    z: Var<R, E>,
    x: Var<R, E>,
    b: Var<R, E>,
    c: Var<R, E>,
    dt: Var<R, E>,
    lambda: Var<R, E>,
    theta: Option<Var<R, E>>,
}

impl<R: Runtime, E: FloatElem> Mamba3Mixer<R, E> {
    /// The configuration this mixer was built from.
    pub fn config(&self) -> &SsmConfig {
        &self.config
    }

    /// A zeroed cache for `batch` sequences.
    pub fn empty_cache(&self, batch: usize, device: &Device<R>) -> MixerCache<R, E> {
        MixerCache {
            ssm: SsmState::zeros(
                batch,
                self.config.n_heads,
                self.config.head_dim,
                self.config.d_state,
                self.config.dynamics == StateDynamics::Rotational,
                device,
            ),
            conv: self.conv.as_ref().map(|c| c.empty_history(batch, device)),
        }
    }

    /// Run the fused projection and shape every piece.
    ///
    /// `conv_history` is only used on the incremental path; when it is `Some`, the
    /// updated history is written back through it.
    fn project(
        &self,
        input: &Var<R, E>,
        conv_history: Option<&mut Option<Var<R, E>>>,
        reset: Option<&Tensor<R, E>>,
        lengths: Option<&RaggedLengths<R>>,
    ) -> Result<Projected<R, E>> {
        let _project_scope = crate::backend::tally_scope("mixer.project");
        let projected = self.in_proj.apply(input)?;
        self.shape_projection(input, projected, None, conv_history, reset, lengths)
    }

    /// Cut the fused projection into its pieces and shape each for the scan.
    ///
    /// `projected` is the projection of every position. With `gate = None` it
    /// holds every band, the gate `z` first; with `gate = Some(z)` the gate was
    /// projected separately (for fewer rows) and `projected` holds the
    /// remaining bands only. `lengths` makes the bidirectional reversal ragged.
    fn shape_projection(
        &self,
        input: &Var<R, E>,
        projected: Var<R, E>,
        gate: Option<Var<R, E>>,
        conv_history: Option<&mut Option<Var<R, E>>>,
        reset: Option<&Tensor<R, E>>,
        lengths: Option<&RaggedLengths<R>>,
    ) -> Result<Projected<R, E>> {
        let cfg = &self.config;
        let dims = input.dims().to_vec();
        let (batch, seq) = (dims[0], dims[1]);
        let (heads, head_dim, state, rank) =
            (cfg.n_heads, cfg.head_dim, cfg.d_state, cfg.mode.rank());
        let groups = cfg.n_groups;
        let per_group = heads / groups;

        let d_inner = cfg.d_inner();
        let bc = cfg.bc_width();
        // Columns the gate takes at the front of `projected`.
        let gate_width = if gate.is_some() { 0 } else { d_inner };

        // One split rather than a run of slices. The pieces tile the axis, so the
        // whole projection's gradient is their concatenation — one buffer written
        // once in bands — where independent slices would each produce a full-size
        // buffer that is zero outside its own band, to be added together afterwards.
        //
        // `x`, `B` and `C` stay together here: they are adjacent in the projection
        // and the convolution runs over all three at once, so cutting them apart and
        // concatenating them back would be launches that cancel out.
        // Bidirectional: every piece is direction-major, and the backward half of
        // every piece that feeds the convolution or the scan is put into reversed
        // time here, in a single launch, so the rest of the layer can treat the
        // doubled tensor as one wide sequence. `z` stays in ordinary time: the
        // backward heads' output is reversed back before the gate, which makes
        // the gate direction-blind.
        let projected = if self.bidirectional {
            let mut bands = Vec::with_capacity(6);
            let mut offset = gate_width; // z passes through unreversed
            for width in [
                d_inner,
                bc,
                bc,
                heads,
                cfg.lambda_width(),
                cfg.theta_width(),
            ] {
                if width > 0 {
                    bands.push((offset + width / 2, offset + width));
                    offset += width;
                }
            }
            match lengths {
                // Reversed within each row's own length, so padding stays last
                // in the backward direction too.
                Some(lengths) => projected.reverse_bands_ragged(1, &bands, lengths)?,
                None => projected.reverse_bands(1, &bands)?,
            }
        } else {
            projected
        };

        let mut widths = vec![d_inner + 2 * bc, heads];
        if gate.is_none() {
            widths.insert(0, d_inner);
        }
        if cfg.lambda_width() > 0 {
            widths.push(cfg.lambda_width());
        }
        if cfg.theta_width() > 0 {
            widths.push(cfg.theta_width());
        }
        let mut pieces = projected.split(&widths, 2)?.into_iter();
        let z = match gate {
            Some(z) => z,
            None => pieces.next().expect("z piece"),
        };
        let xbc_raw = pieces.next().expect("xbc piece");
        let dt_raw = pieces.next().expect("dt piece");
        let lambda_raw = (cfg.lambda_width() > 0).then(|| pieces.next().expect("lambda piece"));
        let theta_raw = (cfg.theta_width() > 0).then(|| pieces.next().expect("theta piece"));

        // Short causal convolution over x, B and C together, then the activation.
        let mut xbc = xbc_raw;
        let conv_scope = crate::backend::tally_scope("mixer.conv");
        if let Some(conv) = &self.conv {
            match conv_history {
                Some(slot) => {
                    let history = slot
                        .take()
                        .unwrap_or_else(|| conv.empty_history(batch, input.device()));
                    let (out, updated) = conv.apply_with_history_masked(&xbc, &history, reset)?;
                    *slot = Some(updated);
                    xbc = out;
                }
                None => xbc = conv.apply_masked(&xbc, reset)?,
            }
        }
        drop(conv_scope);
        let _coef_scope = crate::backend::tally_scope("mixer.coef");
        // The activation and the three-way split in one launch (K8): `xbc` is
        // read once and `x`, `B`, `C` come out activated. Off, this is the
        // `silu`-then-`split` the fused form is checked against.
        let (x, b_flat, c_flat) = if fused_silu_split_enabled() {
            let mut leaf = xbc.silu_split(&[d_inner, bc, bc])?.into_iter();
            (
                leaf.next().expect("x piece"),
                leaf.next().expect("B piece"),
                leaf.next().expect("C piece"),
            )
        } else {
            let xbc = xbc.silu()?;
            let mut parts = xbc.split(&[d_inner, bc, bc], 2)?.into_iter();
            (
                parts.next().expect("x piece"),
                parts.next().expect("B piece"),
                parts.next().expect("C piece"),
            )
        };

        // [b, t, groups, rank, state] -> [b, t, heads, rank, state]
        let to_heads = |v: &Var<R, E>| -> Result<Var<R, E>> {
            let grouped = v.reshape(vec![batch, seq, groups, rank, state])?;
            if per_group == 1 {
                return grouped.reshape(vec![batch, seq, heads, rank, state]);
            }
            grouped
                .reshape(vec![batch, seq, groups, 1, rank, state])?
                .expand(vec![batch, seq, groups, per_group, rank, state])?
                .reshape(vec![batch, seq, heads, rank, state])
        };

        let mut b = to_heads(&b_flat)?;
        let mut c = to_heads(&c_flat)?;

        // Head-specific, channel-wise biases, then the QK-norm analogue. When both
        // are present the bias is folded into the norm's own kernel rather than
        // applied as a separate broadcasting add — `b_bias`/`c_bias` are already
        // `[heads, state]`, exactly the shape `apply_biased` wants, so no reshape
        // is needed on this path.
        match &self.bc_norm {
            Some(norm) if fused_bc_enabled() => {
                let b_bias = self.b_bias.as_ref().map(|p| p.var(input));
                let c_bias = self.c_bias.as_ref().map(|p| p.var(input));
                b = norm.apply_biased(&b, b_bias.as_ref())?;
                c = norm.apply_biased(&c, c_bias.as_ref())?;
            }
            norm => {
                if let Some(bias) = &self.b_bias {
                    b = b.add(&bias.var(input).reshape(vec![1, 1, heads, 1, state])?)?;
                }
                if let Some(bias) = &self.c_bias {
                    c = c.add(&bias.var(input).reshape(vec![1, 1, heads, 1, state])?)?;
                }
                if let Some(norm) = norm {
                    b = norm.apply(&b)?;
                    c = norm.apply(&c)?;
                }
            }
        }
        // The scan wants the rank axis last.
        let b = b.permute(&[0, 1, 2, 4, 3])?;
        let c = c.permute(&[0, 1, 2, 4, 3])?;

        let x = x.reshape(vec![batch, seq, heads, head_dim, rank])?;

        let dt = if fused_dt_enabled() {
            dt_raw.bias_softplus(&self.dt_bias.var(input))?
        } else {
            dt_raw
                .add(&self.dt_bias.var(input).reshape(vec![1, 1, heads])?)?
                .softplus()?
        };

        let lambda = match (&lambda_raw, cfg.discretization.fixed_lambda()) {
            (Some(raw), _) => raw.sigmoid(),
            (None, Some(value)) => {
                Var::constant(Tensor::full(vec![batch, seq, heads], value, input.device()))
            }
            (None, None) => {
                return Err(Error::config(
                    "learned trapezoidal discretization needs a lambda projection".to_string(),
                ));
            }
        };

        let theta = theta_raw
            .map(|raw| raw.reshape(vec![batch, seq, heads, state / 2]))
            .transpose()?;

        Ok(Projected {
            z,
            x,
            b,
            c,
            dt,
            lambda,
            theta,
        })
    }

    /// Combine the scan output with the gate and project back.
    fn finish(&self, y: &Var<R, E>, z: &Var<R, E>) -> Result<Var<R, E>> {
        let _scope = crate::backend::tally_scope("mixer.out");
        let dims = y.dims().to_vec();
        let flat = y.reshape(vec![dims[0], dims[1], self.config.d_inner()])?;
        let gated = match &self.post_gate_norm {
            Some(norm) => norm.apply(&flat)?,
            None => flat,
        };
        let gated = if fused_gate_enabled() {
            gated.swiglu(z)?
        } else {
            gated.mul(&z.silu()?)?
        };
        self.out_proj.apply(&gated)
    }

    /// Apply the mixer to `[batch, seq, d_model]`.
    pub fn apply(&self, input: &Var<R, E>) -> Result<Var<R, E>> {
        Ok(self.apply_with_state(input, None)?.0)
    }

    /// Apply the mixer over a window, optionally continuing from a cache.
    ///
    /// Returns the output and, when `cache` is `Some` (long-context and
    /// streaming inference), the state to carry forward. Training passes
    /// `cache = None` and gets `None` back: nothing resumes from a training
    /// forward pass, so the boundary-state computation that plain composition
    /// would otherwise run is skipped entirely.
    pub fn apply_with_state(
        &self,
        input: &Var<R, E>,
        cache: Option<&MixerCache<R, E>>,
    ) -> Result<Windowed<R, E>> {
        self.apply_with_state_masked(input, cache, None)
    }

    /// [`Mamba3Mixer::apply_with_state`] over a window that contains episode
    /// boundaries.
    ///
    /// `reset` is `[batch, seq]`, `1` at each position that begins a new episode.
    /// Both of the layer's paths back in time are cut there — the scan's decay and
    /// the causal convolution's taps — so one pass over a `[B, T]` rollout buffer
    /// computes exactly what `T` reset-aware [`Mamba3Mixer::step`] calls do. That
    /// equality is what lets an RL trainer backpropagate through a whole rollout
    /// without splitting it at every termination.
    pub fn apply_with_state_masked(
        &self,
        input: &Var<R, E>,
        cache: Option<&MixerCache<R, E>>,
        reset: Option<&Tensor<R, E>>,
    ) -> Result<Windowed<R, E>> {
        self.run(input, cache, reset, None)
    }

    /// Apply a **bidirectional** mixer to a padded batch `[rows, max, d_model]`
    /// whose rows have the true lengths `lengths`.
    ///
    /// The plain bidirectional path reverses whole rows, so its backward
    /// direction would scan a short row's padding first and carry it into every
    /// real position. Here each row is reversed within its own length, on the
    /// way in and on the way out: padding is last in both directions and a
    /// causal scan never lets it reach a real position. Everything else in the
    /// layer — the convolution, the rotation prefixes, the norms, the gate and
    /// the projections — is causal or per-position, so the real positions of a
    /// row are exactly what the same row computes alone. The padded positions
    /// hold values no one should read.
    ///
    /// A forward-only mixer needs none of this (padding is already last) and is
    /// applied as it is. A mixer with activation quantisation is refused: its
    /// ranges span the whole tensor, padding included.
    pub fn apply_ragged(
        &self,
        input: &Var<R, E>,
        lengths: &RaggedLengths<R>,
    ) -> Result<Var<R, E>> {
        input.shape().expect_rank(3)?;
        if lengths.rows() != input.shape().dim(0) || lengths.max() != input.shape().dim(1) {
            return Err(Error::shape(format!(
                "ragged lengths for {} rows padded to {} do not fit {}",
                lengths.rows(),
                lengths.max(),
                input.shape()
            )));
        }
        if self.has_activation_quant() {
            return Err(Error::config(
                "a mixer with activation quantisation cannot scan a padded batch: the \
                 quantiser's range would include the padding",
            ));
        }
        if !self.bidirectional || lengths.all_full() {
            return self.apply(input);
        }
        Ok(self.run(input, None, None, Some(lengths))?.0)
    }

    /// Whether either projection fake-quantizes its input.
    fn has_activation_quant(&self) -> bool {
        self.in_proj.activation_quantizer().is_some()
            || self.out_proj.activation_quantizer().is_some()
    }

    /// Apply a **forward-only** mixer to `[batch, seq, d_model]` and return
    /// only its last position, `[batch, d_model]`.
    ///
    /// The same value as the last row of [`Mamba3Mixer::apply`], for less work:
    /// the gate band `z` is only needed where the output is read, so it is
    /// projected for the last row alone (the all-rows projection is `d_inner`
    /// columns narrower), and the gate and the output projection run on
    /// `batch` rows instead of `batch · seq`. The scan, the convolution and the
    /// norms still cover every position.
    ///
    /// With a LoRA adapter on the input projection every band is projected for
    /// every row and `z` is cut out of the result; with activation
    /// quantisation, whose ranges span the whole tensor on both projections,
    /// this is `apply` followed by a slice.
    pub fn apply_last(&self, input: &Var<R, E>) -> Result<Var<R, E>> {
        input.shape().expect_rank(3)?;
        let (batch, seq, d_model) = (
            input.shape().dim(0),
            input.shape().dim(1),
            input.shape().dim(2),
        );
        if d_model != self.config.d_model {
            return Err(Error::shape(format!(
                "Mamba3Mixer expects d_model={}, got {}",
                self.config.d_model,
                input.shape()
            )));
        }
        if self.bidirectional {
            return Err(Error::config(
                "apply_last reads a causal scan's last position; a bidirectional mixer's last \
                 position depends on the whole backward scan",
            ));
        }
        if seq == 0 {
            return Err(Error::shape("apply_last needs at least one position"));
        }
        if self.has_activation_quant() {
            return self
                .apply(input)?
                .slice(1, seq - 1, 1)?
                .reshape(vec![batch, d_model]);
        }

        let d_inner = self.config.d_inner();
        let projected = {
            let _project_scope = crate::backend::tally_scope("mixer.project");
            if self.in_proj.lora().is_some() {
                let mut projected = self.project(input, None, None, None)?;
                projected.z = projected.z.slice(1, seq - 1, 1)?;
                projected
            } else {
                let last = input.slice(1, seq - 1, 1)?;
                let (z, rest) = self.in_proj.apply_split(&last, input, d_inner)?;
                self.shape_projection(input, rest, Some(z), None, None, None)?
            }
        };
        let y = self.scan(input, &projected, None, None, false)?.y;
        // `d_skip` is already inside `y`; the slice's adjoint zero-fills the
        // positions that were not read.
        let y = y.slice(1, seq - 1, 1)?;
        self.finish(&y, &projected.z)?.reshape(vec![batch, d_model])
    }

    /// Run the scan over the projected pieces.
    fn scan(
        &self,
        input: &Var<R, E>,
        projected: &Projected<R, E>,
        cache: Option<&MixerCache<R, E>>,
        reset: Option<&Tensor<R, E>>,
        want_state: bool,
    ) -> Result<crate::ssm::scan::ScanOutput<R, E>> {
        let a_log = self.a_log.var(input);
        let d_skip = self.d_skip.as_ref().map(|d| d.var(input));
        let mut scan = ScanInputs::new(
            &projected.x,
            &projected.b,
            &projected.c,
            &projected.dt,
            &a_log,
            &projected.lambda,
        )
        .with_chunk_size(self.config.chunk_size)
        .with_state_output(want_state);
        if let Some(theta) = &projected.theta {
            scan = scan.with_theta(theta);
        }
        if let Some(d) = &d_skip {
            scan = scan.with_skip(d);
        }
        if let Some(c) = cache {
            scan = scan.with_state(&c.ssm);
        }
        if let Some(reset) = reset {
            scan = scan.with_reset(reset);
        }
        let _scan_scope = crate::backend::tally_scope("mixer.scan");
        mamba3_scan(scan)
    }

    /// The windowed forward pass behind [`Mamba3Mixer::apply_with_state_masked`]
    /// and [`Mamba3Mixer::apply_ragged`].
    fn run(
        &self,
        input: &Var<R, E>,
        cache: Option<&MixerCache<R, E>>,
        reset: Option<&Tensor<R, E>>,
        lengths: Option<&RaggedLengths<R>>,
    ) -> Result<Windowed<R, E>> {
        input.shape().expect_rank(3)?;
        if input.shape().dim(2) != self.config.d_model {
            return Err(Error::shape(format!(
                "Mamba3Mixer expects d_model={}, got {}",
                self.config.d_model,
                input.shape()
            )));
        }

        if self.bidirectional && cache.is_some() {
            return Err(Error::config(
                "a bidirectional mixer cannot carry state across windows: the backward half needs the whole sequence"
                    .to_string(),
            ));
        }
        if self.bidirectional && reset.is_some() {
            return Err(Error::config(
                "a bidirectional mixer cannot honour episode boundaries: its backward half reads the window in reverse, so a reset would have to cut the future instead of the past"
                    .to_string(),
            ));
        }
        let want_state = cache.is_some();
        let mut conv_slot = cache.map(|c| c.conv.clone());
        let projected = self.project(input, conv_slot.as_mut(), reset, lengths)?;

        let out = self.scan(input, &projected, cache, reset, want_state)?;
        // The backward heads produced their output in reversed time; put it back
        // before the (direction-blind, per-position) gate and output projection.
        let y = if self.bidirectional {
            let dims = out.y.dims().to_vec();
            let d_inner = self.config.d_inner();
            let flat = out.y.reshape(vec![dims[0], dims[1], d_inner])?;
            let band = [(d_inner / 2, d_inner)];
            match lengths {
                Some(lengths) => flat.reverse_bands_ragged(1, &band, lengths)?,
                None => flat.reverse_bands(1, &band)?,
            }
        } else {
            out.y.clone()
        };
        let y = self.finish(&y, &projected.z)?;
        let cache_out = out.state.map(|ssm| MixerCache {
            ssm,
            conv: conv_slot.flatten(),
        });
        Ok((y, cache_out))
    }

    /// One decoding step for `[batch, 1, d_model]`.
    ///
    /// Uses the direct recurrence rather than the chunked scan, so the cost is
    /// independent of how much context has already been consumed.
    pub fn step(
        &self,
        input: &Var<R, E>,
        cache: &MixerCache<R, E>,
    ) -> Result<(Var<R, E>, MixerCache<R, E>)> {
        self.step_masked(input, cache, None)
    }

    /// One decoding step that first clears the state of terminated environments.
    ///
    /// `reset` is `[batch]`, `1` where the environment was reset before this
    /// observation. This is the rollout entry point for reinforcement learning:
    /// `B` environments advance together, each carrying its own episode, and a
    /// termination costs nothing beyond the flag — the SSM's reset rides along in
    /// the coefficient kernel that already runs, and the convolution's is a mask
    /// on taps it was already reading.
    pub fn step_masked(
        &self,
        input: &Var<R, E>,
        cache: &MixerCache<R, E>,
        reset: Option<&Tensor<R, E>>,
    ) -> Result<(Var<R, E>, MixerCache<R, E>)> {
        input.shape().expect_rank(3)?;
        if input.shape().dim(1) != 1 {
            return Err(Error::shape(
                "step() expects a single position; use apply_with_state for a window".to_string(),
            ));
        }
        if self.bidirectional {
            return Err(Error::config(
                "a bidirectional mixer cannot decode incrementally: the backward half needs the whole sequence"
                    .to_string(),
            ));
        }
        let cfg = &self.config;
        let batch = input.shape().dim(0);
        let (heads, head_dim, state, rank) =
            (cfg.n_heads, cfg.head_dim, cfg.d_state, cfg.mode.rank());

        if let Some(reset) = reset
            && reset.len() != batch
        {
            return Err(Error::shape(format!(
                "reset mask must hold one flag per environment: expected [{batch}], got {}",
                reset.shape()
            )));
        }

        if self.fused_step_applies(input) {
            return self.step_fused(input, cache, reset, None);
        }

        let mut conv_slot = Some(cache.conv.clone());
        let projected = self.project(input, conv_slot.as_mut(), reset, None)?;

        let squeeze = |v: &Var<R, E>, trailing: Vec<usize>| -> Result<Var<R, E>> {
            let mut dims = vec![batch, heads];
            dims.extend(trailing);
            v.reshape(dims)
        };

        let a_log = self.a_log.var(input);
        let d_skip = self.d_skip.as_ref().map(|d| d.var(input));
        let theta = projected
            .theta
            .as_ref()
            .map(|t| squeeze(t, vec![state / 2]))
            .transpose()?;

        let (y, ssm) = mamba3_step(
            &squeeze(&projected.x, vec![head_dim, rank])?,
            &squeeze(&projected.b, vec![state, rank])?,
            &squeeze(&projected.c, vec![state, rank])?,
            &squeeze(&projected.dt, vec![])?,
            &squeeze(&projected.lambda, vec![])?,
            &a_log,
            theta.as_ref(),
            d_skip.as_ref(),
            &cache.ssm,
            reset,
        )?;

        let y = y.reshape(vec![batch, 1, heads, head_dim, rank])?;
        let out = self.finish(&y, &projected.z)?;
        Ok((
            out,
            MixerCache {
                ssm,
                conv: conv_slot.flatten(),
            },
        ))
    }
}

impl<R: Runtime, E: FloatElem> Mamba3Mixer<R, E> {
    /// The beam step and one decoding step together: row `b` of `input`
    /// (`[batch, 1, d_model]`) continues row `parents[b]` of `cache`, which
    /// may hold any number of rows. The same values as gathering every
    /// tensor of the cache by `parents` and then calling
    /// [`step`](Self::step), but where the fused step applies the gather is
    /// folded into its kernels: no copy of the state is made. `parents` must
    /// carry a host copy ([`IdTensor::from_host`]); a parent at or past the
    /// cache's rows is [`Error::Shape`].
    pub fn step_from(
        &self,
        input: &Var<R, E>,
        cache: &MixerCache<R, E>,
        parents: &IdTensor<R>,
    ) -> Result<(Var<R, E>, MixerCache<R, E>)> {
        input.shape().expect_rank(3)?;
        if input.shape().dim(1) != 1 || input.shape().dim(0) != parents.len() {
            return Err(Error::shape(format!(
                "step_from: {} parents for an input of shape {}",
                parents.len(),
                input.shape()
            )));
        }
        let ids = parents.host().ok_or_else(|| {
            Error::shape("step_from: parents need a host copy (IdTensor::from_host)".to_string())
        })?;
        let cfg = &self.config;
        let per_row = cfg.n_heads * cfg.head_dim * cfg.d_state;
        let from = if per_row == 0 { 0 } else { cache.ssm.h.tensor().len() / per_row };
        if let Some(&bad) = ids.iter().find(|&&p| p as usize >= from) {
            return Err(Error::shape(format!(
                "step_from: parent {bad} is not below the {from} rows of the cache"
            )));
        }
        if self.fused_step_applies(input) && mixer_step_gather_supported(input.device()) {
            return self.step_fused(input, cache, None, Some(parents));
        }
        let take = |value: &Var<R, E>| -> Result<Var<R, E>> {
            let shape = value.shape().clone();
            let width = shape.num_elements() / from;
            let gathered = gather_rows(&value.tensor().reshape(vec![from, width])?, parents)?;
            let mut dims = shape.dims().to_vec();
            dims[0] = parents.len();
            Ok(Var::constant(gathered.reshape(dims)?))
        };
        let gathered = MixerCache {
            ssm: SsmState {
                h: take(&cache.ssm.h)?,
                last_u: take(&cache.ssm.last_u)?,
                angle: cache.ssm.angle.as_ref().map(take).transpose()?,
            },
            conv: cache.conv.as_ref().map(take).transpose()?,
        };
        self.step_masked(input, &gathered, None)
    }
}

impl<R: Runtime, E: FloatElem> Mamba3Mixer<R, E> {
    /// Whether [`Mamba3Mixer::step_fused`] can stand in for the composed step:
    /// nothing is being recorded (the fused kernels have no adjoint), and the
    /// layer is one of the shapes they cover.
    fn fused_step_applies(&self, input: &Var<R, E>) -> bool {
        fused_step_enabled()
            && !crate::autograd::grad_mode::is_enabled()
            && self.config.mode.rank() == 1
            && self.post_gate_norm.is_none()
            && self.conv.as_ref().is_none_or(|c| c.kernel_size() >= 2)
            && mixer_step_supported(input.device())
    }

    /// The layer's parameters in the form the fused step binds them.
    fn step_params(&self) -> Result<StepParams<R, E>> {
        let cfg = &self.config;
        let fixed_lambda = match (cfg.lambda_width() > 0, cfg.discretization.fixed_lambda()) {
            (true, _) => None,
            (false, Some(value)) => Some(value),
            (false, None) => {
                return Err(Error::config(
                    "learned trapezoidal discretization needs a lambda projection".to_string(),
                ));
            }
        };
        Ok(StepParams {
            conv: self
                .conv
                .as_ref()
                .map(|conv| (conv.weight().value(), conv.bias().map(|b| b.value()))),
            bc_bias: match (&self.b_bias, &self.c_bias) {
                (Some(b), Some(c)) => Some((b.value(), c.value())),
                _ => None,
            },
            bc_norm: self
                .bc_norm
                .as_ref()
                .map(|norm| (norm.weight().map(|w| w.value()), norm.eps())),
            dt_bias: self.dt_bias.value(),
            a_log: self.a_log.value(),
            d_skip: self.d_skip.as_ref().map(|d| d.value()),
            fixed_lambda,
            rotational: cfg.theta_width() > 0,
        })
    }

    /// The shape the fused step runs this layer at.
    fn step_shape(&self, batch: usize) -> MixerStepShape {
        let cfg = &self.config;
        MixerStepShape {
            batch,
            heads: cfg.n_heads,
            head_dim: cfg.head_dim,
            state: cfg.d_state,
            groups: cfg.n_groups,
        }
    }

    /// [`Mamba3Mixer::step_masked`] with everything between the two projections
    /// in three launches instead of about eighteen; the same values (K9).
    fn step_fused(
        &self,
        input: &Var<R, E>,
        cache: &MixerCache<R, E>,
        reset: Option<&Tensor<R, E>>,
        parents: Option<&IdTensor<R>>,
    ) -> Result<(Var<R, E>, MixerCache<R, E>)> {
        let cfg = &self.config;
        let batch = input.shape().dim(0);
        let device = input.device();
        // Rows of the carried state: under a beam, the previous step's.
        let per_row = cfg.n_heads * cfg.head_dim * cfg.d_state;
        let from = match parents {
            Some(_) if per_row > 0 => cache.ssm.h.tensor().len() / per_row,
            _ => batch,
        };

        let projected = {
            let _scope = crate::backend::tally_scope("mixer.project");
            self.in_proj.apply(input)?
        };

        let params = self.step_params()?;
        let history = self.conv.as_ref().map(|conv| match &cache.conv {
            Some(history) => history.tensor().clone(),
            None => conv.empty_history(from, device).tensor().clone(),
        });
        let angle = params.rotational.then(|| match &cache.ssm.angle {
            Some(angle) => angle.tensor().clone(),
            None => Tensor::zeros(vec![from, cfg.n_heads, cfg.d_state / 2], device),
        });

        let _scope = crate::backend::tally_scope("mixer.step");
        let step = mixer_step(
            self.step_shape(batch),
            MixerStepInputs {
                layer: params.layer(projected.tensor(), reset),
                history: history.as_ref(),
                angle: angle.as_ref(),
                h: cache.ssm.h.tensor(),
                last_u: cache.ssm.last_u.tensor(),
                parents,
            },
        )?;
        drop(_scope);

        let out = {
            let _scope = crate::backend::tally_scope("mixer.out");
            self.out_proj.apply(&Var::constant(step.y))?
        };
        Ok((
            out,
            MixerCache {
                ssm: SsmState {
                    h: Var::constant(step.h),
                    last_u: Var::constant(step.last_u),
                    angle: step.angle.map(Var::constant),
                },
                conv: step.history.map(Var::constant),
            },
        ))
    }

    /// Whether [`Mamba3Mixer::step_in_place`] covers this layer on `device`:
    /// the shapes the fused step covers, on a unidirectional mixer.
    ///
    /// This is the full per-call policy input: mode selection (the MS2
    /// [`steps_carries_in_place`](crate::models::ms2::decoder::Ms2Decoder::steps_carries_in_place)
    /// predicate and its preflight estimate) consults this, toggle included.
    pub fn step_in_place_supported(&self, device: &Device<R>) -> bool {
        fused_step_enabled() && self.step_in_place_shapes_supported(device)
    }

    /// The shape and backend coverage behind [`Mamba3Mixer::step_in_place`],
    /// WITHOUT the `MAMBA3_FUSED_STEP` policy toggle: what the runtime step
    /// itself enforces.
    ///
    /// The toggle is consumed once per generate call at mode selection and
    /// latched there (task F10 item A3); consulting it again inside every
    /// step would abort a latched in-place loop with an error when a hook
    /// flips it mid-call, even though the state's in-place buffers authorize
    /// the step. Shape and backend coverage still error exactly as before.
    fn step_in_place_shapes_supported(&self, device: &Device<R>) -> bool {
        !self.bidirectional
            && self.config.mode.rank() == 1
            && self.post_gate_norm.is_none()
            && self.conv.as_ref().is_none_or(|c| c.kernel_size() >= 2)
            && mixer_step_supported(device)
    }

    /// The zeroed state of [`Mamba3Mixer::step_in_place`] for `batch`
    /// sequences: what [`Mamba3Mixer::empty_cache`] is to [`Mamba3Mixer::step`].
    pub fn empty_step_buffers(&self, batch: usize, device: &Device<R>) -> MixerStepBuffers<R, E> {
        MixerStepBuffers::zeros(
            self.step_shape(batch),
            self.conv.as_ref().map_or(0, |c| c.kernel_size()),
            self.config.theta_width() > 0,
            device,
        )
    }

    /// One decoding step for `[batch, 1, d_model]` over a state that is only
    /// ever stepped: [`Mamba3Mixer::step`]'s output, with the state advanced
    /// where it lies instead of returned.
    ///
    /// For a loop that never reads, masks or copies the state between steps.
    /// On such a loop the step is bound by the state it moves, and this form
    /// moves a quarter of what the cached one does and allocates nothing
    /// (see [`crate::tensor::ops::mixer_step::mixer_step_in_place`]). Nothing
    /// may be recording, and the layer must pass
    /// [`Mamba3Mixer::step_in_place_supported`].
    pub fn step_in_place(
        &self,
        input: &Var<R, E>,
        buffers: &mut MixerStepBuffers<R, E>,
        reset: Option<&Tensor<R, E>>,
    ) -> Result<Var<R, E>> {
        input.shape().expect_rank(3)?;
        if input.shape().dim(1) != 1 {
            return Err(Error::shape(
                "step_in_place() expects a single position".to_string(),
            ));
        }
        // The policy toggle is NOT consulted here: mode selection latched it
        // (see `step_in_place_shapes_supported`), and the in-place buffers
        // in hand authorize this step. Shape and backend coverage still
        // refuse exactly as before.
        if crate::autograd::grad_mode::is_enabled()
            || !self.step_in_place_shapes_supported(input.device())
        {
            return Err(Error::config(
                "step_in_place() has no adjoint and covers the fused step's layers only: use step()"
                    .to_string(),
            ));
        }
        let batch = input.shape().dim(0);
        let projected = {
            let _scope = crate::backend::tally_scope("mixer.project");
            self.in_proj.apply(input)?
        };
        let params = self.step_params()?;
        let y = {
            let _scope = crate::backend::tally_scope("mixer.step");
            mixer_step_in_place(
                self.step_shape(batch),
                params.layer(projected.tensor(), reset),
                buffers,
            )?
        };
        let _scope = crate::backend::tally_scope("mixer.out");
        self.out_proj.apply(&Var::constant(y))
    }

    /// Whether [`Mamba3Mixer::step_carry`] covers this layer on `device`:
    /// the in-place step's layers, on a device with a binding for the
    /// parents, with the fused step switched on.
    pub fn step_carry_supported(&self, device: &Device<R>) -> bool {
        fused_step_enabled()
            && self.step_in_place_shapes_supported(device)
            && mixer_step_gather_supported(device)
    }

    /// The zeroed carry of [`Mamba3Mixer::step_carry`] for `batch` sequences.
    pub fn empty_step_carry(&self, batch: usize, device: &Device<R>) -> MixerStepCarry<R, E> {
        MixerStepCarry::zeros(
            self.step_shape(batch),
            self.conv.as_ref().map_or(0, |c| c.kernel_size()),
            self.config.theta_width() > 0,
            device,
        )
    }

    /// One decoding step for `[batch, 1, d_model]` over a [`MixerStepCarry`]:
    /// [`Mamba3Mixer::step`]'s output and the advanced state, which keeps the
    /// previous outer product as its factors, so the step moves half the
    /// state memory. With `parents`, row `b` continues row `parents[b]` of
    /// `carry` (host ids, as in [`Mamba3Mixer::step_from`]). Nothing may be
    /// recording, and the layer must pass the shape checks of
    /// [`Mamba3Mixer::step_carry_supported`] (the policy toggle is read when
    /// the carry is chosen, not here).
    pub fn step_carry(
        &self,
        input: &Var<R, E>,
        carry: &MixerStepCarry<R, E>,
        parents: Option<&IdTensor<R>>,
    ) -> Result<(Var<R, E>, MixerStepCarry<R, E>)> {
        input.shape().expect_rank(3)?;
        if input.shape().dim(1) != 1 {
            return Err(Error::shape("step_carry() expects a single position".to_string()));
        }
        if crate::autograd::grad_mode::is_enabled()
            || !self.step_in_place_shapes_supported(input.device())
            || !mixer_step_gather_supported(input.device())
        {
            return Err(Error::config(
                "step_carry() has no adjoint and covers the fused step's layers only: use step()"
                    .to_string(),
            ));
        }
        let batch = input.shape().dim(0);
        let projected = {
            let _scope = crate::backend::tally_scope("mixer.project");
            self.in_proj.apply(input)?
        };
        let params = self.step_params()?;
        let (y, next) = {
            let _scope = crate::backend::tally_scope("mixer.step");
            mixer_step_carry(
                self.step_shape(batch),
                params.layer(projected.tensor(), None),
                carry,
                parents,
            )?
        };
        let _scope = crate::backend::tally_scope("mixer.out");
        Ok((self.out_proj.apply(&Var::constant(y))?, next))
    }
}

/// A mixer's parameters as tensors, for the fused step to borrow.
struct StepParams<R: Runtime, E: FloatElem> {
    conv: Option<(Tensor<R, E>, Option<Tensor<R, E>>)>,
    bc_bias: Option<(Tensor<R, E>, Tensor<R, E>)>,
    bc_norm: Option<(Option<Tensor<R, E>>, f32)>,
    dt_bias: Tensor<R, E>,
    a_log: Tensor<R, E>,
    d_skip: Option<Tensor<R, E>>,
    fixed_lambda: Option<f32>,
    rotational: bool,
}

impl<R: Runtime, E: FloatElem> StepParams<R, E> {
    fn layer<'a>(
        &'a self,
        proj: &'a Tensor<R, E>,
        reset: Option<&'a Tensor<R, E>>,
    ) -> MixerStepLayer<'a, R, E> {
        MixerStepLayer {
            proj,
            conv: self.conv.as_ref().map(|(w, b)| (w, b.as_ref())),
            bc_bias: self.bc_bias.as_ref().map(|(b, c)| (b, c)),
            bc_norm: self
                .bc_norm
                .as_ref()
                .map(|(gain, eps)| (gain.as_ref(), *eps)),
            dt_bias: &self.dt_bias,
            a_log: &self.a_log,
            d_skip: self.d_skip.as_ref(),
            fixed_lambda: self.fixed_lambda,
            rotational: self.rotational,
            reset,
        }
    }
}

impl<R: Runtime, E: FloatElem> Module<R, E> for Mamba3Mixer<R, E> {
    fn visit(&self, visitor: &mut ModuleVisitor<'_, R, E>) {
        visitor.child("in_proj", &self.in_proj);
        visitor.child("out_proj", &self.out_proj);
        if let Some(conv) = &self.conv {
            visitor.child("conv", conv);
        }
        visitor.param("dt_bias", &self.dt_bias);
        visitor.param("a_log", &self.a_log);
        if let Some(d) = &self.d_skip {
            visitor.param("d", d);
        }
        if let Some(b) = &self.b_bias {
            visitor.param("b_bias", b);
        }
        if let Some(c) = &self.c_bias {
            visitor.param("c_bias", c);
        }
        if let Some(n) = &self.bc_norm {
            visitor.child("bc_norm", n);
        }
        if let Some(n) = &self.post_gate_norm {
            visitor.child("post_gate_norm", n);
        }
    }
}

impl<R: Runtime, E: FloatElem> Layer<R, E> for Mamba3Mixer<R, E> {
    fn forward(&self, input: &Var<R, E>) -> Result<Var<R, E>> {
        self.apply(input)
    }
}

/// Configuration for [`Mamba3Block`].
#[derive(Debug, Clone)]
pub struct Mamba3BlockConfig {
    mixer: Mamba3MixerConfig,
    norm_eps: f32,
    residual: bool,
}

impl Mamba3BlockConfig {
    /// A pre-norm residual block around a Mamba-3 mixer.
    pub fn new(ssm: SsmConfig) -> Self {
        Self {
            mixer: Mamba3MixerConfig::new(ssm),
            norm_eps: 1e-5,
            residual: true,
        }
    }

    /// Access the mixer configuration for further customisation.
    pub fn mixer(mut self, f: impl FnOnce(Mamba3MixerConfig) -> Mamba3MixerConfig) -> Self {
        self.mixer = f(self.mixer);
        self
    }

    /// Normalisation epsilon.
    pub fn with_norm_eps(mut self, eps: f32) -> Self {
        self.norm_eps = eps;
        self
    }

    /// Disable the residual connection (used when an outer stack owns it).
    pub fn with_residual(mut self, residual: bool) -> Self {
        self.residual = residual;
        self
    }

    /// Instantiate on a device.
    pub fn init<R: Runtime, E: FloatElem>(
        &self,
        device: &Device<R>,
        rng: &mut Rng,
    ) -> Result<Mamba3Block<R, E>> {
        Ok(Mamba3Block {
            norm: RmsNormConfig::new(self.mixer.ssm().d_model)
                .with_eps(self.norm_eps)
                .init(device, rng),
            mixer: self.mixer.init(device, rng)?,
            residual: self.residual,
        })
    }
}

/// `x + mixer(norm(x))`.
pub struct Mamba3Block<R: Runtime, E: FloatElem> {
    norm: RmsNorm<R, E>,
    mixer: Mamba3Mixer<R, E>,
    residual: bool,
}

impl<R: Runtime, E: FloatElem> core::fmt::Debug for Mamba3Block<R, E> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Mamba3Block({:?})", self.mixer)
    }
}

impl<R: Runtime, E: FloatElem> Mamba3Block<R, E> {
    /// The mixer inside.
    pub fn mixer(&self) -> &Mamba3Mixer<R, E> {
        &self.mixer
    }

    /// Apply the block.
    pub fn apply(&self, input: &Var<R, E>) -> Result<Var<R, E>> {
        let out = self.mixer.apply(&self.norm.apply(input)?)?;
        if self.residual {
            input.add(&out)
        } else {
            Ok(out)
        }
    }

    /// Apply over a window, carrying state.
    pub fn apply_with_state(
        &self,
        input: &Var<R, E>,
        cache: Option<&MixerCache<R, E>>,
    ) -> Result<Windowed<R, E>> {
        self.apply_with_state_masked(input, cache, None)
    }

    /// Apply over a window containing episode boundaries.
    ///
    /// See [`Mamba3Mixer::apply_with_state_masked`]. The residual path is
    /// per-position and so needs no cut of its own.
    pub fn apply_with_state_masked(
        &self,
        input: &Var<R, E>,
        cache: Option<&MixerCache<R, E>>,
        reset: Option<&Tensor<R, E>>,
    ) -> Result<Windowed<R, E>> {
        let (out, state) =
            self.mixer
                .apply_with_state_masked(&self.norm.apply(input)?, cache, reset)?;
        let out = if self.residual { input.add(&out)? } else { out };
        Ok((out, state))
    }

    /// One decoding step.
    pub fn step(
        &self,
        input: &Var<R, E>,
        cache: &MixerCache<R, E>,
    ) -> Result<(Var<R, E>, MixerCache<R, E>)> {
        self.step_masked(input, cache, None)
    }

    /// One decoding step whose row `b` continues row `parents[b]` of
    /// `cache`; see [`Mamba3Mixer::step_from`].
    pub fn step_from(
        &self,
        input: &Var<R, E>,
        cache: &MixerCache<R, E>,
        parents: &IdTensor<R>,
    ) -> Result<(Var<R, E>, MixerCache<R, E>)> {
        let (out, state) = self
            .mixer
            .step_from(&self.norm.apply(input)?, cache, parents)?;
        let out = if self.residual { input.add(&out)? } else { out };
        Ok((out, state))
    }

    /// Whether [`Mamba3Block::step_carry`] covers this block on `device`.
    pub fn step_carry_supported(&self, device: &Device<R>) -> bool {
        self.mixer.step_carry_supported(device)
    }

    /// The zeroed carry of [`Mamba3Block::step_carry`].
    pub fn empty_step_carry(&self, batch: usize, device: &Device<R>) -> MixerStepCarry<R, E> {
        self.mixer.empty_step_carry(batch, device)
    }

    /// One decoding step over a carry; see [`Mamba3Mixer::step_carry`].
    pub fn step_carry(
        &self,
        input: &Var<R, E>,
        carry: &MixerStepCarry<R, E>,
        parents: Option<&IdTensor<R>>,
    ) -> Result<(Var<R, E>, MixerStepCarry<R, E>)> {
        let (out, next) = self
            .mixer
            .step_carry(&self.norm.apply(input)?, carry, parents)?;
        let out = if self.residual { input.add(&out)? } else { out };
        Ok((out, next))
    }

    /// Whether [`Mamba3Block::step_in_place`] covers this block on `device`.
    pub fn step_in_place_supported(&self, device: &Device<R>) -> bool {
        self.mixer.step_in_place_supported(device)
    }

    /// The zeroed state of [`Mamba3Block::step_in_place`].
    pub fn empty_step_buffers(&self, batch: usize, device: &Device<R>) -> MixerStepBuffers<R, E> {
        self.mixer.empty_step_buffers(batch, device)
    }

    /// One decoding step over a state that is only ever stepped.
    ///
    /// See [`Mamba3Mixer::step_in_place`].
    pub fn step_in_place(
        &self,
        input: &Var<R, E>,
        buffers: &mut MixerStepBuffers<R, E>,
    ) -> Result<Var<R, E>> {
        let out = self
            .mixer
            .step_in_place(&self.norm.apply(input)?, buffers, None)?;
        if self.residual {
            input.add(&out)
        } else {
            Ok(out)
        }
    }

    /// One decoding step that first clears terminated environments' state.
    ///
    /// See [`Mamba3Mixer::step_masked`].
    pub fn step_masked(
        &self,
        input: &Var<R, E>,
        cache: &MixerCache<R, E>,
        reset: Option<&Tensor<R, E>>,
    ) -> Result<(Var<R, E>, MixerCache<R, E>)> {
        let (out, state) = self
            .mixer
            .step_masked(&self.norm.apply(input)?, cache, reset)?;
        let out = if self.residual { input.add(&out)? } else { out };
        Ok((out, state))
    }

    /// A zeroed cache.
    pub fn empty_cache(&self, batch: usize, device: &Device<R>) -> MixerCache<R, E> {
        self.mixer.empty_cache(batch, device)
    }
}

impl<R: Runtime, E: FloatElem> Module<R, E> for Mamba3Block<R, E> {
    fn visit(&self, visitor: &mut ModuleVisitor<'_, R, E>) {
        visitor.child("norm", &self.norm);
        visitor.child("mixer", &self.mixer);
    }
}

impl<R: Runtime, E: FloatElem> Layer<R, E> for Mamba3Block<R, E> {
    fn forward(&self, input: &Var<R, E>) -> Result<Var<R, E>> {
        self.apply(input)
    }
}
