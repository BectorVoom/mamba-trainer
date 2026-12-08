//! Motif decoder with the completion model's conditioning encoders.
//!
//! [`motif`](super::motif) defines the motif alphabet and its stack machine;
//! the first decoder built on it (`examples/ms2_motif_decoder.rs --arch
//! prefix`) fed the formula and the fingerprint to a plain sequence model as
//! a token prefix, so everything it knew of them had to survive in the
//! recurrent state. [`MotifModel`] is the same alphabet behind the
//! conditioning path the atom-level
//! [`CompletionModel`](super::completion_model::CompletionModel) uses:
//!
//! * the fingerprint goes through the same
//!   [`FingerprintEncoder`] (a permutation-invariant set encoder) and the
//!   fragment peaks, adduct and neutral mass through the same
//!   [`SpectrumEncoder`];
//! * their token states form a memory, headed by one row made from the
//!   formula embedding plus both pooled vectors;
//! * every decoder layer is a [`Mamba3Block`] followed by residual
//!   cross-attention into that memory, and the pooled row is also added to
//!   every input position.
//!
//! What it does not have, because the alphabet does not need them: the
//! atom-level decoder's factored heads, pointer head and atom memory (an
//! attachment names its atom by a token), its substructure-pattern encoder
//! and its per-step progress features.

use cubecl_runtime::runtime::Runtime;

use crate::autograd::{Var, cat};
use crate::backend::{Device, FloatElem};
use crate::error::{Error, Result};
use crate::models::mamba3::{Mamba3Block, Mamba3BlockConfig, MixerCache};
use crate::nn::init::Initializer;
use crate::nn::linear::{Linear, LinearConfig};
use crate::nn::module::{Module, ModuleVisitor};
use crate::nn::norm::{RmsNorm, RmsNormConfig};
use crate::nn::param::Param;
use crate::ssm::SsmConfig;
use crate::tensor::ops::index::{IdTensor, check_gather_ids, gather_rows};
use crate::tensor::ops::mixer_step::MixerStepCarry;
use crate::tensor::ops::random::Rng;
use crate::tensor::Tensor;

use super::completion_fingerprint::{
    FINGERPRINT_BITS, FINGERPRINT_SLOTS, FingerprintBatch, FingerprintEncoder,
    FingerprintEncoderConfig,
};
use super::completion_spectrum::{SpectrumBatch, SpectrumEncoder};
use super::motif::{Formula, MOTIF_STEP_FEATURES, MotifMachine, MotifVocab, PAD};

/// Scale of the formula counts before the formula network.
const FORMULA_SCALE: f32 = 1.0 / 32.0;

static FUSED_ATTENTION: core::sync::atomic::AtomicI8 = core::sync::atomic::AtomicI8::new(-1);

/// Whether teacher-forced cross-attention runs through
/// [`Var::ms2_attention`] (two launches forward, three back, no head
/// permutes) rather than the composed `permute`/`matmul_nt`/`masked_softmax`
/// chain. Both compute the same value. Off by default: at d_model 320, 7
/// layers, batch 128 on the Radeon (wgpu) the fused step ran at 0.76-0.82
/// steps/s against 0.95-1.06 for the chain, because the lane-per-output
/// kernels (context 6.3 ms, key/value gradient 11 ms, weights 7.2 ms per
/// launch) cost more than the tiled batched products plus the permutes and
/// softmax they remove; a shared-memory-tiled form would be needed to win.
/// `MAMBA3_FUSED_ATTENTION=1` or [`set_fused_attention`]`(true)` turns it on.
fn fused_attention_enabled() -> bool {
    use core::sync::atomic::Ordering;
    match FUSED_ATTENTION.load(Ordering::Relaxed) {
        -1 => {
            let on = std::env::var("MAMBA3_FUSED_ATTENTION").as_deref() == Ok("1");
            FUSED_ATTENTION.store(on as i8, Ordering::Relaxed);
            on
        }
        flag => flag == 1,
    }
}

/// Choose whether the fused teacher-forced attention is used; both paths
/// compute the same value (off by default, see [`fused_attention_enabled`]).
pub fn set_fused_attention(on: bool) {
    FUSED_ATTENTION.store(on as i8, core::sync::atomic::Ordering::Relaxed);
}

/// Shape of a [`MotifModel`].
#[derive(Clone, Debug)]
pub struct MotifModelConfig {
    /// Output ids ([`Layout::n_out`](super::motif::Layout::n_out)).
    pub n_out: usize,
    /// Residual width.
    pub d_model: usize,
    /// Decoder layers.
    pub layers: usize,
    /// Cross-attention heads (must divide `d_model`).
    pub attention_heads: usize,
    /// State size of the Mamba blocks.
    pub d_state: usize,
    /// Longest target sequence (rows of the position table).
    pub max_tokens: usize,
    /// Fingerprint token slots of the memory.
    pub fingerprint_slots: usize,
    /// Fingerprint bit vocabulary size (`4096` legacy, `12858` non-PubChem multi-FP).
    pub fingerprint_bits: usize,
    /// Whether signed ON (`1..=8`) and confident OFF (`9..=16`) buckets are enabled.
    pub signed_fp_buckets: bool,
    /// Whether non-PubChem fingerprint-family embeddings (`1..=7`) are added.
    pub fp_family_emb: bool,
    /// Multi-head self-attention heads inside `FingerprintEncoder` (`0` = legacy mean-pool).
    pub fp_attention_heads: usize,
    /// Whether per-step dynamic state tracking (remaining-formula + unsatisfied-FP residual) is enabled.
    pub step_state: bool,
    /// Number of lossless dense multi-family FP memory tokens (`0` = disabled).
    pub dense_fp_tokens: usize,
    /// Hidden width of the lossless dense multi-family FP projection (`384` default).
    pub dense_fp_hidden: usize,
    /// Peak slots of the memory; 0 builds no spectrum encoder.
    pub spectrum_slots: usize,
    /// Initialisation seed.
    pub seed: u64,
}

impl Default for MotifModelConfig {
    fn default() -> Self {
        Self {
            n_out: 64,
            d_model: 128,
            layers: 4,
            attention_heads: 4,
            d_state: 16,
            max_tokens: 128,
            fingerprint_slots: FINGERPRINT_SLOTS,
            fingerprint_bits: FINGERPRINT_BITS,
            signed_fp_buckets: false,
            fp_family_emb: false,
            fp_attention_heads: 0,
            step_state: false,
            dense_fp_tokens: 0,
            dense_fp_hidden: 384,
            spectrum_slots: 0,
            seed: 1,
        }
    }
}

/// Lossless dense multi-family fingerprint encoder mapping all `fingerprint_bits`
/// prior-centered posterior excesses `p - pi` (`[-1, 1]`) into `dense_fp_tokens`
/// cross-attention memory states plus a context vector residual.
struct DenseFpEncoder<R: Runtime, E: FloatElem> {
    fc1: Linear<R, E>,
    norm1: RmsNorm<R, E>,
    fc_ctx: Linear<R, E>,
    fc_mem: Linear<R, E>,
    norm_mem: RmsNorm<R, E>,
    tokens: usize,
    fp_bits: usize,
}

impl<R: Runtime, E: FloatElem> Module<R, E> for DenseFpEncoder<R, E> {
    fn visit(&self, visitor: &mut ModuleVisitor<'_, R, E>) {
        visitor.child("fc1", &self.fc1);
        visitor.child("norm1", &self.norm1);
        visitor.child("fc_ctx", &self.fc_ctx);
        visitor.child("fc_mem", &self.fc_mem);
        visitor.child("norm_mem", &self.norm_mem);
    }
}

/// Per-step dynamic state conditioner: remaining-formula + unsatisfied-fingerprint residual.
struct MotifStepConditioner<R: Runtime, E: FloatElem> {
    step_in: Linear<R, E>,
    step_out: Linear<R, E>,
    unsat_proj: Linear<R, E>,
}

impl<R: Runtime, E: FloatElem> Module<R, E> for MotifStepConditioner<R, E> {
    fn visit(&self, visitor: &mut ModuleVisitor<'_, R, E>) {
        visitor.child("step_in", &self.step_in);
        visitor.child("step_out", &self.step_out);
        visitor.child("unsat_proj", &self.unsat_proj);
    }
}

impl MotifModelConfig {
    /// Width of the head: `n_out` rounded up to a multiple of 64 so its product uses the block matmul kernels.
    pub fn n_out_padded(&self) -> usize {
        self.n_out.div_ceil(64) * 64
    }
}

/// One decoder layer: the block, then cross-attention into the memory.
struct MotifLayer<R: Runtime, E: FloatElem> {
    mixer: Mamba3Block<R, E>,
    norm: RmsNorm<R, E>,
    q: Linear<R, E>,
    k: Linear<R, E>,
    v: Linear<R, E>,
    o: Linear<R, E>,
}

impl<R: Runtime, E: FloatElem> Module<R, E> for MotifLayer<R, E> {
    fn visit(&self, visitor: &mut ModuleVisitor<'_, R, E>) {
        visitor.child("mixer", &self.mixer);
        visitor.child("norm", &self.norm);
        visitor.child("q", &self.q);
        visitor.child("k", &self.k);
        visitor.child("v", &self.v);
        visitor.child("o", &self.o);
    }
}

/// The encoded conditioning of a batch of queries.
pub struct MotifConditioning<R: Runtime, E: FloatElem> {
    /// `[B, d]`: formula embedding plus the pooled fingerprint and spectrum.
    pub context: Var<R, E>,
    /// `[B, 1 + slots, d]`: the context row, then fingerprint token states,
    /// then peak states.
    pub memory: Var<R, E>,
    /// `[B, 1 + slots]` validity of the memory rows.
    pub mask: Tensor<R, E>,
    /// `[B, fp_slots, d]` encoded fingerprint token states for dynamic unsatisfied-FP pooling.
    pub fp_states: Var<R, E>,
    /// Query formulas (`len == B`).
    pub formulas: Vec<Formula>,
    /// Host fingerprint token ids (`[B * fp_slots]`).
    pub fp_token_ids: Vec<u32>,
    /// Host fingerprint bucket ids (`[B * fp_slots]`).
    pub fp_bucket_ids: Vec<u32>,
    /// Slots per query in `fp_states`.
    pub fp_slots: usize,
}

/// The decoder blocks' recurrent state, one entry per layer.
enum LayerStates<R: Runtime, E: FloatElem> {
    /// The factored carry of [`Mamba3Block::step_carry`], where every layer
    /// covers it: half the state memory per step.
    Carry(Vec<MixerStepCarry<R, E>>),
    /// The general cache of [`Mamba3Block::step`].
    Cache(Vec<MixerCache<R, E>>),
}

/// Decoding state of one query's beam: every row shares the query's memory.
pub struct MotifStepState<R: Runtime, E: FloatElem> {
    caches: LayerStates<R, E>,
    /// Per layer, unsplit keys `[1, m, d]` and values `[1, m, d]`.
    keys: Vec<Tensor<R, E>>,
    values: Vec<Tensor<R, E>>,
    mask: Vec<f32>,
    mask_dev: Tensor<R, E>,
    context: Var<R, E>,
    fp_states: Tensor<R, E>,
    formulas: Vec<Formula>,
    fp_token_ids: Vec<Vec<u32>>,
    fp_bucket_ids: Vec<Vec<u32>>,
    fp_slots: usize,
    position: usize,
    rows: usize,
    /// A beam step not yet applied to `caches`: live row `i` continues row
    /// `parents[i]` of the caches (host ids, uploaded once). The next
    /// [`MotifModel::step`] reads each row's state through it, so the caches
    /// are never copied for the beam.
    parents: Option<(Vec<u32>, IdTensor<R>)>,
    /// Queries decoded together ([`MotifModel::start_groups`]): the keys,
    /// values, mask and context hold one row each, and the live rows are
    /// `groups` blocks of `rows / groups`, block `b` reading query `b`.
    groups: usize,
}

impl<R: Runtime, E: FloatElem> MotifStepState<R, E> {
    /// Live rows.
    pub fn rows(&self) -> usize {
        self.rows
    }
}

/// The motif decoder with conditioning encoders (see the module docs).
pub struct MotifModel<R: Runtime, E: FloatElem> {
    /// `[n_out + 1, d]`: one row per output id, then the start row.
    token_emb: Param<R, E>,
    /// `[max_tokens, d]` position table.
    pos_emb: Param<R, E>,
    formula_in: Linear<R, E>,
    formula_out: Linear<R, E>,
    fingerprint: FingerprintEncoder<R, E>,
    spectrum: Option<SpectrumEncoder<R, E>>,
    memory_in: Linear<R, E>,
    layers: Vec<MotifLayer<R, E>>,
    norm_f: RmsNorm<R, E>,
    head: Linear<R, E>,
    step_cond: Option<MotifStepConditioner<R, E>>,
    dense_fp: Option<DenseFpEncoder<R, E>>,
    config: MotifModelConfig,
}

impl<R: Runtime, E: FloatElem> Module<R, E> for MotifModel<R, E> {
    fn visit(&self, visitor: &mut ModuleVisitor<'_, R, E>) {
        visitor.param("token_emb", &self.token_emb);
        visitor.param("pos_emb", &self.pos_emb);
        visitor.child("formula_in", &self.formula_in);
        visitor.child("formula_out", &self.formula_out);
        visitor.child("fingerprint", &self.fingerprint);
        if let Some(spectrum) = &self.spectrum {
            visitor.child("spectrum", spectrum);
        }
        visitor.child("memory_in", &self.memory_in);
        for (l, layer) in self.layers.iter().enumerate() {
            visitor.child_at("layer", l, layer);
        }
        visitor.child("norm_f", &self.norm_f);
        visitor.child("head", &self.head);
        if let Some(step_cond) = &self.step_cond {
            visitor.child("step_cond", step_cond);
        }
        if let Some(dense_fp) = &self.dense_fp {
            visitor.child("dense_fp", dense_fp);
        }
    }
}

impl<R: Runtime, E: FloatElem> MotifModel<R, E> {
    /// Build the model. [`Error::Config`] for a zero size or an attention
    /// head count that does not divide `d_model`.
    pub fn init(config: &MotifModelConfig, device: &Device<R>) -> Result<Self> {
        let d = config.d_model;
        if d == 0
            || config.n_out == 0
            || config.layers == 0
            || config.max_tokens == 0
            || config.attention_heads == 0
            || !d.is_multiple_of(config.attention_heads)
        {
            return Err(Error::config(format!("MotifModel::init: bad shape {config:?}")));
        }
        let mut rng = Rng::seeded(config.seed);
        let table = |rows: usize, rng: &mut Rng| -> Param<R, E> {
            Param::new(
                Initializer::Normal {
                    mean: 0.0,
                    std: 0.02,
                }
                .init(vec![rows, d], device, rng),
            )
        };
        let token_emb = table(config.n_out + 1, &mut rng);
        let pos_emb = table(config.max_tokens, &mut rng);
        // The atom-level decoder's block: four 64-wide heads at width 128.
        let heads = (2 * d / 64).max(1);
        let ssm = SsmConfig {
            d_model: d,
            n_heads: heads,
            head_dim: 64,
            d_state: config.d_state,
            n_groups: heads,
            chunk_size: 64,
            ..SsmConfig::default()
        };
        let mut layers = Vec::with_capacity(config.layers);
        for _ in 0..config.layers {
            layers.push(MotifLayer {
                mixer: Mamba3BlockConfig::new(ssm.clone()).init(device, &mut rng)?,
                norm: RmsNormConfig::new(d).init(device, &mut rng),
                q: LinearConfig::new(d, d).with_bias(false).init(device, &mut rng),
                k: LinearConfig::new(d, d).with_bias(false).init(device, &mut rng),
                v: LinearConfig::new(d, d).with_bias(false).init(device, &mut rng),
                o: LinearConfig::new(d, d).with_bias(false).init(device, &mut rng),
            });
        }
        let fp_cfg = FingerprintEncoderConfig {
            d_model: d,
            fingerprint_bits: config.fingerprint_bits.max(1),
            signed_buckets: config.signed_fp_buckets,
            use_family_emb: config.fp_family_emb,
            attention_heads: config.fp_attention_heads,
        };
        let formula_in = LinearConfig::new(10, d).init(device, &mut rng);
        let formula_out = LinearConfig::new(d, d).init(device, &mut rng);
        let fingerprint = FingerprintEncoder::init_with(&fp_cfg, device, &mut rng)?;
        let spectrum = (config.spectrum_slots > 0)
            .then(|| SpectrumEncoder::init(d, device, &mut rng));
        let memory_in = LinearConfig::new(d, d).init(device, &mut rng);
        let norm_f = RmsNormConfig::new(d).init(device, &mut rng);
        let head = LinearConfig::new(d, config.n_out_padded()).init(device, &mut rng);
        // Built after `head` so models with `step_state == false` preserve exact
        // RNG draws and parameter names of pre-step-state checkpoints.
        let step_cond = config.step_state.then(|| MotifStepConditioner {
            step_in: LinearConfig::new(MOTIF_STEP_FEATURES, d).init(device, &mut rng),
            step_out: LinearConfig::new(d, d)
                .with_initializer(Initializer::Normal {
                    mean: 0.0,
                    std: 0.02,
                })
                .init(device, &mut rng),
            unsat_proj: LinearConfig::new(d, d)
                .with_initializer(Initializer::Normal {
                    mean: 0.0,
                    std: 0.02,
                })
                .init(device, &mut rng),
        });
        let dense_fp = (config.dense_fp_tokens > 0).then(|| {
            let h_dim = config.dense_fp_hidden.max(64);
            let fp_w = config.fingerprint_bits.max(1);
            let k_tok = config.dense_fp_tokens;
            DenseFpEncoder {
                fc1: LinearConfig::new(fp_w, h_dim).init(device, &mut rng),
                norm1: RmsNormConfig::new(h_dim).init(device, &mut rng),
                fc_ctx: LinearConfig::new(h_dim, d)
                    .with_initializer(Initializer::Normal {
                        mean: 0.0,
                        std: 0.02,
                    })
                    .init(device, &mut rng),
                fc_mem: LinearConfig::new(h_dim, k_tok * d)
                    .with_initializer(Initializer::Normal {
                        mean: 0.0,
                        std: 0.02,
                    })
                    .init(device, &mut rng),
                norm_mem: RmsNormConfig::new(d).init(device, &mut rng),
                tokens: k_tok,
                fp_bits: fp_w,
            }
        });
        Ok(Self {
            token_emb,
            pos_emb,
            formula_in,
            formula_out,
            fingerprint,
            spectrum,
            memory_in,
            layers,
            norm_f,
            head,
            step_cond,
            dense_fp,
            config: config.clone(),
        })
    }

    /// The configuration the model was built with.
    pub fn config(&self) -> &MotifModelConfig {
        &self.config
    }

    /// The id of the start row: the input at position 0.
    pub fn start_token(&self) -> u32 {
        self.config.n_out as u32
    }

    /// Encode the conditioning of `formulas.len()` queries. `fingerprints`
    /// must hold that many queries of `fingerprint_slots` slots; `spectra`
    /// likewise for a model with a spectrum encoder (`None` encodes no
    /// evidence, which contributes exact zeros) and is refused by a model
    /// without one when it carries evidence. No device read.
    pub fn encode(
        &self,
        formulas: &[Formula],
        fingerprints: &FingerprintBatch,
        spectra: Option<&SpectrumBatch>,
        device: &Device<R>,
    ) -> Result<MotifConditioning<R, E>> {
        self.encode_with_dense(formulas, fingerprints, None, spectra, device)
    }

    /// Encode conditioning with optional lossless dense prior-centered fingerprint
    /// matrix `(flat_centered, present)` (`[B * fp_bits]` and `[B]`).
    pub fn encode_with_dense(
        &self,
        formulas: &[Formula],
        fingerprints: &FingerprintBatch,
        dense_fp_input: Option<(&[f32], &[f32])>,
        spectra: Option<&SpectrumBatch>,
        device: &Device<R>,
    ) -> Result<MotifConditioning<R, E>> {
        let b = formulas.len();
        let d = self.config.d_model;
        if b == 0
            || fingerprints.queries != b
            || fingerprints.slots != self.config.fingerprint_slots
        {
            return Err(Error::config(format!(
                "MotifModel::encode: {b} formulas, fingerprint batch of {} queries and {} slots (model has {})",
                fingerprints.queries, fingerprints.slots, self.config.fingerprint_slots
            )));
        }
        let counts: Vec<f32> = formulas
            .iter()
            .flat_map(|formula| formula.iter().map(|&c| f32::from(c) * FORMULA_SCALE))
            .collect();
        let counts = Var::constant(Tensor::<R, E>::from_f32(&counts, vec![b, 10], device)?);
        let mut g = self
            .formula_out
            .apply(&self.formula_in.apply(&counts)?.silu()?)?;
        let (h_fp, valid_fp) = self.fingerprint.encode_states(fingerprints, device)?;
        // `g + pooled`, the accumulator first, as the completion model does.
        g = g.add(
            &self
                .fingerprint
                .encode_pooled_from_states(&h_fp, &valid_fp, device)?,
        )?;
        let fp_states = h_fp.clone();
        let mut memory_parts = vec![h_fp];
        let mut mask_parts = vec![valid_fp];
        if let Some(enc) = &self.dense_fp {
            match dense_fp_input {
                Some((flat_x, present)) => {
                    if flat_x.len() != b * enc.fp_bits || present.len() != b {
                        return Err(Error::config(format!(
                            "MotifModel::encode_with_dense: dense_fp len {} / present {} != ({b}, {})",
                            flat_x.len(),
                            present.len(),
                            enc.fp_bits
                        )));
                    }
                    let x_var = Var::constant(Tensor::<R, E>::from_f32(
                        flat_x,
                        vec![b, enc.fp_bits],
                        device,
                    )?);
                    let pres_ctx = Var::constant(Tensor::<R, E>::from_f32(
                        present,
                        vec![b, 1],
                        device,
                    )?);
                    let h = enc.norm1.apply(&enc.fc1.apply(&x_var)?.silu()?)?;
                    let ctx_d = enc.fc_ctx.apply(&h)?.mul(&pres_ctx)?;
                    g = g.add(&ctx_d)?;
                    let mem_d = enc
                        .norm_mem
                        .apply(&enc.fc_mem.apply(&h)?.reshape(vec![b, enc.tokens, d])?)?;
                    let mut valid_vec = Vec::with_capacity(b * enc.tokens);
                    for &p in present {
                        let v = if p > 0.0 { 1.0f32 } else { 0.0f32 };
                        valid_vec.extend(std::iter::repeat_n(v, enc.tokens));
                    }
                    memory_parts.push(mem_d);
                    mask_parts.push(Tensor::<R, E>::from_f32(
                        &valid_vec,
                        vec![b, enc.tokens],
                        device,
                    )?);
                }
                None => {
                    memory_parts.push(Var::constant(Tensor::<R, E>::zeros(
                        vec![b, enc.tokens, d],
                        device,
                    )));
                    mask_parts.push(Tensor::<R, E>::zeros(vec![b, enc.tokens], device));
                }
            }
        }
        match (&self.spectrum, spectra) {
            (Some(encoder), spectra) => {
                let empty;
                let batch = match spectra {
                    Some(batch) => batch,
                    None => {
                        empty = SpectrumBatch::empty(b, self.config.spectrum_slots)?;
                        &empty
                    }
                };
                if batch.queries != b || batch.slots != self.config.spectrum_slots {
                    return Err(Error::config(format!(
                        "MotifModel::encode: spectrum batch of {} queries and {} slots for {b} queries and {} slots",
                        batch.queries, batch.slots, self.config.spectrum_slots
                    )));
                }
                let encoded = encoder.encode(batch, device)?;
                g = g.add(&encoded.pooled)?;
                memory_parts.push(encoded.states);
                mask_parts.push(encoded.valid);
            }
            (None, Some(batch)) if batch.present.iter().any(|&v| v != 0.0) => {
                return Err(Error::config(
                    "MotifModel::encode: spectral evidence for a model without a spectrum encoder"
                        .to_string(),
                ));
            }
            (None, _) => {}
        }
        let mut memory_all = vec![self.memory_in.apply(&g)?.unsqueeze(1)?];
        memory_all.extend(memory_parts);
        let mut mask_all = vec![Tensor::<R, E>::ones(vec![b, 1], device)];
        mask_all.extend(mask_parts);
        let memory = cat(&memory_all, 1)?;
        debug_assert_eq!(memory.dims()[2], d);
        Ok(MotifConditioning {
            context: g,
            memory,
            mask: crate::tensor::ops::movement::cat(&mask_all, 1)?,
            fp_states,
            formulas: formulas.to_vec(),
            fp_token_ids: fingerprints.token_ids.clone(),
            fp_bucket_ids: fingerprints.bucket_ids.clone(),
            fp_slots: fingerprints.slots,
        })
    }

    /// Keys and values of one layer, both `[b, h, m, hd]`: the scores
    /// product reads the keys transposed (`matmul_nt`) instead of a
    /// `[b, h, hd, m]` copy, whose `m`-innermost layout the strided copy
    /// could not vectorise (5 ms per 21 MB on the Radeon, forward and back).
    fn keys_values(
        &self,
        layer: &MotifLayer<R, E>,
        memory: &Var<R, E>,
    ) -> Result<(Var<R, E>, Var<R, E>)> {
        let (b, m) = (memory.dims()[0], memory.dims()[1]);
        let h = self.config.attention_heads;
        let hd = self.config.d_model / h;
        Ok((
            layer
                .k
                .apply(memory)?
                .reshape(vec![b, m, h, hd])?
                .permute(&[0, 2, 1, 3])?,
            layer
                .v
                .apply(memory)?
                .reshape(vec![b, m, h, hd])?
                .permute(&[0, 2, 1, 3])?,
        ))
    }

    /// Cross-attention of one layer: queries `[b, qt, d]` over the split
    /// keys and values (`[b, h, m, hd]` each), masked rows taking no weight.
    fn attend(
        &self,
        layer: &MotifLayer<R, E>,
        q_in: &Var<R, E>,
        kh: &Var<R, E>,
        vh: &Var<R, E>,
        mask: &Tensor<R, E>,
    ) -> Result<Var<R, E>> {
        let (b, qt) = (q_in.dims()[0], q_in.dims()[1]);
        let d = self.config.d_model;
        let h = self.config.attention_heads;
        let hd = d / h;
        let q = layer.q.apply(&layer.norm.apply(q_in)?)?;
        let qh = q.reshape(vec![b, qt, h, hd])?.permute(&[0, 2, 1, 3])?;
        let weights = qh
            .matmul_nt(kh)?
            .masked_softmax(mask, 1.0 / (hd as f32).sqrt())?;
        let ctx = weights
            .matmul(vh)?
            .permute(&[0, 2, 1, 3])?
            .reshape(vec![b, qt, d])?;
        layer.o.apply(&ctx)
    }

    /// The final hidden states `[B, T, d]` that [`logits`](Self::logits)
    /// projects with the head: the same checks and layers, without the
    /// head product.
    pub fn final_hidden(
        &self,
        inputs: &IdTensor<R>,
        conditioning: &MotifConditioning<R, E>,
    ) -> Result<Var<R, E>> {
        self.final_hidden_with_targets(inputs, None, None, conditioning)
    }

    /// Teacher-forced hidden states `[B, T, d]`, adding per-step dynamic
    /// remaining-formula and unsatisfied-fingerprint residual features when
    /// `self.config.step_state` is enabled.
    pub fn final_hidden_with_targets(
        &self,
        inputs: &IdTensor<R>,
        targets_host: Option<&[u32]>,
        vocab: Option<&MotifVocab>,
        conditioning: &MotifConditioning<R, E>,
    ) -> Result<Var<R, E>> {
        let dims = inputs.shape().dims().to_vec();
        if dims.len() != 2 || dims[1] == 0 || dims[1] > self.config.max_tokens {
            return Err(Error::shape(format!(
                "MotifModel::logits: inputs {} for at most {} positions",
                inputs.shape(),
                self.config.max_tokens
            )));
        }
        let (b, t) = (dims[0], dims[1]);
        let d = self.config.d_model;
        if conditioning.context.dims()[0] != b {
            return Err(Error::shape(format!(
                "MotifModel::logits: {b} rows for {} conditioned queries",
                conditioning.context.dims()[0]
            )));
        }
        let device = inputs.device();
        let mut x = Var::ms2_lookup(
            &self.token_emb.var_standalone(),
            &inputs.reshape(vec![b * t])?,
        )?
        .reshape(vec![b, t, d])?
        .add(
            &self
                .pos_emb
                .var_standalone()
                .slice(0, 0, t)?
                .reshape(vec![1, t, d])?,
        )?
        .add(&conditioning.context.reshape(vec![b, 1, d])?)?;
        if let Some(cond) = &self.step_cond {
            let (Some(targets), Some(vocab)) = (targets_host, vocab) else {
                return Err(Error::config(
                    "MotifModel with step_state=true requires host target tokens and MotifVocab"
                        .to_string(),
                ));
            };
            if targets.len() != b * t {
                return Err(Error::shape(format!(
                    "MotifModel::final_hidden_with_targets: targets len {} != {}",
                    targets.len(),
                    b * t
                )));
            }
            let s = conditioning.fp_slots;
            let mut step_feats = vec![0.0f32; b * t * MOTIF_STEP_FEATURES];
            let mut unsat_weights = vec![0.0f32; b * t * s];
            let mut feat_buf = [0.0f32; MOTIF_STEP_FEATURES];
            for row_idx in 0..b {
                let mut machine = MotifMachine::new();
                let formula = &conditioning.formulas[row_idx];
                let tids = &conditioning.fp_token_ids[row_idx * s..(row_idx + 1) * s];
                let bids = &conditioning.fp_bucket_ids[row_idx * s..(row_idx + 1) * s];
                for pos in 0..t {
                    let flat = row_idx * t + pos;
                    let w_slice = &mut unsat_weights[flat * s..(flat + 1) * s];
                    machine.step_progress_features(formula, tids, bids, &mut feat_buf, w_slice);
                    step_feats[flat * MOTIF_STEP_FEATURES..(flat + 1) * MOTIF_STEP_FEATURES]
                        .copy_from_slice(&feat_buf);
                    let tok = targets[flat];
                    if tok != PAD {
                        let _ = machine.apply(vocab, Some(formula), tok);
                    }
                }
            }
            let feat_var = Var::constant(Tensor::<R, E>::from_f32(
                &step_feats,
                vec![b * t, MOTIF_STEP_FEATURES],
                device,
            )?);
            let step_delta = cond
                .step_out
                .apply(&cond.step_in.apply(&feat_var)?.silu()?)?
                .reshape(vec![b, t, d])?;
            x = x.add(&step_delta)?;
            if s > 0 {
                let w_var = Var::constant(Tensor::<R, E>::from_f32(
                    &unsat_weights,
                    vec![b, t, s],
                    device,
                )?);
                let unsat_pooled = w_var.matmul(&conditioning.fp_states)?;
                let unsat_delta = cond.unsat_proj.apply(&unsat_pooled)?;
                x = x.add(&unsat_delta)?;
            }
        }
        let fused = fused_attention_enabled();
        for layer in &self.layers {
            x = layer.mixer.apply(&x)?;
            let ctx = if fused {
                // Keys and values stay `[b, m, d]`, the queries `[b * t, d]`:
                // the kernels index the heads themselves.
                let k = layer.k.apply(&conditioning.memory)?;
                let v = layer.v.apply(&conditioning.memory)?;
                let q = layer.q.apply(&layer.norm.apply(&x)?)?.reshape(vec![b * t, d])?;
                let h = self.config.attention_heads;
                let ctx = Var::ms2_attention(&q, &k, &v, &conditioning.mask, h, t)?;
                layer.o.apply(&ctx.reshape(vec![b, t, d])?)?
            } else {
                let (kh, vh) = self.keys_values(layer, &conditioning.memory)?;
                self.attend(layer, &x, &kh, &vh, &conditioning.mask)?
            };
            x = x.add(&ctx)?;
        }
        self.norm_f.apply(&x)
    }

    /// The output head (`[d, n_out_padded]` weight and `[n_out_padded]` bias).
    pub fn head(&self) -> &Linear<R, E> {
        &self.head
    }

    /// Teacher-forced logits `[B, T, n_out_padded()]`: position `i` reads `inputs[i]`
    /// (the start token, then the target shifted by one) and predicts target
    /// `i`. `inputs` is `[B, T]` with `T <= max_tokens`. Ids at or past
    /// `n_out` are padding.
    pub fn logits(
        &self,
        inputs: &IdTensor<R>,
        conditioning: &MotifConditioning<R, E>,
    ) -> Result<Var<R, E>> {
        self.head.apply(&self.final_hidden(inputs, conditioning)?)
    }

    /// Teacher-forced logits `[B, T, n_out_padded()]` with host target sequences
    /// and `MotifVocab` for per-step dynamic state tracking.
    pub fn logits_with_targets(
        &self,
        inputs: &IdTensor<R>,
        targets_host: Option<&[u32]>,
        vocab: Option<&MotifVocab>,
        conditioning: &MotifConditioning<R, E>,
    ) -> Result<Var<R, E>> {
        self.head.apply(&self.final_hidden_with_targets(
            inputs,
            targets_host,
            vocab,
            conditioning,
        )?)
    }

    /// Start decoding one query (`conditioning` must hold exactly one).
    pub fn start(
        &self,
        conditioning: &MotifConditioning<R, E>,
        device: &Device<R>,
    ) -> Result<MotifStepState<R, E>> {
        if conditioning.context.dims()[0] != 1 {
            return Err(Error::shape(format!(
                "MotifModel::start: needs one query, got {}",
                conditioning.context.dims()[0]
            )));
        }
        self.start_groups(conditioning, device)
    }

    /// Start decoding every query of `conditioning` together: one row per
    /// query. From then on the live rows are equal blocks, one per query
    /// still decoded, each row reading its block's keys, values and context
    /// ([`gather_groups_host`](Self::gather_groups_host) sets the layout).
    pub fn start_groups(
        &self,
        conditioning: &MotifConditioning<R, E>,
        device: &Device<R>,
    ) -> Result<MotifStepState<R, E>> {
        let groups = conditioning.context.dims()[0];
        let mut keys = Vec::with_capacity(self.layers.len());
        let mut values = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            keys.push(layer.k.apply(&conditioning.memory)?.tensor().clone());
            values.push(layer.v.apply(&conditioning.memory)?.tensor().clone());
        }
        Ok(MotifStepState {
            caches: if self.layers.iter().all(|layer| layer.mixer.step_carry_supported(device)) {
                LayerStates::Carry(
                    self.layers
                        .iter()
                        .map(|layer| layer.mixer.empty_step_carry(groups, device))
                        .collect(),
                )
            } else {
                LayerStates::Cache(
                    self.layers
                        .iter()
                        .map(|layer| layer.mixer.mixer().empty_cache(groups, device))
                        .collect(),
                )
            },
            keys,
            values,
            mask: conditioning.mask.to_f32(),
            mask_dev: conditioning.mask.clone(),
            context: conditioning.context.detach(),
            fp_states: conditioning.fp_states.tensor().clone(),
            formulas: conditioning.formulas.clone(),
            fp_token_ids: (0..groups)
                .map(|g| {
                    let s = conditioning.fp_slots;
                    conditioning.fp_token_ids[g * s..(g + 1) * s].to_vec()
                })
                .collect(),
            fp_bucket_ids: (0..groups)
                .map(|g| {
                    let s = conditioning.fp_slots;
                    conditioning.fp_bucket_ids[g * s..(g + 1) * s].to_vec()
                })
                .collect(),
            fp_slots: conditioning.fp_slots,
            position: 0,
            rows: groups,
            parents: None,
            groups,
        })
    }

    /// The beam step of a state of several queries
    /// ([`start_groups`](Self::start_groups)): block `i` of the new layout
    /// reads the query that block `kept[i]` of the present one reads (a block
    /// may be named more than once, or not at all), with `rows_per_group`
    /// rows each; row `i` of the new layout continues row `parents[i]` of the
    /// present one, which must lie in block `kept[i / rows_per_group]`. The
    /// keys, values, mask and context are moved only when `kept` is not the
    /// present blocks in order. Validated on the host, no device read.
    pub fn gather_groups_host(
        &self,
        state: &mut MotifStepState<R, E>,
        kept: &[u32],
        rows_per_group: usize,
        parents: &[u32],
        device: &Device<R>,
    ) -> Result<()> {
        let per = state.rows / state.groups;
        let bad_group = kept.iter().any(|&g| g as usize >= state.groups);
        let bad_parent = !bad_group
            && rows_per_group > 0
            && parents.len() == kept.len() * rows_per_group
            && parents
                .iter()
                .enumerate()
                .any(|(i, &p)| p as usize / per != kept[i / rows_per_group] as usize);
        if kept.is_empty()
            || rows_per_group == 0
            || parents.len() != kept.len() * rows_per_group
            || bad_group
            || bad_parent
        {
            return Err(Error::shape(format!(
                "MotifModel::gather_groups_host: {} parents for {} of {} queries at {rows_per_group} rows each (now {per}); every parent must be a row of its own query",
                parents.len(),
                kept.len(),
                state.groups
            )));
        }
        if kept.len() != state.groups || kept.iter().enumerate().any(|(i, &g)| g as usize != i) {
            let ids = IdTensor::from_slice(kept, vec![kept.len()], device)?;
            let d = self.config.d_model;
            let m = state.mask_dev.shape().dim(1);
            let before = state.groups;
            let take = |value: &Tensor<R, E>| -> Result<Tensor<R, E>> {
                gather_rows(&value.reshape(vec![before, m * d])?, &ids)?.reshape(vec![kept.len(), m, d])
            };
            for l in 0..state.keys.len() {
                state.keys[l] = take(&state.keys[l])?;
                state.values[l] = take(&state.values[l])?;
            }
            state.mask_dev = gather_rows(&state.mask_dev, &ids)?;
            state.context = Var::constant(gather_rows(state.context.tensor(), &ids)?);
            if state.fp_slots > 0 {
                let s_fp = state.fp_slots;
                state.fp_states = gather_rows(
                    &state.fp_states.reshape(vec![before, s_fp * d])?,
                    &ids,
                )?
                .reshape(vec![kept.len(), s_fp, d])?;
            }
            state.formulas = kept.iter().map(|&g| state.formulas[g as usize]).collect();
            state.fp_token_ids = kept
                .iter()
                .map(|&g| state.fp_token_ids[g as usize].clone())
                .collect();
            state.fp_bucket_ids = kept
                .iter()
                .map(|&g| state.fp_bucket_ids[g as usize].clone())
                .collect();
            state.mask = kept
                .iter()
                .flat_map(|&g| state.mask[g as usize * m..(g as usize + 1) * m].to_vec())
                .collect();
            state.groups = kept.len();
        }
        Self::defer_gather(state, parents, device)
    }

    /// Reorder the rows of `state`: row `i` continues row `parents[i]`.
    /// A parent at or past the live rows is [`Error::Shape`].
    pub fn gather(&self, state: &mut MotifStepState<R, E>, parents: &IdTensor<R>) -> Result<()> {
        let ids = check_gather_ids(parents, state.rows)?;
        Self::defer_gather(state, &ids, parents.device())
    }

    /// [`gather`](Self::gather) from host ids: `parents` is validated on the
    /// host (every parent below the live rows) and uploaded once, with no
    /// device read. A parent at or past the live rows is [`Error::Shape`].
    pub fn gather_host(&self, state: &mut MotifStepState<R, E>, parents: &[u32], device: &Device<R>) -> Result<()> {
        if let Some(&bad) = parents.iter().find(|&&p| p as usize >= state.rows) {
            return Err(Error::shape(format!(
                "MotifModel::gather_host: parent {bad} is not below the {} live rows",
                state.rows
            )));
        }
        Self::defer_gather(state, parents, device)
    }

    /// Record a beam step (parents validated against the live rows) for the
    /// next [`step`](Self::step) to read through. A beam step on top of one
    /// not yet applied composes on the host.
    fn defer_gather(state: &mut MotifStepState<R, E>, parents: &[u32], device: &Device<R>) -> Result<()> {
        let composed: Vec<u32> = match &state.parents {
            Some((before, _)) => parents.iter().map(|&p| before[p as usize]).collect(),
            None => parents.to_vec(),
        };
        let ids = IdTensor::from_host(composed.clone(), vec![composed.len()], device)?;
        state.parents = Some((composed, ids));
        state.rows = parents.len();
        Ok(())
    }

    /// One decoding step: feed `tokens` (`[rows]`, the start token first)
    /// and return the next logits `[rows, n_out_padded()]`. Ids at or past
    /// `n_out` are padding. Matches
    /// [`logits`](Self::logits) position by position.
    pub fn step(
        &self,
        state: &mut MotifStepState<R, E>,
        tokens: &IdTensor<R>,
        device: &Device<R>,
    ) -> Result<Var<R, E>> {
        self.step_with_machines(state, tokens, None, device)
    }

    /// One decoding step with optional per-row [`MotifMachine`] references for
    /// per-step dynamic state tracking (`step_state = true`). When `machines`
    /// is `None` (e.g. at root position `0`), uses fresh `MotifMachine::new()`.
    pub fn step_with_machines(
        &self,
        state: &mut MotifStepState<R, E>,
        tokens: &IdTensor<R>,
        machines: Option<&[Option<&MotifMachine>]>,
        device: &Device<R>,
    ) -> Result<Var<R, E>> {
        let _no_grad = crate::autograd::no_grad();
        let rows = state.rows;
        if tokens.len() != rows {
            return Err(Error::shape(format!(
                "MotifModel::step: {} tokens for {rows} rows",
                tokens.len()
            )));
        }
        if state.position >= self.config.max_tokens {
            return Err(Error::shape(format!(
                "MotifModel::step: position {} is past the {} the model holds",
                state.position, self.config.max_tokens
            )));
        }
        let d = self.config.d_model;
        let groups = state.groups;
        if groups == 0 || !rows.is_multiple_of(groups) {
            return Err(Error::shape(format!(
                "MotifModel::step: {rows} rows are not equal blocks of {groups} queries"
            )));
        }
        // Rows of one query: row `r` reads query `r / per`.
        let per = rows / groups;
        let m = state.mask_dev.shape().dim(1);
        let position = self
            .pos_emb
            .var_standalone()
            .slice(0, state.position, 1)?
            .reshape(vec![1, d])?
            .expand(vec![rows, d])?;
        let context = if groups == 1 {
            state.context.expand(vec![rows, d])?
        } else {
            state
                .context
                .reshape(vec![groups, 1, d])?
                .expand(vec![groups, per, d])?
                .reshape(vec![rows, d])?
        };
        let mut row_in = Var::ms2_lookup(&self.token_emb.var_standalone(), &tokens.reshape(vec![rows])?)?
            .add(&position)?
            .add(&context)?;
        if let Some(cond) = &self.step_cond {
            if let Some(ms) = machines
                && ms.len() != rows
            {
                return Err(Error::shape(format!(
                    "MotifModel::step_with_machines: {} machines for {rows} rows",
                    ms.len()
                )));
            }
            let empty_machine = MotifMachine::new();
            let s = state.fp_slots;
            let mut step_feats = vec![0.0f32; rows * MOTIF_STEP_FEATURES];
            let mut unsat_weights = vec![0.0f32; rows * s];
            let mut feat_buf = [0.0f32; MOTIF_STEP_FEATURES];
            for r in 0..rows {
                let g = r / per;
                let mach = machines
                    .and_then(|ms| ms[r])
                    .unwrap_or(&empty_machine);
                let w_slice = &mut unsat_weights[r * s..(r + 1) * s];
                mach.step_progress_features(
                    &state.formulas[g],
                    &state.fp_token_ids[g],
                    &state.fp_bucket_ids[g],
                    &mut feat_buf,
                    w_slice,
                );
                step_feats[r * MOTIF_STEP_FEATURES..(r + 1) * MOTIF_STEP_FEATURES]
                    .copy_from_slice(&feat_buf);
            }
            let feat_var = Var::constant(Tensor::<R, E>::from_f32(
                &step_feats,
                vec![rows, MOTIF_STEP_FEATURES],
                device,
            )?);
            let step_delta = cond
                .step_out
                .apply(&cond.step_in.apply(&feat_var)?.silu()?)?;
            row_in = row_in.add(&step_delta)?;
            if s > 0 {
                let w_var = Var::constant(Tensor::<R, E>::from_f32(
                    &unsat_weights,
                    vec![groups, per, s],
                    device,
                )?);
                let fp_var = Var::constant(state.fp_states.clone());
                let unsat_pooled = w_var.matmul(&fp_var)?.reshape(vec![rows, d])?;
                let unsat_delta = cond.unsat_proj.apply(&unsat_pooled)?;
                row_in = row_in.add(&unsat_delta)?;
            }
        }
        let mut x = row_in.unsqueeze(1)?;
        let h = self.config.attention_heads;
        let parents = state.parents.take();
        for (l, layer) in self.layers.iter().enumerate() {
            let ids = parents.as_ref().map(|(_, ids)| ids);
            let y = match &mut state.caches {
                LayerStates::Carry(carries) => {
                    let (y, next) = layer.mixer.step_carry(&x, &carries[l], ids)?;
                    carries[l] = next;
                    y
                }
                LayerStates::Cache(caches) => {
                    let (y, next) = match ids {
                        Some(ids) => layer.mixer.step_from(&x, &caches[l], ids)?,
                        None => layer.mixer.step(&x, &caches[l])?,
                    };
                    caches[l] = next;
                    y
                }
            };
            let q = layer.q.apply(&layer.norm.apply(&y)?)?.tensor().reshape(vec![rows, d])?;
            let mut w = Tensor::<R, E>::empty(vec![rows, h, m], device);
            crate::tensor::ops::ms2::attn_weights(&q, &state.keys[l], &state.mask_dev, &mut w, h, per)?;
            let ctx = crate::tensor::ops::ms2::attn_context(&w, &state.values[l], per)?;
            let back = layer.o.apply(&Var::constant(ctx.reshape(vec![rows, 1, d])?))?;
            x = y.add(&back)?;
        }
        state.position += 1;
        self.head
            .apply(&self.norm_f.apply(&x)?)?
            .reshape(vec![rows, self.config.n_out_padded()])
    }
}

/// Build a `[b * t * classes]` binary `1.0` / `0.0` mask of legal next tokens
/// under [`MotifMachine::allowed_tokens`] with exact formula & lookahead constraints.
/// Padding positions (`tgt == PAD`) mark slot `0` legal so masked softmax stays finite
/// before `ignore_index` zeroes their loss and gradient.
pub fn build_legal_logit_mask(
    vocab: &MotifVocab,
    formulas: &[Formula],
    targets_host: &[u32],
    b: usize,
    t: usize,
    classes: usize,
) -> Vec<f32> {
    debug_assert_eq!(formulas.len(), b);
    debug_assert_eq!(targets_host.len(), b * t);
    let mut legal = vec![0.0f32; b * t * classes];
    let mut allowed = Vec::with_capacity(classes);
    for (r, formula) in formulas.iter().enumerate() {
        let mut machine = MotifMachine::new();
        for pos in 0..t {
            let flat = r * t + pos;
            let base = flat * classes;
            let tgt = targets_host[flat];
            if tgt == PAD {
                if classes > 0 {
                    legal[base] = 1.0;
                }
                continue;
            }
            machine.allowed_tokens(vocab, Some(formula), &mut allowed);
            for &tok in &allowed {
                let idx = tok as usize;
                if idx < classes {
                    legal[base + idx] = 1.0;
                }
            }
            if (tgt as usize) < classes {
                legal[base + tgt as usize] = 1.0;
            }
            let _ = machine.apply(vocab, Some(formula), tgt);
        }
    }
    legal
}
