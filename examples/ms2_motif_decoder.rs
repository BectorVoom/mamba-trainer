//! Motif-level decoder: train and search.
//!
//! A [`Mamba3Lm`] reads a conditioning prefix (formula and fingerprint, see
//! [`Layout::prefix`]) and writes a molecule as a sequence of whole ring
//! systems, groups and single atoms (`mamba3::models::ms2::motif`). The
//! inputs come from `tools/ms2/motif_tokens.py prepare`.
//!
//! ```text
//! cargo run --release --no-default-features --features wgpu --example ms2_motif_decoder -- \
//!   --vocab data/ms2/specgen/motif/lm_vocab.json \
//!   --train data/ms2/specgen/motif/msgym_train.lm.jsonl \
//!   --train data/ms2/specgen/motif/extra163k_structures.lm.jsonl \
//!   --validation data/ms2/specgen/motif/msgym_validation.lm.jsonl \
//!   --steps 40000 --save run/motif.ckpt
//! ```
//!
//! Options (defaults in brackets):
//!
//! * `--arch prefix|encoders` [prefix]: how the decoder is conditioned.
//!   `prefix` is the plain sequence model above. `encoders` is
//!   [`MotifModel`]: the completion model's fingerprint and spectrum
//!   encoders feed a memory every decoder layer attends to, as in the
//!   atom-level decoder; `--spectra FILE` (repeatable) names the exports
//!   whose fragment peaks, adduct and neutral mass it reads by spectrum id,
//!   `--no-spectrum` builds it without the spectrum encoder, and
//!   `--evidence-dropout` [0.1] is the share of training rows that lose
//!   their spectrum.
//! * `--vocab FILE`, `--train FILE` (repeatable), `--validation FILE`.
//! * `--predictions FILE` (repeatable): a fingerprint predictor's JSONL by
//!   spectrum id; `--fp-channel FILE`: its error channel
//!   (`tools/ms2/fit_fingerprint_channel.py`).
//! * Training fingerprints, drawn per row: `--p-empty` [0.1] none,
//!   `--p-exact` [0.25] the true bits, otherwise a predicted-looking one: the
//!   real prediction of one of the molecule's spectra with probability
//!   `--p-real` [0.5] when it has one, else a channel sample (the true bits
//!   when no channel was given). `--fp-threshold` [0.1]: a predicted bit
//!   below this probability is no token.
//! * `--weight-decay` [0.01], `--min-lr-ratio` [0.1] (the cosine schedule
//!   ends at this share of `--lr`).
//! * `--batch-rows` [0]: the search steps the formulas of up to
//!   `--batch-queries` [8] queries together, aiming at this many decoder rows
//!   a step (0: one search per formula, as before). It is a target, not a
//!   limit: the rows of a step are rounded up to a multiple of 32, and a
//!   formula with more rows than this is searched alone at its own width.
//!   Formulas of similar width share a step, at most 64 of them; each gets
//!   the candidates its own search gives.
//!   `--search-threads` [0: all cores] threads do the host side of a step.
//! * `--loss-scale` [1]: the backward pass starts from this multiple of the
//!   loss and the gradients are divided by it again before the clip and the
//!   update (a power of two up to 65536). `--guard`: a step whose loss or
//!   gradients are not finite is not applied; the same batch is computed
//!   again in single precision and that step is applied. Both are for
//!   `MAMBA3_MATMUL_PRECISION=f16`, whose gradient operands otherwise leave
//!   the range of a 16-bit float; the log counts the steps computed again.
//! * `--steps`, `--batch` [32], `--lr` [3e-4], `--warmup` [1000], `--seed`
//!   [1], `--d-model` [192], `--layers` [6], `--max-target` [128] (longer
//!   molecules are left out of training and counted).
//! * `--eval-every` [1000], `--eval-subset` [300], `--eval-offset` [300]:
//!   teacher-forced NLL per molecule on validation molecules, with
//!   `--fp-eval exact|predicted|removed|channel` [exact].
//!   With `--steps 0`, `--nll-out FILE` writes one JSON line per evaluated
//!   row (its NLL with the evaluation fingerprint and with the fingerprint
//!   removed, and the per-token masked log-probabilities of both), with no
//!   limit on the number of rows.
//! * `--load FILE`, `--save FILE`, `--save-every` [1000]. With `--save` the
//!   run also writes `FILE.state` (weights, optimizer state, step, best
//!   validation loss) at every save; `--resume` continues from it with the
//!   same `--steps`, so the schedule goes on where it stopped (the order of
//!   the training rows starts afresh).
//! * Frozen formula-only proposals: `--proposal-temperature T --proposal-top-p P`.
//!   Requires `--arch encoders --no-spectrum --fp-eval removed`, with no prediction file.
//!   `--beam W` sets the number of sampled paths. Optional `--proposal-prefixes FILE` maps
//!   a query key to a valid unfinished motif prefix to preserve during resampling.
//! * Search: `--queries N` [0] validation molecules from `--query-offset`
//!   [0], `--beam W` [256], `--returned` [1024], `--hypotheses FILE` (a JSON
//!   map from molecule key to formula candidates, each ten counts in the
//!   order C H N O F P S Cl Br I; the beam is split evenly across them and
//!   the pooled sequences are ordered by log-probability, which treats the
//!   formulas as equally likely; without the file the query's own formula is
//!   used, an oracle input), `--hypothesis-rows FILE` (a JSON map from
//!   molecule key to the beam rows of each of its formulas, in the order of
//!   `--hypotheses`: the caller's own split of the beam; a formula with 0
//!   rows is not searched),
//!   `--out FILE`: one JSON line per query with the best `--returned`
//!   finished sequences of the beam and their log-probability under the
//!   mask.
//!
//! `--load` restores weights only: the optimizer and the schedule start
//! afresh. A query whose answer the converter gave no sequence is still
//! searched; scoring is done by `tools/ms2/motif_score.py`, which rebuilds
//! the molecules and compares them under the competition's identity.

#![cfg(feature = "backend")]

#[path = "ms2_motif_decoder/proposal.rs"]
mod proposal;

use std::cell::Cell;
use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

use mamba3::models::ms2::completion_fingerprint::{
    FINGERPRINT_BITS, FINGERPRINT_SLOTS, FingerprintBatch, FingerprintChannel, SparseFingerprint,
};
use mamba3::models::ms2::completion_spectrum::{
    SPECTRUM_SLOTS, SpectrumBatch, SpectrumEvidence, neutral_mass_of,
};
use mamba3::models::ms2::dataset::ExportFile;
use mamba3::models::ms2::motif_model::{MotifModel, MotifModelConfig, build_legal_logit_mask};
use mamba3::models::ms2::motif::{
    BeamOutput, Formula, GuidedBeamGroup, Layout, MAX_GRAPH_ATOMS, MOTIF_BASE, MotifMachine,
    MotifVocab, PAD, PREFIX_LEN, beam_search, beam_search_groups_guided, beam_search_guided,
    beam_search_with_machines, gather_lm_cache,
};
use mamba3::nn::{Module, Param, StateDict};
use mamba3::prelude::*;
use mamba3::tensor::ops::index::IdTensor;
use mamba3::train::Checkpoint;
use mamba3::train::loss::{
    CrossEntropyConfig, cross_entropy_weighted, linear_cross_entropy_weighted,
};
use mamba3::train::trainer::QueuedStep;
use mamba3::train::trainer::TrainStep;
use serde::Deserialize;
use serde_json::json;

type R = mamba3::backends::Auto;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FpEval {
    Exact,
    Predicted,
    Removed,
    Channel,
}

struct Args {
    encoders: bool,
    spectra: Vec<PathBuf>,
    spectra_bins: Vec<PathBuf>,
    no_spectrum: bool,
    evidence_dropout: f64,
    vocab: PathBuf,
    train: Vec<PathBuf>,
    validation: PathBuf,
    predictions: Vec<PathBuf>,
    fp_channel: Option<PathBuf>,
    p_empty: f64,
    p_exact: f64,
    p_real: f64,
    fp_threshold: f32,
    fp_bits: usize,
    fp_slots: usize,
    fp_signed: bool,
    fp_family_emb: bool,
    fp_attn: usize,
    step_state: bool,
    fp_exact_stratified: bool,
    masked_loss: bool,
    dense_fp_tokens: usize,
    dense_fp_hidden: usize,
    dense_fp_bins: Vec<PathBuf>,
    dense_fp_jitter: f32,
    graft_hybrid: bool,
    cfg_scale: f64,
    dpo_pairs: Option<PathBuf>,
    dpo_beta: f32,
    dpo_margin: f32,
    dpo_sft_weight: f32,
    weight_decay: f32,
    min_lr_ratio: f32,
    steps: u64,
    batch: usize,
    ce_chunk: usize,
    tally: bool,
    resume: bool,
    loss_scale: f32,
    guard: bool,
    batch_rows: usize,
    batch_queries: usize,
    search_threads: usize,
    lr: f32,
    warmup: u64,
    seed: u64,
    d_model: usize,
    layers: usize,
    d_state: usize,
    max_target: usize,
    eval_every: u64,
    eval_subset: usize,
    eval_offset: usize,
    fp_eval: FpEval,
    load: Option<PathBuf>,
    save: Option<PathBuf>,
    save_every: u64,
    early_stop_patience: u64,
    early_stop_min_delta: f64,
    train_log: Option<PathBuf>,
    queries: usize,
    query_offset: usize,
    beam: usize,
    returned: usize,
    hypotheses: Option<PathBuf>,
    hypothesis_rows: Option<PathBuf>,
    proposal_temperature: Option<f64>,
    proposal_top_p: Option<f64>,
    proposal_prefixes: Option<PathBuf>,
    diverse_groups: usize,
    diverse_floor: usize,
    diverse_depth2: usize,
    fp_guide_alpha: f64,
    guide_predictions: Vec<PathBuf>,
    multi_prefixes: Option<PathBuf>,
    gumbel_temp: f64,
    hybrid: bool,
    lookahead: bool,
    physical_closure: bool,
    out: Option<PathBuf>,
    nll_out: Option<PathBuf>,
}

fn usage(message: &str) -> ! {
    eprintln!("ms2_motif_decoder: {message}\nsee the header of examples/ms2_motif_decoder.rs");
    std::process::exit(2)
}

fn parse_args() -> Args {
    let mut a = Args {
        encoders: false,
        spectra: Vec::new(),
        spectra_bins: Vec::new(),
        no_spectrum: false,
        evidence_dropout: 0.1,
        vocab: PathBuf::new(),
        train: Vec::new(),
        validation: PathBuf::new(),
        predictions: Vec::new(),
        fp_channel: None,
        p_empty: 0.1,
        p_exact: 0.25,
        p_real: 0.5,
        fp_threshold: 0.1,
        fp_bits: FINGERPRINT_BITS,
        fp_slots: FINGERPRINT_SLOTS,
        fp_signed: false,
        fp_family_emb: false,
        fp_attn: 0,
        step_state: false,
        fp_exact_stratified: false,
        masked_loss: false,
        dense_fp_tokens: 0,
        dense_fp_hidden: 384,
        dense_fp_bins: Vec::new(),
        dense_fp_jitter: 0.0,
        graft_hybrid: false,
        cfg_scale: 0.0,
        dpo_pairs: None,
        dpo_beta: 2.0,
        dpo_margin: 0.25,
        dpo_sft_weight: 1.0,
        weight_decay: 0.01,
        min_lr_ratio: 0.1,
        steps: 0,
        batch: 32,
        ce_chunk: 128,
        tally: false,
        resume: false,
        loss_scale: 1.0,
        guard: false,
        batch_rows: 0,
        batch_queries: 8,
        search_threads: 0,
        lr: 3e-4,
        warmup: 1000,
        seed: 1,
        d_model: 192,
        layers: 6,
        d_state: 32,
        max_target: 128,
        eval_every: 1000,
        eval_subset: 300,
        eval_offset: 300,
        fp_eval: FpEval::Exact,
        load: None,
        save: None,
        save_every: 1000,
        early_stop_patience: 0,
        early_stop_min_delta: 1e-4,
        train_log: None,
        queries: 0,
        query_offset: 0,
        beam: 256,
        returned: 1024,
        hypotheses: None,
        hypothesis_rows: None,
        proposal_temperature: None,
        proposal_top_p: None,
        proposal_prefixes: None,
        diverse_groups: 0,
        diverse_floor: 0,
        diverse_depth2: 0,
        fp_guide_alpha: 0.0,
        guide_predictions: Vec::new(),
        multi_prefixes: None,
        gumbel_temp: 0.0,
        hybrid: false,
        lookahead: false,
        physical_closure: false,
        out: None,
        nll_out: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || {
            it.next()
                .unwrap_or_else(|| usage(&format!("{flag} needs a value")))
        };
        fn num<T: std::str::FromStr>(flag: &str, text: String) -> T {
            text.parse()
                .unwrap_or_else(|_| usage(&format!("{flag}: cannot parse {text:?}")))
        }
        match flag.as_str() {
            "--arch" => {
                a.encoders = match value().as_str() {
                    "prefix" => false,
                    "encoders" => true,
                    other => usage(&format!("unknown --arch {other:?}")),
                }
            }
            "--spectra" => a.spectra.push(value().into()),
            "--spectra-bin" => a.spectra_bins.push(value().into()),
            "--no-spectrum" => a.no_spectrum = true,
            "--evidence-dropout" => a.evidence_dropout = num(&flag, value()),
            "--vocab" => a.vocab = value().into(),
            "--train" => a.train.push(value().into()),
            "--validation" => a.validation = value().into(),
            "--predictions" => a.predictions.push(value().into()),
            "--fp-channel" => a.fp_channel = Some(value().into()),
            "--p-empty" => a.p_empty = num(&flag, value()),
            "--p-exact" => a.p_exact = num(&flag, value()),
            "--p-real" => a.p_real = num(&flag, value()),
            "--fp-threshold" => a.fp_threshold = num(&flag, value()),
            "--fp-bits" => a.fp_bits = num(&flag, value()),
            "--fp-slots" => a.fp_slots = num(&flag, value()),
            "--fp-signed" => a.fp_signed = true,
            "--fp-family-emb" => a.fp_family_emb = true,
            "--fp-attn" => a.fp_attn = num(&flag, value()),
            "--step-state" => a.step_state = true,
            "--fp-exact-stratified" => a.fp_exact_stratified = true,
            "--masked-loss" => a.masked_loss = true,
            "--dense-fp-tokens" => a.dense_fp_tokens = num(&flag, value()),
            "--dense-fp-hidden" => a.dense_fp_hidden = num(&flag, value()),
            "--dense-fp-bin" => a.dense_fp_bins.push(value().into()),
            "--dense-fp-jitter" => a.dense_fp_jitter = num(&flag, value()),
            "--graft-hybrid" => a.graft_hybrid = true,
            "--cfg-scale" => a.cfg_scale = num(&flag, value()),
            "--dpo-pairs" => a.dpo_pairs = Some(value().into()),
            "--dpo-beta" => a.dpo_beta = num(&flag, value()),
            "--dpo-margin" => a.dpo_margin = num(&flag, value()),
            "--dpo-sft-weight" => a.dpo_sft_weight = num(&flag, value()),
            "--weight-decay" => a.weight_decay = num(&flag, value()),
            "--min-lr-ratio" => a.min_lr_ratio = num(&flag, value()),
            "--steps" => a.steps = num(&flag, value()),
            "--batch" => a.batch = num(&flag, value()),
            "--ce-chunk" => a.ce_chunk = num(&flag, value()),
            "--tally" => a.tally = true,
            "--loss-scale" => a.loss_scale = num(&flag, value()),
            "--guard" => a.guard = true,
            "--batch-rows" => a.batch_rows = num(&flag, value()),
            "--batch-queries" => a.batch_queries = num::<usize>(&flag, value()).max(1),
            "--search-threads" => a.search_threads = num(&flag, value()),
            "--resume" => a.resume = true,
            "--lr" => a.lr = num(&flag, value()),
            "--warmup" => a.warmup = num(&flag, value()),
            "--seed" => a.seed = num(&flag, value()),
            "--d-model" => a.d_model = num(&flag, value()),
            "--layers" => a.layers = num(&flag, value()),
            "--d-state" => a.d_state = num(&flag, value()),
            "--max-target" => a.max_target = num(&flag, value()),
            "--eval-every" => a.eval_every = num(&flag, value()),
            "--eval-subset" => a.eval_subset = num(&flag, value()),
            "--eval-offset" => a.eval_offset = num(&flag, value()),
            "--fp-eval" => {
                a.fp_eval = match value().as_str() {
                    "exact" => FpEval::Exact,
                    "predicted" => FpEval::Predicted,
                    "removed" => FpEval::Removed,
                    "channel" => FpEval::Channel,
                    other => usage(&format!("unknown --fp-eval {other:?}")),
                }
            }
            "--load" => a.load = Some(value().into()),
            "--save" => a.save = Some(value().into()),
            "--save-every" => a.save_every = num(&flag, value()),
            "--early-stop-patience" => a.early_stop_patience = num(&flag, value()),
            "--early-stop-min-delta" => a.early_stop_min_delta = num(&flag, value()),
            "--train-log" => a.train_log = Some(value().into()),
            "--queries" => a.queries = num(&flag, value()),
            "--query-offset" => a.query_offset = num(&flag, value()),
            "--beam" => a.beam = num(&flag, value()),
            "--returned" => a.returned = num(&flag, value()),
            "--hypotheses" => a.hypotheses = Some(value().into()),
            "--hypothesis-rows" => a.hypothesis_rows = Some(value().into()),
            "--proposal-temperature" => a.proposal_temperature = Some(num(&flag, value())),
            "--proposal-top-p" => a.proposal_top_p = Some(num(&flag, value())),
            "--proposal-prefixes" => a.proposal_prefixes = Some(value().into()),
            "--diverse-groups" => a.diverse_groups = num(&flag, value()),
            "--diverse-floor" => a.diverse_floor = num(&flag, value()),
            "--diverse-depth2" => a.diverse_depth2 = num(&flag, value()),
            "--fp-guide-alpha" => a.fp_guide_alpha = num(&flag, value()),
            "--guide-predictions" => a.guide_predictions.push(value().into()),
            "--multi-prefixes" => a.multi_prefixes = Some(value().into()),
            "--gumbel-temp" => a.gumbel_temp = num(&flag, value()),
            "--hybrid" => a.hybrid = true,
            "--lookahead" => a.lookahead = true,
            "--physical-closure" => a.physical_closure = true,
            "--out" => a.out = Some(value().into()),
            "--nll-out" => a.nll_out = Some(value().into()),
            other => usage(&format!("unknown argument {other:?}")),
        }
    }
    if a.vocab.as_os_str().is_empty() || a.validation.as_os_str().is_empty() {
        usage("--vocab and --validation are required");
    }
    if a.steps > 0 && a.train.is_empty() {
        usage("training needs --train");
    }
    if !(0.0..1.0).contains(&a.evidence_dropout) {
        usage("--evidence-dropout must be in [0, 1)");
    }
    if a.batch == 0 || a.beam == 0 || a.max_target == 0 {
        usage("--batch, --beam and --max-target must be positive");
    }
    if !(a.fp_threshold > 0.0 && a.fp_threshold <= 1.0) {
        usage("--fp-threshold must be in (0, 1]");
    }
    if !(a.weight_decay >= 0.0) || !(0.0..=1.0).contains(&a.min_lr_ratio) {
        usage("--weight-decay must not be negative and --min-lr-ratio must be in [0, 1]");
    }
    if a.hypothesis_rows.is_some() && a.hypotheses.is_none() {
        usage("--hypothesis-rows needs --hypotheses");
    }
    if let Some(temperature) = a.proposal_temperature {
        let p = a.proposal_top_p.unwrap_or(0.95);
        if !(temperature.is_finite() && temperature > 0.0 && p > 0.0 && p <= 1.0) {
            usage("proposal temperature must be positive and top-p must be in (0, 1]");
        }
        if !a.encoders || !a.no_spectrum || a.fp_eval != FpEval::Removed
            || a.steps != 0 || a.load.is_none() || a.batch_rows != 0
            || !a.predictions.is_empty() || !a.spectra.is_empty()
        {
            usage("proposal sampling requires a frozen encoder checkpoint, --no-spectrum, --fp-eval removed and ungrouped search");
        }
    } else if a.proposal_top_p.is_some() || a.proposal_prefixes.is_some() {
        usage("proposal top-p and prefixes require --proposal-temperature");
    }
    if a.resume && (a.save.is_none() || a.load.is_some()) {
        usage("--resume continues the run of --save and cannot be combined with --load");
    }
    if !(0.0..=1.0).contains(&a.p_empty)
        || !(0.0..=1.0).contains(&a.p_exact)
        || a.p_empty + a.p_exact > 1.0
        || !(0.0..=1.0).contains(&a.p_real)
    {
        usage("--p-empty, --p-exact and --p-real are probabilities, and the first two sum to at most 1");
    }
    a
}

/// SplitMix64: the shuffle and the per-row source draws.
struct Mix(u64);

impl Mix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn default_row_weight() -> f32 {
    1.0
}

/// One molecule of a `*.lm.jsonl` file.
#[derive(Deserialize, Clone)]
struct Row {
    index: usize,
    key: String,
    tokens: Option<Vec<u32>>,
    formula: Option<Formula>,
    bits: Vec<u16>,
    spectra: Vec<u64>,
    #[serde(default = "default_row_weight")]
    weight: f32,
}

#[derive(Deserialize, Clone)]
struct DpoPair {
    win: Row,
    lose: Row,
}

fn load_dpo_pairs(path: &PathBuf) -> Result<Vec<DpoPair>> {
    let reader = std::io::BufReader::new(std::fs::File::open(path)?);
    let mut pairs = Vec::new();
    for line in reader.lines() {
        let line = line?;
        if !line.trim().is_empty() {
            pairs.push(serde_json::from_str(&line)?);
        }
    }
    Ok(pairs)
}

/// Binary `DFP1` store of `i8`-quantized prior-centered fingerprint predictions `(p - pi)`.
struct DenseFpStore {
    n_bits: usize,
    scale: f32,
    prior: Vec<f32>,
    quant: Vec<i8>,
    by_qid: HashMap<u64, usize>,
}

impl DenseFpStore {
    fn empty(n_bits: usize) -> Self {
        Self {
            n_bits,
            scale: 127.0,
            prior: vec![0.0; n_bits],
            quant: Vec::new(),
            by_qid: HashMap::new(),
        }
    }

    fn load(paths: &[PathBuf], expected_bits: usize) -> Result<Self> {
        if paths.is_empty() {
            return Ok(Self::empty(expected_bits));
        }
        let mut store = Self::empty(expected_bits);
        let mut prior_loaded = false;
        for path in paths {
            let bytes = std::fs::read(path)?;
            if bytes.len() < 16 || &bytes[0..4] != b"DFP1" {
                return Err(Error::config(format!(
                    "{}: invalid DFP1 binary header",
                    path.display()
                )));
            }
            let n_bits = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
            let n_rows = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
            let scale = f32::from_le_bytes(bytes[12..16].try_into().unwrap());
            if n_bits != expected_bits || !(scale.is_finite() && scale > 0.0) {
                return Err(Error::config(format!(
                    "{}: DFP1 n_bits={n_bits} (expected {expected_bits}), scale={scale}",
                    path.display()
                )));
            }
            let prior_end = 16 + 4 * n_bits;
            let qids_end = prior_end + 8 * n_rows;
            let quant_end = qids_end + n_rows * n_bits;
            if bytes.len() != quant_end {
                return Err(Error::config(format!(
                    "{}: DFP1 byte len {} != expected {quant_end}",
                    path.display(),
                    bytes.len()
                )));
            }
            if !prior_loaded {
                for b in 0..n_bits {
                    let off = 16 + 4 * b;
                    store.prior[b] = f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
                }
                store.scale = scale;
                prior_loaded = true;
            }
            let base_slot = store.quant.len() / n_bits;
            let quant_src: &[i8] = unsafe {
                std::slice::from_raw_parts(bytes[qids_end..quant_end].as_ptr() as *const i8, n_rows * n_bits)
            };
            store.quant.extend_from_slice(quant_src);
            for r in 0..n_rows {
                let off = prior_end + 8 * r;
                let qid = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
                store.by_qid.insert(qid, base_slot + r);
            }
        }
        Ok(store)
    }

    fn build_row(&self, source: &str, row: &Row, chosen_spec: Option<u64>) -> (Vec<f32>, f32) {
        self.build_row_with_jitter(source, row, chosen_spec, 0.0, None)
    }

    fn build_row_with_jitter(
        &self,
        source: &str,
        row: &Row,
        chosen_spec: Option<u64>,
        jitter_std: f32,
        mut rng: Option<&mut Mix>,
    ) -> (Vec<f32>, f32) {
        if self.n_bits == 0 || source == "empty" {
            return (vec![0.0f32; self.n_bits], 0.0);
        }
        if source == "exact" {
            let mut out = Vec::with_capacity(self.n_bits);
            for &pi in &self.prior {
                out.push(-pi);
            }
            for &bit in &row.bits {
                let idx = usize::from(bit);
                if idx < self.n_bits {
                    out[idx] += 1.0;
                }
            }
            return (out, 1.0);
        }
        let slot_opt = chosen_spec
            .and_then(|id| self.by_qid.get(&id).copied())
            .or_else(|| row.spectra.iter().find_map(|id| self.by_qid.get(id).copied()));
        if let Some(slot) = slot_opt {
            let inv = 1.0 / self.scale;
            let q = &self.quant[slot * self.n_bits..(slot + 1) * self.n_bits];
            let mut out: Vec<f32> = q.iter().map(|&v| (v as f32) * inv).collect();
            if jitter_std > 0.0
                && let Some(r) = rng.as_deref_mut()
            {
                // Symmetric zero-mean triangular perturbation in `[-2.45 * std, +2.45 * std]` matching variance `std^2`
                let amp = jitter_std * 2.449_489_8;
                for (val, &pi) in out.iter_mut().zip(self.prior.iter()) {
                    let noise = ((r.unit() + r.unit() - 1.0) as f32) * amp;
                    *val = (*val + noise).clamp(-pi, 1.0 - pi);
                }
            }
            (out, 1.0)
        } else {
            (vec![0.0f32; self.n_bits], 0.0)
        }
    }
}

fn load_rows(path: &PathBuf) -> Result<Vec<Row>> {
    let reader = std::io::BufReader::new(std::fs::File::open(path)?);
    let mut rows = Vec::new();
    for line in reader.lines() {
        let line = line?;
        if !line.trim().is_empty() {
            rows.push(serde_json::from_str(&line)?);
        }
    }
    Ok(rows)
}

fn load_predictions(
    paths: &[PathBuf],
    max_bits: usize,
) -> Result<HashMap<u64, Vec<(u16, f32)>>> {
    let mut out: HashMap<u64, Vec<(u16, f32)>> = HashMap::new();
    for path in paths {
        let reader = std::io::BufReader::new(std::fs::File::open(path)?);
        for line in reader.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let value: serde_json::Value = serde_json::from_str(&line)?;
            let digits: String = value["id"]
                .as_str()
                .unwrap_or("")
                .chars()
                .filter(char::is_ascii_digit)
                .collect();
            let Ok(id) = digits.parse::<u64>() else {
                return Err(Error::config(format!("{}: a row has no numeric id", path.display())));
            };
            let pairs = value["bits"]
                .as_array()
                .map(|bits| {
                    bits.iter()
                        .filter_map(|pair| {
                            let bit = pair[0].as_u64().filter(|&bit| (bit as usize) < max_bits)?;
                            Some((bit as u16, pair[1].as_f64()? as f32))
                        })
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            out.entry(id).or_default().extend(pairs);
        }
    }
    Ok(out)
}

/// Load compact `SPEC1` binary spectral evidence files directly keyed by `qid` (`u64`).
///
/// Format:
/// - `b"SPEC1"` (5 bytes)
/// - `n_rows: u32 LE`
/// - Repeated `n_rows` times:
///   - `qid: u64 LE`
///   - `precursor_mz_uda: u32 LE`
///   - `neutral_mass_uda: u32 LE`
///   - `adduct: u16 LE` (`0` or `1..=5`)
///   - `n_peaks: u16 LE`
///   - `n_peaks` records of `(mz_uda: u32 LE, rel_it: f32 LE)`
fn load_spectra_bins(paths: &[PathBuf], out: &mut HashMap<u64, SpectrumEvidence>) -> Result<()> {
    for path in paths {
        let bytes = std::fs::read(path)?;
        if bytes.len() < 9 || &bytes[..5] != b"SPEC1" {
            return Err(Error::config(format!(
                "{}: invalid SPEC1 header",
                path.display()
            )));
        }
        let n_rows = u32::from_le_bytes(bytes[5..9].try_into().unwrap()) as usize;
        let mut cur = 9usize;
        for row_idx in 0..n_rows {
            if cur + 20 > bytes.len() {
                return Err(Error::config(format!(
                    "{}: truncated SPEC1 row {row_idx}",
                    path.display()
                )));
            }
            let qid = u64::from_le_bytes(bytes[cur..cur + 8].try_into().unwrap());
            let precursor_mz = u32::from_le_bytes(bytes[cur + 8..cur + 12].try_into().unwrap());
            let neutral_mass = u32::from_le_bytes(bytes[cur + 12..cur + 16].try_into().unwrap());
            let adduct = u16::from_le_bytes(bytes[cur + 16..cur + 18].try_into().unwrap());
            let n_peaks = u16::from_le_bytes(bytes[cur + 18..cur + 20].try_into().unwrap()) as usize;
            cur += 20;
            let need = n_peaks * 8;
            if cur + need > bytes.len() {
                return Err(Error::config(format!(
                    "{}: truncated SPEC1 peaks at row {row_idx}",
                    path.display()
                )));
            }
            let mut peaks = Vec::with_capacity(n_peaks);
            for _ in 0..n_peaks {
                let mz = u32::from_le_bytes(bytes[cur..cur + 4].try_into().unwrap());
                let it = f32::from_le_bytes(bytes[cur + 4..cur + 8].try_into().unwrap());
                cur += 8;
                if mz > 0 && it.is_finite() && it > 0.0 {
                    peaks.push((mz, it));
                }
            }
            let ev = SpectrumEvidence {
                peaks,
                precursor_mz: precursor_mz.max(1),
                adduct: if adduct <= 5 { adduct } else { 0 },
                neutral_mass: neutral_mass.max(1),
            };
            ev.validate()?;
            out.insert(qid, ev);
        }
    }
    Ok(())
}

/// Spectral evidence of every spectrum of the given exports, by spectrum id.
fn load_spectra(paths: &[PathBuf]) -> Result<HashMap<u64, SpectrumEvidence>> {
    let mut out = HashMap::new();
    for path in paths {
        for molecule in &ExportFile::load(path)?.molecules {
            for spectrum in &molecule.spectra {
                let Some(neutral) = neutral_mass_of(spectrum.precursor_mz_udalton, spectrum.adduct)
                else {
                    continue;
                };
                out.insert(
                    spectrum.spectrum_id,
                    SpectrumEvidence {
                        peaks: spectrum
                            .mz_udalton
                            .iter()
                            .zip(spectrum.intensity.iter())
                            .map(|(&mz, &intensity)| (mz, intensity as f32))
                            .collect(),
                        precursor_mz: spectrum.precursor_mz_udalton,
                        adduct: spectrum.adduct,
                        neutral_mass: neutral,
                    },
                );
            }
        }
    }
    Ok(out)
}

/// The decoder: a plain sequence model reading a prefix, or the model with
/// conditioning encoders.
enum Net {
    Prefix(Mamba3Lm<R, f32>),
    Encoders(MotifModel<R, f32>),
}

impl Net {
    fn parameters(&self) -> Vec<Param<R, f32>> {
        match self {
            Net::Prefix(model) => model.parameters(),
            Net::Encoders(model) => model.parameters(),
        }
    }

    fn num_parameters(&self) -> usize {
        match self {
            Net::Prefix(model) => model.num_parameters(),
            Net::Encoders(model) => model.num_parameters(),
        }
    }

    fn set_training(&self, training: bool) {
        match self {
            Net::Prefix(model) => model.set_training(training),
            Net::Encoders(model) => model.set_training(training),
        }
    }

    fn restore(&self, checkpoint: &Checkpoint) -> Result<()> {
        match self {
            Net::Prefix(model) => checkpoint.restore(model, true),
            Net::Encoders(model) => checkpoint.restore(model, true),
        }
    }

    fn capture(&self, step: u64) -> Checkpoint {
        match self {
            Net::Prefix(model) => Checkpoint::capture(model, step),
            Net::Encoders(model) => Checkpoint::capture(model, step),
        }
    }

    fn uses_spectrum(&self) -> bool {
        matches!(self, Net::Encoders(model) if model.config().spectrum_slots > 0)
    }
}

/// One query of a batch: the molecule and the evidence it is read with.
struct Item<'a> {
    row: &'a Row,
    fingerprint: SparseFingerprint,
    dense_fp: Option<(Vec<f32>, f32)>,
    spectrum: Option<&'a SpectrumEvidence>,
}

/// A training or validation batch in the form its decoder reads.
enum NetBatch {
    /// Inputs `[batch, PREFIX_LEN + T - 1]` and targets `[batch, T]`.
    Prefix {
        inputs: IdTensor<R>,
        targets: IdTensor<R>,
        width: usize,
        pos_weights: Option<Vec<f32>>,
    },
    /// Inputs `[batch, T]` (the start token, then the target shifted by
    /// one), targets `[batch, T]` and the conditioning inputs.
    Encoders {
        inputs: IdTensor<R>,
        targets: IdTensor<R>,
        targets_host: Vec<u32>,
        formulas: Vec<Formula>,
        fingerprints: FingerprintBatch,
        dense_fp: Option<(Vec<f32>, Vec<f32>)>,
        spectra: Option<SpectrumBatch>,
        pos_weights: Option<Vec<f32>>,
        dpo_pair_mode: bool,
    },
}

/// A prefix padded on the left to [`PREFIX_LEN`]. Padding ids pass through
/// the recurrent stack like any other, so the amount of padding is part of
/// what the decoder is conditioned on: training, validation and search all
/// use this one function, which makes a query's conditioning the same in all
/// three and independent of what else is in its batch.
fn padded_prefix(layout: &Layout, formula: &Formula, fingerprint: &SparseFingerprint) -> Vec<u32> {
    let prefix = layout.prefix(formula, fingerprint);
    let mut out = vec![PAD; PREFIX_LEN - prefix.len()];
    out.extend(prefix);
    out
}

fn build_batch_with_mode(
    net: &Net,
    layout: &Layout,
    items: &[Item],
    dpo_pair_mode: bool,
    device: &Device<R>,
) -> Result<(NetBatch, usize)> {
    let width = items
        .iter()
        .map(|item| item.row.tokens.as_ref().map_or(0, Vec::len))
        .max()
        .unwrap_or(1)
        .max(1);
    let mut targets = Vec::with_capacity(items.len() * width);
    let mut tokens = 0;
    for item in items {
        let target = item.row.tokens.as_ref().expect("batch rows carry tokens");
        targets.extend_from_slice(target);
        targets.extend(std::iter::repeat_n(PAD, width - target.len()));
        tokens += target.len();
    }
    let has_custom_weights = items.iter().any(|it| (it.row.weight - 1.0).abs() > 1e-6);
    let pos_weights = if has_custom_weights {
        let mut pw = Vec::with_capacity(items.len() * width);
        for item in items {
            let w = item.row.weight.max(0.0);
            pw.extend(std::iter::repeat_n(w, width));
        }
        Some(pw)
    } else {
        None
    };
    let targets_host = targets.clone();
    let targets = IdTensor::from_slice(&targets, vec![items.len(), width], device)?;
    let formula_of = |item: &Item| *item.row.formula.as_ref().expect("batch rows carry a formula");
    let batch = match net {
        Net::Prefix(_) => {
            let seq = PREFIX_LEN + width - 1;
            let mut inputs = Vec::with_capacity(items.len() * seq);
            for item in items {
                let target = item.row.tokens.as_ref().expect("checked above");
                inputs.extend(padded_prefix(layout, &formula_of(item), &item.fingerprint));
                inputs.extend_from_slice(&target[..target.len() - 1]);
                inputs.extend(std::iter::repeat_n(PAD, width - target.len()));
            }
            NetBatch::Prefix {
                inputs: IdTensor::from_host(inputs, vec![items.len(), seq], device)?,
                targets,
                width,
                pos_weights,
            }
        }
        Net::Encoders(model) => {
            let mut inputs = Vec::with_capacity(items.len() * width);
            for item in items {
                let target = item.row.tokens.as_ref().expect("checked above");
                inputs.push(model.start_token());
                inputs.extend_from_slice(&target[..target.len() - 1]);
                inputs.extend(std::iter::repeat_n(PAD, width - target.len()));
            }
            let fingerprints: Vec<SparseFingerprint> =
                items.iter().map(|item| item.fingerprint.clone()).collect();
            let spectra: Vec<Option<&SpectrumEvidence>> =
                items.iter().map(|item| item.spectrum).collect();
            let cfg = model.config();
            let dense_fp = if cfg.dense_fp_tokens > 0 {
                let mut flat_x = Vec::with_capacity(items.len() * cfg.fingerprint_bits);
                let mut pres = Vec::with_capacity(items.len());
                for item in items {
                    if let Some((ref row_x, p)) = item.dense_fp {
                        flat_x.extend_from_slice(row_x);
                        pres.push(p);
                    } else {
                        flat_x.extend(std::iter::repeat_n(0.0f32, cfg.fingerprint_bits));
                        pres.push(0.0f32);
                    }
                }
                Some((flat_x, pres))
            } else {
                None
            };
            NetBatch::Encoders {
                inputs: IdTensor::from_host(inputs, vec![items.len(), width], device)?,
                targets,
                targets_host,
                formulas: items.iter().map(formula_of).collect(),
                fingerprints: FingerprintBatch::build_with(
                    &fingerprints,
                    cfg.fingerprint_slots,
                    cfg.fingerprint_bits,
                    cfg.signed_fp_buckets,
                )?,
                dense_fp,
                spectra: if net.uses_spectrum() {
                    Some(SpectrumBatch::build(&spectra, SPECTRUM_SLOTS)?)
                } else {
                    None
                },
                pos_weights,
                dpo_pair_mode,
            }
        }
    };
    Ok((batch, tokens))
}

fn build_batch(
    net: &Net,
    layout: &Layout,
    items: &[Item],
    device: &Device<R>,
) -> Result<(NetBatch, usize)> {
    build_batch_with_mode(net, layout, items, false, device)
}

/// Next-token loss over the target tokens only.
struct MotifTask<'a> {
    net: &'a Net,
    vocab: &'a MotifVocab,
    params: Vec<Param<R, f32>>,
    training: Cell<bool>,
    device: &'a Device<R>,
    ce_chunk: usize,
    masked_loss: bool,
    dpo_beta: f32,
    dpo_margin: f32,
    dpo_sft_weight: f32,
}

impl MotifTask<'_> {
    fn batch_loss(&self, batch: &NetBatch, train: bool) -> Result<Var<R, f32>> {
        let config = CrossEntropyConfig::default().with_ignore_index(PAD);
        match (self.net, batch) {
            (
                Net::Prefix(model),
                NetBatch::Prefix {
                    inputs,
                    targets,
                    width,
                    pos_weights,
                },
            ) => {
                let hidden = model.hidden(inputs, train)?;
                let window = hidden.slice(1, PREFIX_LEN - 1, *width)?;
                let pw = if train { pos_weights.as_deref() } else { None };
                cross_entropy_weighted(&model.logits_from(&window)?, targets, config, pw)
            }
            (
                Net::Encoders(model),
                NetBatch::Encoders {
                    inputs,
                    targets,
                    targets_host,
                    formulas,
                    fingerprints,
                    dense_fp,
                    spectra,
                    pos_weights,
                    dpo_pair_mode,
                },
            ) => {
                let dense_ref = dense_fp
                    .as_ref()
                    .map(|(fx, pr)| (fx.as_slice(), pr.as_slice()));
                let conditioning = model.encode_with_dense(
                    formulas,
                    fingerprints,
                    dense_ref,
                    spectra.as_ref(),
                    self.device,
                )?;
                let pw = if train { pos_weights.as_deref() } else { None };
                let b = formulas.len();
                let width = targets_host.len() / b.max(1);
                let classes = model.config().n_out_padded();

                if *dpo_pair_mode && train && b >= 2 && b.is_multiple_of(2) {
                    let mut logits = model.logits_with_targets(
                        inputs,
                        Some(targets_host),
                        Some(self.vocab),
                        &conditioning,
                    )?;
                    if self.masked_loss {
                        let legal_vec = build_legal_logit_mask(
                            self.vocab,
                            formulas,
                            targets_host,
                            b,
                            width,
                            classes,
                        );
                        let legal_t = Tensor::<R, f32>::from_f32(
                            &legal_vec,
                            vec![b, width, classes],
                            self.device,
                        )?;
                        logits = logits.mask_logits(&legal_t)?;
                    }
                    let positions = b * width;
                    let flat_logits = logits.reshape(vec![positions, classes])?;
                    let flat_targets = targets.reshape(vec![positions])?;
                    let per_tok = flat_logits.cross_entropy_rows(&flat_targets, 0.0)?;
                    let mut inv_len = vec![0.0f32; positions];
                    for r in 0..b {
                        let cnt = targets_host[r * width..(r + 1) * width]
                            .iter()
                            .filter(|&&id| id != PAD)
                            .count()
                            .max(1) as f32;
                        let inv = 1.0 / cnt;
                        for pos in 0..width {
                            if targets_host[r * width + pos] != PAD {
                                inv_len[r * width + pos] = inv;
                            }
                        }
                    }
                    let inv_var = Var::constant(Tensor::<R, f32>::from_f32(
                        &inv_len,
                        vec![positions],
                        self.device,
                    )?);
                    let avg_nll = per_tok
                        .mul(&inv_var)?
                        .reshape(vec![b, width])?
                        .sum_dim(1)?
                        .reshape(vec![b, 1])?;
                    let n_pairs = b / 2;
                    let mut sel_w = vec![0.0f32; n_pairs * b];
                    let mut sel_l = vec![0.0f32; n_pairs * b];
                    for p in 0..n_pairs {
                        sel_w[p * b + 2 * p] = 1.0;
                        sel_l[p * b + 2 * p + 1] = 1.0;
                    }
                    let sw_var = Var::constant(Tensor::<R, f32>::from_f32(
                        &sel_w,
                        vec![n_pairs, b],
                        self.device,
                    )?);
                    let sl_var = Var::constant(Tensor::<R, f32>::from_f32(
                        &sel_l,
                        vec![n_pairs, b],
                        self.device,
                    )?);
                    let nll_win = sw_var.matmul(&avg_nll)?;
                    let nll_lose = sl_var.matmul(&avg_nll)?;
                    let margin_diff = nll_lose.sub(&nll_win)?;
                    let neg_u = margin_diff
                        .mul_scalar(-self.dpo_beta)
                        .add_scalar(self.dpo_margin);
                    let zeros_p = Var::constant(Tensor::<R, f32>::zeros(
                        vec![n_pairs, 1],
                        self.device,
                    ));
                    let pos_part = neg_u.maximum(&zeros_p)?;
                    let dpo_term = pos_part
                        .add(&neg_u.abs().neg().exp().add_scalar(1.0).log())?
                        .mean()?;
                    let sft_term = nll_win.mean()?.mul_scalar(self.dpo_sft_weight);
                    return sft_term.add(&dpo_term);
                }

                if self.masked_loss || self.ce_chunk == 0 {
                    let mut logits = model.logits_with_targets(
                        inputs,
                        Some(targets_host),
                        Some(self.vocab),
                        &conditioning,
                    )?;
                    if self.masked_loss {
                        let legal_vec = build_legal_logit_mask(
                            self.vocab,
                            formulas,
                            targets_host,
                            b,
                            width,
                            classes,
                        );
                        let legal_t = Tensor::<R, f32>::from_f32(
                            &legal_vec,
                            vec![b, width, classes],
                            self.device,
                        )?;
                        logits = logits.mask_logits(&legal_t)?;
                    }
                    cross_entropy_weighted(&logits, targets, config, pw)
                } else {
                    let hidden = model.final_hidden_with_targets(
                        inputs,
                        Some(targets_host),
                        Some(self.vocab),
                        &conditioning,
                    )?;
                    let head = model.head();
                    let weight = head.weight().var(&hidden);
                    let bias = head.bias().map(|b| b.var(&hidden));
                    linear_cross_entropy_weighted(
                        &hidden,
                        &weight,
                        bias.as_ref(),
                        targets,
                        config,
                        self.ce_chunk,
                        pw,
                    )
                }
            }
            _ => Err(Error::config("a batch built for the other decoder".to_string())),
        }
    }
}

impl TrainStep<R, f32> for MotifTask<'_> {
    type Batch = NetBatch;

    fn parameters(&self) -> Vec<Param<R, f32>> {
        self.params.clone()
    }

    fn loss(&self, batch: &Self::Batch) -> Result<Var<R, f32>> {
        if self.training.get() {
            self.batch_loss(batch, true)
        } else {
            let _guard = mamba3::autograd::no_grad();
            self.batch_loss(batch, false)
        }
    }

    fn set_training(&self, training: bool) {
        self.training.set(training);
        self.net.set_training(training);
    }
}

/// Pad a pre-padding checkpoint's head to `width` output ids.
///
/// Old checkpoints store `head.weight` as `[d, old]` and `head.bias` as
/// `[old]`; the model now builds the head `width` wide. Padded rows/entries
/// (zeros for the weight, `-1e4` for the bias) keep the file loadable. If a
/// key is missing, it is left alone.
fn pad_head(state: &mut StateDict, n_out: usize, width: usize) {
    if let Some(emb) = state.entries.get_mut("token_emb")
        && emb.shape.len() == 2
    {
        let (old_rows, d) = (emb.shape[0], emb.shape[1]);
        let new_rows = n_out + 1;
        if old_rows >= 2 && old_rows < new_rows && emb.data.len() == old_rows * d {
            let old_out = old_rows - 1;
            let mut data = Vec::with_capacity(new_rows * d);
            data.extend_from_slice(&emb.data[..old_out * d]);
            data.extend(std::iter::repeat_n(0.0f32, (n_out - old_out) * d));
            data.extend_from_slice(&emb.data[old_out * d..]);
            emb.data = data;
            emb.shape = vec![new_rows, d];
            eprintln!("expanded token_emb {old_rows} -> {new_rows}");
        }
    }
    let mut padded: Option<(usize, usize)> = None;
    if let Some(weight) = state.entries.get_mut("head.weight") {
        if weight.shape.len() == 2 {
            let (d, old) = (weight.shape[0], weight.shape[1]);
            if old < width && weight.data.len() == d * old {
                let mut data = Vec::with_capacity(d * width);
                for row in 0..d {
                    data.extend_from_slice(&weight.data[row * old..(row + 1) * old]);
                    data.extend(std::iter::repeat_n(0.0f32, width - old));
                }
                weight.data = data;
                weight.shape = vec![d, width];
                padded = Some((old, width));
            }
        }
    }
    if let Some(bias) = state.entries.get_mut("head.bias") {
        if bias.shape.len() == 1 {
            let old = bias.shape[0];
            if old < width && bias.data.len() == old {
                let active_end = n_out.max(old).min(width);
                bias.data.extend(std::iter::repeat_n(-2.0_f32, active_end - old));
                bias.data.extend(std::iter::repeat_n(-1.0e4_f32, width - active_end));
                bias.shape = vec![width];
                if padded.is_none() {
                    padded = Some((old, width));
                }
            }
        }
    }
    if let Some((old, new)) = padded {
        eprintln!("padded head {old} -> {new}");
    }
}

/// Core-preserving hybrid vocabulary grafting (`G7`):
/// Preserves `[0 .. MOTIF_BASE + old_motifs)` bit-for-bit, initializes newly inserted
/// rare-ring motif rows `[MOTIF_BASE + old_motifs .. MOTIF_BASE + new_motifs)` with small
/// deterministic weights (`std = 0.015`, bias `-4.0`), shifts the `MAX_GRAPH_ATOMS` `CLOSE`
/// token block cleanly to `[MOTIF_BASE + new_motifs .. +MAX_GRAPH_ATOMS)`, and preserves `start_token`.
fn graft_hybrid_head(state: &mut StateDict, n_out: usize, width: usize, seed: u64) {
    let mb = MOTIF_BASE as usize;
    let close_cnt = MAX_GRAPH_ATOMS;
    let mut r = Mix(seed ^ 0x6772_6166_745F_6837);
    let mut old_n_out_detected: Option<usize> = None;

    if let Some(emb) = state.entries.get_mut("token_emb")
        && emb.shape.len() == 2
    {
        let (old_rows, d) = (emb.shape[0], emb.shape[1]);
        let new_rows = n_out + 1;
        if old_rows >= mb + close_cnt + 1
            && n_out > old_rows - 1
            && emb.data.len() == old_rows * d
        {
            let old_n_out = old_rows - 1;
            old_n_out_detected = Some(old_n_out);
            let old_motifs = old_n_out - mb - close_cnt;
            let new_motifs = n_out - mb - close_cnt;
            let core_end = mb + old_motifs;
            let added = new_motifs - old_motifs;
            let mut data = Vec::with_capacity(new_rows * d);
            // 1. `[0 .. core_end)`: PAD, END, BONDS, ATOMS, and all `old_motifs` core motifs
            data.extend_from_slice(&emb.data[..core_end * d]);
            // 2. `[core_end .. core_end + added)`: newly grafted rare-ring motif rows
            for _ in 0..(added * d) {
                let u = ((r.unit() + r.unit() - 1.0) as f32) * 0.0367;
                data.push(u);
            }
            // 3. `CLOSE` block `[core_end .. core_end + close_cnt)` + `start_token` (`old_n_out`)
            data.extend_from_slice(&emb.data[core_end * d..]);
            assert_eq!(data.len(), new_rows * d);
            emb.data = data;
            emb.shape = vec![new_rows, d];
            eprintln!(
                "grafted hybrid token_emb: old_motifs={old_motifs} -> new_motifs={new_motifs} ({old_rows} -> {new_rows})"
            );
        }
    }

    let Some(old_n_out) = old_n_out_detected else {
        pad_head(state, n_out, width);
        return;
    };
    let old_motifs = old_n_out - mb - close_cnt;
    let new_motifs = n_out - mb - close_cnt;
    let core_end = mb + old_motifs;
    let added = new_motifs - old_motifs;

    if let Some(weight) = state.entries.get_mut("head.weight")
        && weight.shape.len() == 2
    {
        let (d, old_w) = (weight.shape[0], weight.shape[1]);
        if old_w >= old_n_out && width >= n_out && weight.data.len() == d * old_w {
            let mut data = Vec::with_capacity(d * width);
            for row in 0..d {
                let src = &weight.data[row * old_w..(row + 1) * old_w];
                data.extend_from_slice(&src[..core_end]);
                for _ in 0..added {
                    let u = ((r.unit() + r.unit() - 1.0) as f32) * 0.0367;
                    data.push(u);
                }
                data.extend_from_slice(&src[core_end..core_end + close_cnt]);
                data.extend(std::iter::repeat_n(0.0f32, width - n_out));
            }
            assert_eq!(data.len(), d * width);
            weight.data = data;
            weight.shape = vec![d, width];
            eprintln!("grafted hybrid head.weight: [d={d}, {old_w}] -> [d={d}, {width}]");
        }
    }

    if let Some(bias) = state.entries.get_mut("head.bias")
        && bias.shape.len() == 1
    {
        let old_w = bias.shape[0];
        if old_w >= old_n_out && width >= n_out && bias.data.len() == old_w {
            let mut data = Vec::with_capacity(width);
            data.extend_from_slice(&bias.data[..core_end]);
            data.extend(std::iter::repeat_n(-4.0_f32, added));
            data.extend_from_slice(&bias.data[core_end..core_end + close_cnt]);
            data.extend(std::iter::repeat_n(-1.0e4_f32, width - n_out));
            assert_eq!(data.len(), width);
            bias.data = data;
            bias.shape = vec![width];
            eprintln!("grafted hybrid head.bias: [{old_w}] -> [{width}]");
        }
    }
}

/// Beam search for one query and one formula ([`beam_search`]).
///
/// The prefix decoder prefills the padded prefix and then takes one cached
/// step per token; the encoder decoder encodes the query once and steps
/// against that memory. Either way the cache rows are reordered to each kept
/// hypothesis's parent before a step.
#[allow(clippy::too_many_arguments)]
fn search(
    net: &Net,
    vocab: &MotifVocab,
    layout: &Layout,
    formula: &Formula,
    fingerprint: &SparseFingerprint,
    dense_fp: Option<(&[f32], f32)>,
    spectrum: Option<&SpectrumEvidence>,
    width: usize,
    max_tokens: usize,
    sampling: Option<proposal::Sampling<'_>>,
    diverse_groups: usize,
    diverse_floor: usize,
    fp_weights: Option<&[f32]>,
    multi_prefixes: &[Vec<u32>],
    gumbel_temp: f64,
    cfg_scale: f64,
    seed: u64,
    device: &Device<R>,
) -> Result<BeamOutput> {
    let n_out = layout.n_out as usize;
    match net {
        Net::Prefix(model) => {
            let prefix = padded_prefix(layout, formula, fingerprint);
            let mut cache = model.empty_cache(1, device);
            let ids = IdTensor::from_slice(&prefix, vec![1, prefix.len()], device)?;
            let prefill = model.forward_cached(&ids, &mut cache)?;
            let first = prefill
                .slice(1, prefix.len() - 1, 1)?
                .slice(2, 0, n_out)?
                .to_f32();
            let mut rows = 1usize;
            beam_search(vocab, formula, n_out, first, width, max_tokens, |parents, tokens| {
                let parent_ids = IdTensor::from_slice(parents, vec![parents.len()], device)?;
                cache = gather_lm_cache(&cache, &parent_ids, rows)?;
                rows = parents.len();
                let step = IdTensor::from_slice(tokens, vec![tokens.len(), 1], device)?;
                Ok(model
                    .forward_cached(&step, &mut cache)?
                    .slice(2, 0, n_out)?
                    .to_f32())
            })
        }
        Net::Encoders(model) => {
            let cfg = model.config();
            let n_out = cfg.n_out_padded();
            let fingerprints = FingerprintBatch::build_with(
                std::slice::from_ref(fingerprint),
                cfg.fingerprint_slots,
                cfg.fingerprint_bits,
                cfg.signed_fp_buckets,
            )?;
            let spectra = if net.uses_spectrum() {
                Some(SpectrumBatch::build(&[spectrum], SPECTRUM_SLOTS)?)
            } else {
                None
            };
            let pres_arr = dense_fp.map(|(_, p)| [p]);
            let dense_in = dense_fp
                .zip(pres_arr.as_ref())
                .map(|((x, _), p)| (x, p.as_slice()));
            let conditioning = model.encode_with_dense(
                std::slice::from_ref(formula),
                &fingerprints,
                dense_in,
                spectra.as_ref(),
                device,
            )?;
            let mut state = model.start(&conditioning, device)?;
            let start = IdTensor::from_slice(&[model.start_token()], vec![1], device)?;
            let mut first = model.step_with_machines(&mut state, &start, None, device)?.to_f32();
            let mut state_uncond = if cfg_scale.abs() > 1e-9 {
                let empty_fp = FingerprintBatch::build_with(
                    &[SparseFingerprint { entries: Vec::new() }],
                    cfg.fingerprint_slots,
                    cfg.fingerprint_bits,
                    cfg.signed_fp_buckets,
                )?;
                let cond_u = model.encode_with_dense(
                    std::slice::from_ref(formula),
                    &empty_fp,
                    None,
                    spectra.as_ref(),
                    device,
                )?;
                let mut su = model.start(&cond_u, device)?;
                let fu = model.step_with_machines(&mut su, &start, None, device)?.to_f32();
                for (lc, &lu) in first.iter_mut().zip(fu.iter()) {
                    *lc = ((1.0 + cfg_scale) * f64::from(*lc) - cfg_scale * f64::from(lu)) as f32;
                }
                Some(su)
            } else {
                None
            };
            let limit = max_tokens.min(cfg.max_tokens);
            let mut advance = |parents: &[u32], tokens: &[u32], machines: &[&MotifMachine]| {
                let rows = parents.len();
                let padded = rows.div_ceil(32) * 32;
                let mut parents_padded = parents.to_vec();
                parents_padded.resize(padded, *parents.last().expect("beam_search never advances with no rows"));
                let mut tokens_padded = tokens.to_vec();
                tokens_padded.resize(padded, *tokens.last().expect("beam_search never advances with no rows"));
                let last_mach = *machines.last().expect("beam_search never advances with no rows");
                let mut mach_padded: Vec<Option<&MotifMachine>> =
                    machines.iter().map(|&m| Some(m)).collect();
                mach_padded.resize(padded, Some(last_mach));
                model.gather_host(&mut state, &parents_padded, device)?;
                let step = IdTensor::from_slice(&tokens_padded, vec![padded], device)?;
                let mut logits = model
                    .step_with_machines(&mut state, &step, Some(&mach_padded), device)?
                    .to_f32();
                logits.truncate(rows * n_out);
                if let Some(ref mut su) = state_uncond {
                    model.gather_host(su, &parents_padded, device)?;
                    let mut lu = model
                        .step_with_machines(su, &step, Some(&mach_padded), device)?
                        .to_f32();
                    lu.truncate(rows * n_out);
                    for (lc, &u_val) in logits.iter_mut().zip(lu.iter()) {
                        *lc = ((1.0 + cfg_scale) * f64::from(*lc) - cfg_scale * f64::from(u_val)) as f32;
                    }
                }
                Ok(logits)
            };
            match sampling {
                Some(settings) => proposal::sample(vocab, formula, first, width, limit, settings, &mut advance),
                None if diverse_groups > 0 || fp_weights.is_some() || !multi_prefixes.is_empty() || gumbel_temp > 0.0 => {
                    let gcfg = GuidedBeamGroup {
                        budget: formula,
                        width,
                        max_tokens: limit,
                        diverse_groups,
                        diverse_floor,
                        fp_weights,
                        prefixes: multi_prefixes,
                        gumbel_temp,
                        seed,
                    };
                    beam_search_guided(vocab, &gcfg, n_out, first, &mut advance)
                }
                None => beam_search_with_machines(vocab, formula, n_out, first, width, limit, &mut advance),
            }
        }
    }
}

/// One formula of one query, to be searched: what [`search`] takes.
struct SearchJob<'a> {
    formula: &'a Formula,
    fingerprint: &'a SparseFingerprint,
    dense_fp: Option<(&'a [f32], f32)>,
    spectrum: Option<&'a SpectrumEvidence>,
    width: usize,
    max_tokens: usize,
    diverse_groups: usize,
    diverse_floor: usize,
    fp_weights: Option<&'a [f32]>,
    multi_prefixes: &'a [Vec<u32>],
    gumbel_temp: f64,
    cfg_scale: f64,
    seed: u64,
}

/// [`search`] for several jobs with one decoder call per step
/// ([`beam_search_groups_guided`]): the jobs are encoded as one batch and every job
/// has a block of the decoder's rows.
fn search_groups(
    model: &MotifModel<R, f32>,
    uses_spectrum: bool,
    vocab: &MotifVocab,
    jobs: &[SearchJob<'_>],
    threads: usize,
    device: &Device<R>,
) -> Result<Vec<BeamOutput>> {
    let cfg = model.config();
    let n_out = cfg.n_out_padded();
    let last = jobs.len() - 1;
    let padded = jobs.len().div_ceil(32) * 32;
    let at = |i: usize| &jobs[i.min(last)];
    let formulas: Vec<Formula> = (0..padded).map(|i| *at(i).formula).collect();
    let prints: Vec<SparseFingerprint> = (0..padded).map(|i| at(i).fingerprint.clone()).collect();
    let fingerprints = FingerprintBatch::build_with(
        &prints,
        cfg.fingerprint_slots,
        cfg.fingerprint_bits,
        cfg.signed_fp_buckets,
    )?;
    let spectra = if uses_spectrum {
        let evidence: Vec<Option<&SpectrumEvidence>> = (0..padded).map(|i| at(i).spectrum).collect();
        Some(SpectrumBatch::build(&evidence, SPECTRUM_SLOTS)?)
    } else {
        None
    };
    let dense_buf = if cfg.dense_fp_tokens > 0 {
        let mut fx = Vec::with_capacity(padded * cfg.fingerprint_bits);
        let mut pr = Vec::with_capacity(padded);
        for i in 0..padded {
            if let Some((row_x, p)) = at(i).dense_fp {
                fx.extend_from_slice(row_x);
                pr.push(p);
            } else {
                fx.extend(std::iter::repeat_n(0.0f32, cfg.fingerprint_bits));
                pr.push(0.0f32);
            }
        }
        Some((fx, pr))
    } else {
        None
    };
    let conditioning = model.encode_with_dense(
        &formulas,
        &fingerprints,
        dense_buf.as_ref().map(|(fx, pr)| (fx.as_slice(), pr.as_slice())),
        spectra.as_ref(),
        device,
    )?;
    let mut state = model.start_groups(&conditioning, device)?;
    let start = IdTensor::from_slice(&vec![model.start_token(); padded], vec![padded], device)?;
    let mut first = model.step_with_machines(&mut state, &start, None, device)?.to_f32();
    let cfg_scale = jobs[0].cfg_scale;
    let mut state_uncond = if cfg_scale.abs() > 1e-9 {
        let empty_prints = vec![SparseFingerprint { entries: Vec::new() }; padded];
        let empty_fps = FingerprintBatch::build_with(
            &empty_prints,
            cfg.fingerprint_slots,
            cfg.fingerprint_bits,
            cfg.signed_fp_buckets,
        )?;
        let cond_u = model.encode_with_dense(&formulas, &empty_fps, None, spectra.as_ref(), device)?;
        let mut su = model.start_groups(&cond_u, device)?;
        let fu = model.step_with_machines(&mut su, &start, None, device)?.to_f32();
        for (lc, &lu) in first.iter_mut().zip(fu.iter()) {
            *lc = ((1.0 + cfg_scale) * f64::from(*lc) - cfg_scale * f64::from(lu)) as f32;
        }
        Some(su)
    } else {
        None
    };
    let limit = cfg.max_tokens;
    let groups: Vec<GuidedBeamGroup<'_>> = jobs
        .iter()
        .map(|job| GuidedBeamGroup {
            budget: job.formula,
            width: job.width,
            max_tokens: job.max_tokens.min(limit),
            diverse_groups: job.diverse_groups,
            diverse_floor: job.diverse_floor,
            fp_weights: job.fp_weights,
            prefixes: job.multi_prefixes,
            gumbel_temp: job.gumbel_temp,
            seed: job.seed,
        })
        .collect();
    beam_search_groups_guided(
        vocab,
        &groups,
        n_out,
        first,
        32,
        threads,
        |kept, per, parents, tokens, machines| {
            model.gather_groups_host(&mut state, kept, per, parents, device)?;
            let step = IdTensor::from_slice(tokens, vec![tokens.len()], device)?;
            let mut logits = model
                .step_with_machines(&mut state, &step, Some(machines), device)?
                .to_f32();
            if let Some(ref mut su) = state_uncond {
                model.gather_groups_host(su, kept, per, parents, device)?;
                let lu = model
                    .step_with_machines(su, &step, Some(machines), device)?
                    .to_f32();
                for (lc, &u_val) in logits.iter_mut().zip(lu.iter()) {
                    *lc = ((1.0 + cfg_scale) * f64::from(*lc) - cfg_scale * f64::from(u_val)) as f32;
                }
            }
            Ok(logits)
        },
    )
}

fn main() -> Result<()> {
    let args = parse_args();
    // `MAMBA3_MATMUL_PRECISION=bf16|f16`: round the matmul operands to a narrow
    // type on a device with matrix cores (HIP, CUDA); the weights stay f32.
    mamba3::tensor::ops::matmul::try_set_precision_from_env::<R>()?;
    let device = Device::<R>::default();
    let started = Instant::now();
    let mut vocab = MotifVocab::load(&args.vocab)?;
    if args.hybrid {
        vocab.hybrid = true;
    }
    if args.lookahead {
        vocab.lookahead = true;
    }
    vocab.physical_closure = args.physical_closure;
    if args.diverse_depth2 > 0 {
        vocab.diverse_depth2 = args.diverse_depth2;
    }
    let vocab = vocab;
    let layout = Layout::from_vocab(&vocab);
    eprintln!(
        "backend {}; {} motifs (hybrid={}, lookahead={}), {} output ids, {} ids in all",
        device.name(),
        vocab.len(),
        vocab.hybrid,
        vocab.lookahead,
        layout.n_out,
        layout.vocab_size
    );
    let predictions = load_predictions(&args.predictions, args.fp_bits)?;
    if !args.predictions.is_empty() {
        eprintln!("predictions: {} spectra", predictions.len());
    }
    let dense_store = DenseFpStore::load(&args.dense_fp_bins, args.fp_bits)?;
    if !args.dense_fp_bins.is_empty() {
        eprintln!("dense_fp_bins: {} spectra", dense_store.by_qid.len());
    }
    let channel = match &args.fp_channel {
        Some(path) => Some(FingerprintChannel::load(path)?),
        None => None,
    };
    if args.fp_eval == FpEval::Channel && channel.is_none() {
        usage("--fp-eval channel needs --fp-channel");
    }
    if args.fp_eval == FpEval::Predicted && predictions.is_empty() {
        usage("--fp-eval predicted needs --predictions");
    }
    let exact_fp_of = |bits: &[u16]| -> Result<SparseFingerprint> {
        if args.fp_exact_stratified {
            SparseFingerprint::from_bits_stratified(bits, args.fp_bits, args.fp_slots)
        } else {
            SparseFingerprint::from_bits_with(bits, args.fp_bits)
        }
    };

    let net = if args.encoders {
        Net::Encoders(MotifModel::init(
            &MotifModelConfig {
                n_out: layout.n_out as usize,
                d_model: args.d_model,
                layers: args.layers,
                attention_heads: 4,
                d_state: args.d_state,
                max_tokens: args.max_target,
                fingerprint_slots: args.fp_slots,
                fingerprint_bits: args.fp_bits,
                signed_fp_buckets: args.fp_signed,
                fp_family_emb: args.fp_family_emb,
                fp_attention_heads: args.fp_attn,
                step_state: args.step_state,
                dense_fp_tokens: args.dense_fp_tokens,
                dense_fp_hidden: args.dense_fp_hidden,
                spectrum_slots: if args.no_spectrum { 0 } else { SPECTRUM_SLOTS },
                seed: args.seed,
            },
            &device,
        )?)
    } else {
        Net::Prefix(
            Mamba3LmConfig::builder()
                .vocab_size(layout.vocab_size as usize)
                .d_model(args.d_model)
                .n_layers(args.layers)
                .with_ssm(|s| {
                    s.n_heads = (2 * args.d_model / 64).max(1);
                    s.n_groups = s.n_heads;
                    s.head_dim = 64;
                    s.d_state = args.d_state;
                    s.chunk_size = 64;
                })
                .seed(args.seed)
                .build()?
                .init::<R, f32>(&device)?,
        )
    };
    let mut start_step = 0u64;
    if let Some(path) = &args.load {
        let mut checkpoint = Checkpoint::load(path)?;
        if let Net::Encoders(model) = &net {
            if args.graft_hybrid && args.hybrid {
                graft_hybrid_head(
                    &mut checkpoint.state,
                    model.config().n_out,
                    model.config().n_out_padded(),
                    args.seed,
                );
            } else {
                pad_head(
                    &mut checkpoint.state,
                    model.config().n_out,
                    model.config().n_out_padded(),
                );
            }
        }
        net.restore(&checkpoint)?;
        start_step = checkpoint.step;
        eprintln!("loaded {} at step {start_step}", path.display());
    }
    eprintln!(
        "model: {} parameters ({})",
        net.num_parameters(),
        if args.encoders { "encoders" } else { "prefix" }
    );
    let spectra = if net.uses_spectrum() {
        let mut spectra = load_spectra(&args.spectra)?;
        if !args.spectra_bins.is_empty() {
            load_spectra_bins(&args.spectra_bins, &mut spectra)?;
        }
        eprintln!("spectral evidence: {} spectra", spectra.len());
        spectra
    } else {
        HashMap::new()
    };
    let eval_spectrum = |row: &Row| {
        if args.fp_eval == FpEval::Removed {
            None
        } else {
            row.spectra.iter().find_map(|id| spectra.get(id))
        }
    };

    let validation = load_rows(&args.validation)?;
    let eval_fingerprint = |row: &Row| -> Result<SparseFingerprint> {
        Ok(match args.fp_eval {
            FpEval::Exact => exact_fp_of(&row.bits)?,
            FpEval::Removed => SparseFingerprint { entries: Vec::new() },
            FpEval::Predicted => {
                let mut merged: Vec<(u16, f32)> = Vec::new();
                for id in &row.spectra {
                    if let Some(pairs) = predictions.get(id) {
                        merged.extend_from_slice(pairs);
                    }
                }
                if merged.is_empty() {
                    SparseFingerprint { entries: Vec::new() }
                } else {
                    SparseFingerprint::from_probabilities_with(
                        &merged,
                        args.fp_threshold,
                        args.fp_bits,
                        args.fp_signed,
                    )?
                }
            }
            FpEval::Channel => channel
                .as_ref()
                .expect("checked above")
                .sample(&row.bits, args.seed, &row.key, 1)?,
        })
    };
    let eval_dense_fp = |row: &Row, force_removed: bool| -> Option<(Vec<f32>, f32)> {
        if args.dense_fp_tokens == 0 {
            return None;
        }
        if force_removed {
            return Some((vec![0.0f32; args.fp_bits], 0.0));
        }
        let src = match args.fp_eval {
            FpEval::Exact => "exact",
            FpEval::Removed => "empty",
            FpEval::Predicted | FpEval::Channel => "predicted",
        };
        Some(dense_store.build_row(src, row, row.spectra.first().copied()))
    };
    // Validation molecules the alphabet can write and the window can hold.
    let usable = |row: &&Row| {
        row.formula.is_some()
            && row
                .tokens
                .as_ref()
                .is_some_and(|t| t.len() <= args.max_target)
    };
    let eval_rows: Vec<&Row> = validation
        .iter()
        .skip(args.eval_offset)
        .take(args.eval_subset)
        .filter(usable)
        .collect();
    let task = MotifTask {
        params: net.parameters(),
        net: &net,
        vocab: &vocab,
        training: Cell::new(true),
        device: &device,
        ce_chunk: args.ce_chunk,
        masked_loss: args.masked_loss,
        dpo_beta: args.dpo_beta,
        dpo_margin: args.dpo_margin,
        dpo_sft_weight: args.dpo_sft_weight,
    };
    let validation_nll = |task: &MotifTask| -> Result<(f64, f64)> {
        task.set_training(false);
        let mut total = 0.0f64;
        let mut tokens = 0usize;
        for chunk in eval_rows.chunks(args.batch) {
            let items: Vec<Item> = chunk
                .iter()
                .map(|row| {
                    Ok(Item {
                        row,
                        fingerprint: eval_fingerprint(row)?,
                        dense_fp: eval_dense_fp(row, false),
                        spectrum: eval_spectrum(row),
                    })
                })
                .collect::<Result<_>>()?;
            let (batch, count) = build_batch(&net, &layout, &items, &device)?;
            total += f64::from(task.loss(&batch)?.to_f32()[0]) * count as f64;
            tokens += count;
        }
        task.set_training(true);
        Ok((
            total / eval_rows.len().max(1) as f64,
            total / tokens.max(1) as f64,
        ))
    };

    let mut curve = Vec::new();
    let mut train_steps_log = Vec::new();
    let mut early_stopped = false;
    let mut stopped_step = 0u64;
    let mut best_step_recorded = 0u64;
    let mut best_nll_recorded: Option<f64> = None;
    let mut train_log_writer = match &args.train_log {
        Some(path) => {
            if let Some(parent) = path.parent() && !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
            Some(std::io::BufWriter::new(std::fs::File::create(path)?))
        }
        None => None,
    };
    if args.steps > 0 {
        let mut train: Vec<Row> = Vec::new();
        let (mut unwritable, mut too_long, mut rejected) = (0usize, 0usize, 0usize);
        for path in &args.train {
            for row in load_rows(path)? {
                let (Some(tokens), Some(formula)) = (&row.tokens, &row.formula) else {
                    unwritable += 1;
                    continue;
                };
                if tokens.len() > args.max_target {
                    too_long += 1;
                    continue;
                }
                // Every training sequence must be one the mask accepts for
                // its own formula, or the search could never produce it.
                if MotifMachine::run(&vocab, Some(formula), tokens).is_err() {
                    rejected += 1;
                    continue;
                }
                train.push(row);
            }
        }
        eprintln!(
            "train: {} molecules; left out: {unwritable} outside the alphabet, {too_long} over {} tokens, {rejected} rejected by the machine",
            train.len(),
            args.max_target
        );
        if train.is_empty() {
            return Err(Error::config("no training molecule is usable".to_string()));
        }
        if rejected > 0 {
            return Err(Error::config(format!(
                "{rejected} training sequences are not accepted by the machine for their own formula"
            )));
        }
        let config = TrainerConfig::builder()
            .learning_rate(args.lr)
            .schedule(LrSchedule::CosineWithWarmup {
                warmup_steps: args.warmup.min(args.steps.saturating_sub(1)).max(1),
                total_steps: args.steps,
                min_ratio: args.min_lr_ratio,
            })
            .max_grad_norm(1.0)
            .loss_scale(args.loss_scale)
            .build()?;
        let mut trainer = Trainer::new(
            config,
            AdamWConfig::builder()
                .learning_rate(args.lr)
                .weight_decay(args.weight_decay)
                .build()
                .init::<R, f32>(),
        );
        let mut best = f64::INFINITY;
        let mut bad_evals = 0u64;
        // `--resume`: weights, optimizer state, the schedule's position and the
        // best validation loss of the run saved next to `--save`. The order
        // of the rows starts afresh (seeded by the step), so a resumed run is
        // a continuation, not a replay.
        let state_path = args.save.as_ref().map(|save| {
            let mut path = save.clone().into_os_string();
            path.push(".state");
            PathBuf::from(path)
        });
        let mut first_step = 1u64;
        if args.resume {
            let path = state_path.as_ref().expect("checked in parse_args");
            if path.exists() {
                let checkpoint = Checkpoint::load(path)?;
                match &net {
                    Net::Prefix(model) => checkpoint.restore_training(model, trainer.optimizer_mut(), true)?,
                    Net::Encoders(model) => checkpoint.restore_training(model, trainer.optimizer_mut(), true)?,
                };
                trainer.set_step_count(checkpoint.step);
                first_step = checkpoint.step + 1;
                if let Some(value) = checkpoint.metadata.get("best_validation_nll").and_then(|v| v.as_f64()) {
                    best = value;
                }
                // A run started from `--load` numbers its steps from there.
                if let Some(value) = checkpoint.metadata.get("start_step").and_then(|v| v.as_u64()) {
                    start_step = value;
                }
                // `.best` is written before the state that records its loss:
                // a run cut between the two has a better checkpoint than its
                // state knows, which a later, worse evaluation must not replace.
                let mut kept = args.save.clone().expect("checked in parse_args").into_os_string();
                kept.push(".best");
                let kept = PathBuf::from(kept);
                if kept.exists()
                    && let Some(value) = Checkpoint::load(&kept)?.metadata.get("validation_nll").and_then(|v| v.as_f64())
                    && value < best
                {
                    best = value;
                }
                eprintln!("resumed {} at step {} (best validation NLL {best:.3})", path.display(), checkpoint.step);
            } else {
                eprintln!("--resume: no state at {}; starting at step 1", path.display());
            }
        }
        let mut rng = Mix(args.seed ^ 0x6D6F_7469_66 ^ (start_step + first_step - 1).rotate_left(20));
        let mut order: Vec<usize> = (0..train.len()).collect();
        let mut cursor = train.len();
        let mut sources: HashMap<&str, usize> = HashMap::new();
        let mut running = 0.0f64;
        let mut reports = 0usize;
        let clock = Instant::now();
        let mut queued: Vec<QueuedStep<R, f32>> = Vec::new();
        // `--guard`: steps computed again in single precision, since the last
        // report and in all, and the learning rate of the last guarded step.
        let (mut redone, mut redone_total) = (0usize, 0usize);
        let mut guarded_rate = 0.0f32;
        let dpo_data: Vec<DpoPair> = if let Some(ref dpo_path) = args.dpo_pairs {
            let mut valid_pairs = Vec::new();
            for pair in load_dpo_pairs(dpo_path)? {
                let (Some(tw), Some(fw)) = (&pair.win.tokens, &pair.win.formula) else { continue };
                let (Some(tl), Some(fl)) = (&pair.lose.tokens, &pair.lose.formula) else { continue };
                if tw.len() > args.max_target || tl.len() > args.max_target {
                    continue;
                }
                if MotifMachine::run(&vocab, Some(fw), tw).is_ok()
                    && MotifMachine::run(&vocab, Some(fl), tl).is_ok()
                {
                    valid_pairs.push(pair);
                }
            }
            eprintln!("dpo_pairs: {} validated pairs loaded", valid_pairs.len());
            if valid_pairs.is_empty() {
                return Err(Error::config("no usable DPO pairs in --dpo-pairs".to_string()));
            }
            valid_pairs
        } else {
            Vec::new()
        };
        let mut dpo_order: Vec<usize> = (0..dpo_data.len()).collect();
        let mut dpo_cursor = dpo_data.len();

        for step in first_step..=args.steps {
            let mut items: Vec<Item> = Vec::with_capacity(args.batch);
            let is_dpo_step = !dpo_data.is_empty();
            if is_dpo_step {
                let n_pairs = (args.batch / 2).max(1);
                for _ in 0..n_pairs {
                    if dpo_cursor == dpo_data.len() {
                        for i in (1..dpo_order.len()).rev() {
                            dpo_order.swap(i, rng.below(i + 1));
                        }
                        dpo_cursor = 0;
                    }
                    let pair = &dpo_data[dpo_order[dpo_cursor]];
                    dpo_cursor += 1;
                    let row = &pair.win;
                    let draw = rng.unit();
                    let mut spectrum_id = (!row.spectra.is_empty())
                        .then(|| row.spectra[rng.below(row.spectra.len())]);
                    let (fingerprint, source) = if draw < args.p_empty {
                        (SparseFingerprint { entries: Vec::new() }, "empty")
                    } else if draw < args.p_empty + args.p_exact {
                        (exact_fp_of(&row.bits)?, "exact")
                    } else {
                        let real: Vec<u64> = row
                            .spectra
                            .iter()
                            .copied()
                            .filter(|id| predictions.contains_key(id))
                            .collect();
                        if !real.is_empty() && rng.unit() < args.p_real {
                            let id = real[rng.below(real.len())];
                            spectrum_id = Some(id);
                            let pairs = &predictions[&id];
                            (
                                SparseFingerprint::from_probabilities_with(
                                    pairs,
                                    args.fp_threshold,
                                    args.fp_bits,
                                    args.fp_signed,
                                )?,
                                "predicted",
                            )
                        } else if let Some(channel) = &channel {
                            (
                                channel.sample(&row.bits, args.seed, &row.key, start_step + step)?,
                                "channel",
                            )
                        } else {
                            (exact_fp_of(&row.bits)?, "exact")
                        }
                    };
                    *sources.entry(source).or_default() += 1;
                    let dense_row = (args.dense_fp_tokens > 0).then(|| {
                        dense_store.build_row_with_jitter(
                            source,
                            row,
                            spectrum_id,
                            args.dense_fp_jitter,
                            Some(&mut rng),
                        )
                    });
                    let spectrum = spectrum_id
                        .and_then(|id| spectra.get(&id))
                        .filter(|_| rng.unit() >= args.evidence_dropout);
                    items.push(Item {
                        row: &pair.win,
                        fingerprint: fingerprint.clone(),
                        dense_fp: dense_row.clone(),
                        spectrum,
                    });
                    items.push(Item {
                        row: &pair.lose,
                        fingerprint,
                        dense_fp: dense_row,
                        spectrum,
                    });
                }
            } else {
                while items.len() < args.batch {
                    if cursor == train.len() {
                        for i in (1..order.len()).rev() {
                            order.swap(i, rng.below(i + 1));
                        }
                        let pool = args.batch * 16;
                        let mut start = 0;
                        while start < order.len() {
                            let end = (start + pool).min(order.len());
                            order[start..end].sort_by_key(|&i| {
                                train[i].tokens.as_ref().map_or(0, Vec::len)
                            });
                            let batches = (end - start) / args.batch;
                            for b in (1..batches).rev() {
                                let other = rng.below(b + 1);
                                for k in 0..args.batch {
                                    order.swap(start + b * args.batch + k, start + other * args.batch + k);
                                }
                            }
                            start = end;
                        }
                        cursor = 0;
                    }
                    let row = &train[order[cursor]];
                    cursor += 1;
                    let draw = rng.unit();
                    let mut spectrum_id = (!row.spectra.is_empty())
                        .then(|| row.spectra[rng.below(row.spectra.len())]);
                    let (fingerprint, source) = if draw < args.p_empty {
                        (SparseFingerprint { entries: Vec::new() }, "empty")
                    } else if draw < args.p_empty + args.p_exact {
                        (exact_fp_of(&row.bits)?, "exact")
                    } else {
                        let real: Vec<u64> = row
                            .spectra
                            .iter()
                            .copied()
                            .filter(|id| predictions.contains_key(id))
                            .collect();
                        if !real.is_empty() && rng.unit() < args.p_real {
                            let id = real[rng.below(real.len())];
                            spectrum_id = Some(id);
                            let pairs = &predictions[&id];
                            (
                                SparseFingerprint::from_probabilities_with(
                                    pairs,
                                    args.fp_threshold,
                                    args.fp_bits,
                                    args.fp_signed,
                                )?,
                                "predicted",
                            )
                        } else if let Some(channel) = &channel {
                            (
                                channel.sample(&row.bits, args.seed, &row.key, start_step + step)?,
                                "channel",
                            )
                        } else {
                            (exact_fp_of(&row.bits)?, "exact")
                        }
                    };
                    *sources.entry(source).or_default() += 1;
                    let dense_row = (args.dense_fp_tokens > 0).then(|| {
                        dense_store.build_row_with_jitter(
                            source,
                            row,
                            spectrum_id,
                            args.dense_fp_jitter,
                            Some(&mut rng),
                        )
                    });
                    let spectrum = spectrum_id
                        .and_then(|id| spectra.get(&id))
                        .filter(|_| rng.unit() >= args.evidence_dropout);
                    if net.uses_spectrum() {
                        *sources
                            .entry(if spectrum.is_some() { "with spectrum" } else { "without spectrum" })
                            .or_default() += 1;
                    }
                    items.push(Item {
                        row,
                        fingerprint,
                        dense_fp: dense_row,
                        spectrum,
                    });
                }
            }
            let (batch, _) = build_batch_with_mode(&net, &layout, &items, is_dpo_step, &device)?;
            // `--tally`: the launches of step 60 (warm shapes, tune cache hit)
            // by model region, op and site, then the loop goes on.
            let tally_now = args.tally && step == 60;
            if tally_now {
                mamba3::backend::start_launch_tally();
                mamba3::backend::reset_launch_tally();
            }
            if args.guard {
                use mamba3::tensor::ops::matmul::{MatmulPrecision, matmul_precision, set_matmul_precision};
                let batches = std::slice::from_ref(&batch);
                let info = match trainer.step_guarded(&task, batches)? {
                    Some(info) => info,
                    None => {
                        // An operand left the narrow mode's range: nothing was
                        // updated, and the same batch goes through single precision.
                        let mode = matmul_precision();
                        set_matmul_precision(MatmulPrecision::F32);
                        let again = trainer.step_guarded(&task, batches);
                        set_matmul_precision(mode);
                        redone += 1;
                        again?.ok_or_else(|| {
                            Error::config(format!(
                                "step {step}: the loss or the gradients are not finite in single precision either"
                            ))
                        })?
                    }
                };
                running += f64::from(info.loss);
                reports += 1;
                guarded_rate = info.learning_rate;
            } else {
                queued.push(trainer.queue_step(&task, std::slice::from_ref(&batch))?);
            }
            if tally_now {
                for info in trainer.read_steps(&queued)? {
                    running += f64::from(info.loss);
                    reports += 1;
                }
                queued.clear();
                mamba3::backend::stop_launch_tally();
                let rows = mamba3::backend::launch_tally_detailed();
                let total: usize = rows.iter().map(|r| r.count).sum();
                eprintln!("launch tally of step {step}: {total} launches");
                for r in &rows {
                    eprintln!("{:6}  {} / {} / {}", r.count, r.label, r.op, r.site);
                }
            }
            let last = step == args.steps;
            // The loss is read only when it is reported: every read waits for the
            // whole queue, and a read per step left the device idle while the host
            // built and enqueued the next step.
            let log_interval = if args.eval_every > 0 {
                args.eval_every.min(50).max(1)
            } else {
                50
            };
            if step % log_interval == 0 || last {
                let mut learning_rate = guarded_rate;
                for info in trainer.read_steps(&queued)? {
                    running += f64::from(info.loss);
                    reports += 1;
                    learning_rate = info.learning_rate;
                }
                queued.clear();
                redone_total += redone;
                let mean_loss = running / reports.max(1) as f64;
                let sps = (step + 1 - first_step) as f64 / clock.elapsed().as_secs_f64().max(1e-9);
                eprintln!(
                    "step {step} loss/token {:.4} lr {:.2e} ({:.2} steps/s){}",
                    mean_loss,
                    learning_rate,
                    sps,
                    if args.guard {
                        format!("; in single precision again: {redone} of these, {redone_total} in all")
                    } else {
                        String::new()
                    }
                );
                let step_rec = json!({
                    "event": "train_step",
                    "step": start_step + step,
                    "loss_per_token": mean_loss,
                    "lr": learning_rate,
                    "steps_per_sec": sps,
                    "redone_f32": redone,
                    "redone_f32_total": redone_total,
                    "elapsed_sec": clock.elapsed().as_secs_f64(),
                });
                if let Some(w) = &mut train_log_writer {
                    writeln!(w, "{step_rec}")?;
                    w.flush()?;
                }
                train_steps_log.push(step_rec);
                redone = 0;
                running = 0.0;
                reports = 0;
            }
            let mut stop_now = false;
            if args.eval_every > 0 && (step % args.eval_every == 0 || last) {
                if !queued.is_empty() {
                    for info in trainer.read_steps(&queued)? {
                        running += f64::from(info.loss);
                        reports += 1;
                    }
                    queued.clear();
                }
                let (per_molecule, per_token) = validation_nll(&task)?;
                let improved = per_molecule + args.early_stop_min_delta < best;
                if improved {
                    best = per_molecule;
                    best_step_recorded = start_step + step;
                    best_nll_recorded = Some(per_molecule);
                    bad_evals = 0;
                    if let Some(save) = &args.save {
                        let mut path = save.clone().into_os_string();
                        path.push(".best");
                        net.capture(start_step + step)
                            .with_metadata(json!({"tool": "ms2_motif_decoder", "validation_nll": per_molecule}))
                            .save(PathBuf::from(path))?;
                    }
                } else {
                    bad_evals += 1;
                    if args.early_stop_patience > 0 && bad_evals >= args.early_stop_patience && !last {
                        stop_now = true;
                        early_stopped = true;
                    }
                }
                eprintln!(
                    "eval step {step}: validation NLL {per_molecule:.3} per molecule, {per_token:.4} per token (bad_evals={bad_evals}){}{}",
                    if improved { " (best)" } else { "" },
                    if stop_now { " [EARLY STOP]" } else { "" }
                );
                let ev_rec = json!({
                    "event": "eval",
                    "step": start_step + step,
                    "nll_per_molecule": per_molecule,
                    "nll_per_token": per_token,
                    "improved": improved,
                    "bad_evals": bad_evals,
                    "best_nll_per_molecule": best,
                    "best_step": best_step_recorded,
                    "early_stop_triggered": stop_now,
                    "elapsed_sec": clock.elapsed().as_secs_f64(),
                });
                if let Some(w) = &mut train_log_writer {
                    writeln!(w, "{ev_rec}")?;
                    w.flush()?;
                }
                curve.push(ev_rec);
            }
            if let Some(save) = &args.save
                && ((args.save_every > 0 && step % args.save_every == 0) || last || stop_now)
            {
                net.capture(start_step + step)
                    .with_metadata(json!({"tool": "ms2_motif_decoder", "arch": if args.encoders { "encoders" } else { "prefix" }, "d_model": args.d_model, "layers": args.layers, "d_state": args.d_state, "motifs": vocab.len()}))
                    .save(save)?;
                // What `--resume` reads: the same weights with the optimizer
                // state, written under another name first so that a run cut
                // during the write leaves the previous state whole.
                if let Some(path) = &state_path {
                    let state = match &net {
                        Net::Prefix(model) => Checkpoint::capture(model, step).with_optimizer(model, trainer.optimizer()),
                        Net::Encoders(model) => Checkpoint::capture(model, step).with_optimizer(model, trainer.optimizer()),
                    }
                    .with_metadata(json!({"tool": "ms2_motif_decoder", "start_step": start_step, "best_validation_nll": if best.is_finite() { Some(best) } else { None }}));
                    let mut tmp = path.clone().into_os_string();
                    tmp.push(".tmp");
                    let tmp = PathBuf::from(tmp);
                    state.save(&tmp)?;
                    std::fs::rename(&tmp, path)?;
                }
            }
            if stop_now {
                stopped_step = start_step + step;
                break;
            }
            stopped_step = start_step + step;
        }
        eprintln!("training fingerprint sources: {sources:?}");
    }

    let (per_molecule, per_token) = validation_nll(&task)?;
    eprintln!(
        "teacher-forced NLL on {} molecules ({:?} fingerprints): {per_molecule:.3} per molecule, {per_token:.4} per token",
        eval_rows.len(),
        args.fp_eval
    );

    let (
        per_molecule_nlls,
        per_molecule_nlls_masked,
        per_molecule_nlls_removed,
        per_molecule_nlls_removed_masked,
    ): (Option<Vec<f64>>, Option<Vec<f64>>, Option<Vec<f64>>, Option<Vec<f64>>) =
        if args.steps == 0 && !eval_rows.is_empty() && (eval_rows.len() <= 2048 || args.nll_out.is_some()) {
            task.set_training(false);
            let _guard = mamba3::autograd::no_grad();
            let compute_row_nlls = |use_removed_fp: bool| -> Result<(Vec<f64>, Vec<f64>, Vec<Vec<f32>>)> {
                let mut row_nlls = Vec::with_capacity(eval_rows.len());
                let mut row_nlls_masked = Vec::with_capacity(eval_rows.len());
                // Per-token masked log-probabilities, kept only for `--nll-out`.
                let mut row_token_lps: Vec<Vec<f32>> = Vec::with_capacity(eval_rows.len());
                let mut allowed_buf = Vec::new();
                for chunk in eval_rows.chunks(args.batch.max(1)) {
                    let items: Vec<Item> = chunk
                        .iter()
                        .map(|row| {
                            Ok(Item {
                                row,
                                fingerprint: if use_removed_fp {
                                    SparseFingerprint { entries: Vec::new() }
                                } else {
                                    eval_fingerprint(row)?
                                },
                                dense_fp: eval_dense_fp(row, use_removed_fp),
                                spectrum: if use_removed_fp { None } else { eval_spectrum(row) },
                            })
                        })
                        .collect::<Result<_>>()?;
                    let (batch, _) = build_batch(&net, &layout, &items, &device)?;
                    match (&net, &batch) {
                        (
                            Net::Encoders(model),
                            NetBatch::Encoders {
                                inputs,
                                targets_host,
                                formulas,
                                fingerprints,
                                dense_fp,
                                spectra,
                                ..
                            },
                        ) => {
                            let dense_ref = dense_fp
                                .as_ref()
                                .map(|(fx, pr)| (fx.as_slice(), pr.as_slice()));
                            let conditioning = model.encode_with_dense(
                                formulas,
                                fingerprints,
                                dense_ref,
                                spectra.as_ref(),
                                &device,
                            )?;
                            let logits = model
                                .logits_with_targets(
                                    inputs,
                                    Some(targets_host),
                                    Some(&vocab),
                                    &conditioning,
                                )?
                                .to_f32();
                            let b = formulas.len();
                            let width = targets_host.len() / b;
                            let stride = logits.len() / (b * width);
                            for r in 0..b {
                                let mut nll = 0.0f64;
                                let mut nll_m = 0.0f64;
                                let mut token_lps: Vec<f32> = Vec::new();
                                let mut mach = MotifMachine::new();
                                let formula = &formulas[r];
                                for t in 0..width {
                                    let tgt = targets_host[r * width + t];
                                    if tgt == PAD {
                                        continue;
                                    }
                                    let row_logits =
                                        &logits[(r * width + t) * stride..(r * width + 1 + t) * stride];
                                    let max_l = row_logits
                                        .iter()
                                        .copied()
                                        .fold(f32::NEG_INFINITY, f32::max)
                                        as f64;
                                    let lse = max_l
                                        + row_logits
                                            .iter()
                                            .map(|&v| ((v as f64) - max_l).exp())
                                            .sum::<f64>()
                                            .ln();
                                    nll += lse - (row_logits[tgt as usize] as f64);

                                    mach.allowed_tokens(&vocab, Some(formula), &mut allowed_buf);
                                    if !allowed_buf.contains(&tgt) {
                                        allowed_buf.push(tgt);
                                    }
                                    let max_m = allowed_buf
                                        .iter()
                                        .filter_map(|&id| row_logits.get(id as usize).copied())
                                        .fold(f32::NEG_INFINITY, f32::max)
                                        as f64;
                                    let lse_m = max_m
                                        + allowed_buf
                                            .iter()
                                            .filter_map(|&id| row_logits.get(id as usize).copied())
                                            .map(|v| ((v as f64) - max_m).exp())
                                            .sum::<f64>()
                                            .ln();
                                    nll_m += lse_m - (row_logits[tgt as usize] as f64);
                                    if args.nll_out.is_some() {
                                        token_lps.push(((row_logits[tgt as usize] as f64) - lse_m) as f32);
                                    }
                                    let _ = mach.apply(&vocab, Some(formula), tgt);
                                }
                                row_nlls.push(nll);
                                row_nlls_masked.push(nll_m);
                                row_token_lps.push(token_lps);
                            }
                        }
                        _ => {
                            for item in &items {
                                let (single_b, cnt) =
                                    build_batch(&net, &layout, std::slice::from_ref(item), &device)?;
                                let v = f64::from(task.loss(&single_b)?.to_f32()[0]) * cnt as f64;
                                row_nlls.push(v);
                                row_nlls_masked.push(v);
                                row_token_lps.push(Vec::new());
                            }
                        }
                    }
                }
                Ok((row_nlls, row_nlls_masked, row_token_lps))
            };
            let (u_c, m_c, t_c) = compute_row_nlls(false)?;
            let (u_r, m_r, t_r) = compute_row_nlls(true)?;
            if let Some(path) = &args.nll_out {
                // One JSON line per evaluated row, in `eval_rows` order: the
                // per-molecule NLLs with the evaluation fingerprint and with the
                // fingerprint removed, and the per-token masked log-probabilities.
                let mut stream = std::io::BufWriter::new(std::fs::File::create(path)?);
                for (i, row) in eval_rows.iter().enumerate() {
                    let line = json!({
                        "row": i,
                        "index": row.index,
                        "key": row.key,
                        "nll": u_c[i],
                        "nll_masked": m_c[i],
                        "nll_removed": u_r[i],
                        "nll_removed_masked": m_r[i],
                        "token_lp_masked": t_c[i],
                        "token_lp_removed_masked": t_r[i],
                    });
                    writeln!(stream, "{line}")?;
                }
                stream.flush()?;
                eprintln!("wrote {} per-row NLL lines to {}", eval_rows.len(), path.display());
                (None, None, None, None)
            } else {
                (Some(u_c), Some(m_c), Some(u_r), Some(m_r))
            }
        } else {
            (None, None, None, None)
        };

    let mut summary = json!({
        "tool": "ms2_motif_decoder",
        "arch": if args.encoders { "encoders" } else { "prefix" },
        "hybrid": vocab.hybrid,
        "lookahead": vocab.lookahead,
        "masked_loss": args.masked_loss,
        "dense_fp_tokens": args.dense_fp_tokens,
        "spectrum_encoder": net.uses_spectrum(),
        "fp_eval": format!("{:?}", args.fp_eval).to_lowercase(),
        "eval_molecules": eval_rows.len(),
        "eval_offset": args.eval_offset,
        "nll_per_molecule": per_molecule,
        "nll_per_token": per_token,
        "per_molecule_nll": per_molecule_nlls,
        "per_molecule_nll_masked": per_molecule_nlls_masked,
        "per_molecule_nll_removed": per_molecule_nlls_removed,
        "per_molecule_nll_removed_masked": per_molecule_nlls_removed_masked,
        "early_stopped": early_stopped,
        "stopped_step": stopped_step,
        "best_step": best_step_recorded,
        "best_nll_per_molecule": best_nll_recorded,
        "train_steps": train_steps_log,
        "curve": curve,
        "seconds": started.elapsed().as_secs_f64(),
    });

    if args.queries > 0 {
        let out_path = args
            .out
            .clone()
            .unwrap_or_else(|| usage("--queries needs --out"));
        let hypotheses: HashMap<String, Vec<Formula>> = match &args.hypotheses {
            Some(path) => serde_json::from_str(&std::fs::read_to_string(path)?)?,
            None => HashMap::new(),
        };
        // Beam rows of each hypothesis of a query, when the caller splits the
        // beam itself (by how likely each formula is) instead of evenly.
        let hypothesis_rows: HashMap<String, Vec<usize>> = match &args.hypothesis_rows {
            Some(path) => serde_json::from_str(&std::fs::read_to_string(path)?)?,
            None => HashMap::new(),
        };
        let prefixes: HashMap<String, Vec<u32>> = match &args.proposal_prefixes {
            Some(path) => serde_json::from_reader(std::fs::File::open(path)?)?,
            None => HashMap::new(),
        };
        let multi_prefixes_map: HashMap<String, Vec<Vec<u32>>> = match &args.multi_prefixes {
            Some(path) => serde_json::from_reader(std::fs::File::open(path)?)?,
            None => HashMap::new(),
        };
        let guide_preds = if !args.guide_predictions.is_empty() {
            load_predictions(&args.guide_predictions, args.fp_bits)?
        } else {
            HashMap::new()
        };
        let build_fp_weights = |row: &Row, fp: &SparseFingerprint| -> Option<Vec<f32>> {
            if args.fp_guide_alpha == 0.0 {
                return None;
            }
            let mut w = vec![0.0f32; args.fp_bits];
            let alpha = args.fp_guide_alpha as f32;
            if !guide_preds.is_empty() {
                for id in &row.spectra {
                    if let Some(pairs) = guide_preds.get(id) {
                        for &(bit, val) in pairs {
                            if (bit as usize) < w.len() {
                                let scaled = alpha * val;
                                if scaled.abs() > w[bit as usize].abs() {
                                    w[bit as usize] = scaled;
                                }
                            }
                        }
                    }
                }
            } else {
                for &(bit, val) in &fp.entries {
                    if (bit as usize) < w.len() {
                        w[bit as usize] = alpha * val;
                    }
                }
            }
            Some(w)
        };
        task.set_training(false);
        let _guard = mamba3::autograd::no_grad();
        let mut stream = std::io::BufWriter::new(std::fs::File::create(&out_path)?);
        let clock = Instant::now();
        let (mut with_candidates, mut total_rows, mut candidates_total) = (0usize, 0usize, 0usize);
        let threads = if args.search_threads == 0 {
            std::thread::available_parallelism().map_or(1, usize::from)
        } else {
            args.search_threads
        };
        let wanted: Vec<&Row> = validation
            .iter()
            .skip(args.query_offset)
            .take(args.queries)
            .collect();
        let window = if args.batch_rows == 0 { 1 } else { args.batch_queries };
        let mut q = 0usize;
        for rows in wanted.chunks(window) {
            // The formulas of each query of the window, its fingerprint and
            // the beam rows of each formula.
            let mut formulas_of: Vec<Vec<Formula>> = Vec::with_capacity(rows.len());
            let mut prints: Vec<SparseFingerprint> = Vec::with_capacity(rows.len());
            let mut dense_of: Vec<Option<(Vec<f32>, f32)>> = Vec::with_capacity(rows.len());
            let mut guide_weights_of: Vec<Option<Vec<f32>>> = Vec::with_capacity(rows.len());
            let mut widths_of: Vec<Vec<usize>> = Vec::with_capacity(rows.len());
            for row in rows {
                let formulas: Vec<Formula> = match hypotheses.get(&row.key) {
                    Some(list) if !list.is_empty() => list.clone(),
                    _ if args.hypotheses.is_some() => Vec::new(),
                    _ => row.formula.iter().copied().collect(),
                };
                let even = (args.beam / formulas.len().max(1)).max(1);
                let given = hypothesis_rows.get(&row.key);
                if let Some(given) = given
                    && given.len() != formulas.len()
                {
                    return Err(Error::config(format!(
                        "--hypothesis-rows: {} has {} row counts for {} formulas",
                        row.key,
                        given.len(),
                        formulas.len()
                    )));
                }
                widths_of.push(
                    (0..formulas.len())
                        .map(|f| given.map_or(even, |given| given[f]))
                        .collect(),
                );
                let fp = eval_fingerprint(row)?;
                guide_weights_of.push(build_fp_weights(row, &fp));
                prints.push(fp);
                dense_of.push(eval_dense_fp(row, false));
                formulas_of.push(formulas);
            }
            // Every (query, formula) with rows to search, in that order.
            let empty_multi: Vec<Vec<u32>> = Vec::new();
            let mut jobs: Vec<SearchJob<'_>> = Vec::new();
            let mut job_of: Vec<(usize, usize)> = Vec::new();
            for (w, row) in rows.iter().enumerate() {
                let idx_key = format!("idx:{}", row.index);
                let row_multi = multi_prefixes_map
                    .get(&idx_key)
                    .or_else(|| multi_prefixes_map.get(&row.key))
                    .map_or(empty_multi.as_slice(), Vec::as_slice);
                for (f, formula) in formulas_of[w].iter().enumerate() {
                    if widths_of[w][f] == 0 {
                        continue;
                    }
                    let heavy: usize = formula
                        .iter()
                        .enumerate()
                        .filter(|(e, _)| *e != 1)
                        .map(|(_, &c)| usize::from(c))
                        .sum();
                    let job_seed = args
                        .seed
                        .wrapping_add((row.index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        ^ (f as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    jobs.push(SearchJob {
                        formula,
                        fingerprint: &prints[w],
                        dense_fp: dense_of[w].as_ref().map(|(x, p)| (x.as_slice(), *p)),
                        spectrum: eval_spectrum(row),
                        width: widths_of[w][f],
                        max_tokens: (6 * heavy + 16).max(32),
                        diverse_groups: args.diverse_groups,
                        diverse_floor: args.diverse_floor,
                        fp_weights: guide_weights_of[w].as_deref(),
                        multi_prefixes: row_multi,
                        gumbel_temp: args.gumbel_temp,
                        cfg_scale: args.cfg_scale,
                        seed: job_seed,
                    });
                    job_of.push((w, f));
                }
            }
            let mut found: Vec<Option<BeamOutput>> = (0..jobs.len()).map(|_| None).collect();
            match &net {
                Net::Encoders(model) if args.batch_rows > 0 && args.proposal_temperature.is_none() => {
                    // Jobs of one width class (1 row, 2, 4, ..., 32, 64, ...)
                    // share a step: a block is as wide as the widest job in
                    // it. At most `MOST_JOBS` a step: each brings the keys
                    // and values of its own conditioning.
                    const MOST_JOBS: usize = 64;
                    let class = |width: usize| {
                        if width <= 32 {
                            width.next_power_of_two()
                        } else {
                            width.div_ceil(32).next_power_of_two() * 32
                        }
                    };
                    let mut order: Vec<usize> = (0..jobs.len()).collect();
                    order.sort_by_key(|&j| (std::cmp::Reverse(class(jobs[j].width)), j));
                    let mut at = 0usize;
                    while at < order.len() {
                        let rows_each = class(jobs[order[at]].width);
                        let most = (args.batch_rows / rows_each).clamp(1, MOST_JOBS);
                        let mut end = at + 1;
                        while end < order.len() && end - at < most && class(jobs[order[end]].width) == rows_each {
                            end += 1;
                        }
                        let batch: Vec<SearchJob<'_>> = order[at..end]
                            .iter()
                            .map(|&j| SearchJob { ..jobs[j] })
                            .collect();
                        let outs = search_groups(model, net.uses_spectrum(), &vocab, &batch, threads, &device)?;
                        for (&j, out) in order[at..end].iter().zip(outs) {
                            found[j] = Some(out);
                        }
                        at = end;
                    }
                }
                _ => {
                    for (j, job) in jobs.iter().enumerate() {
                        let (w, _) = job_of[j];
                        let row = rows[w];
                        let sampling = args.proposal_temperature.map(|temperature| proposal::Sampling {
                            temperature,
                            top_p: args.proposal_top_p.unwrap_or(0.95),
                            prefix: prefixes.get(&row.key).map_or(&[], Vec::as_slice),
                            seed: args.seed.wrapping_add(row.index as u64),
                        });
                        found[j] = Some(search(
                            &net,
                            &vocab,
                            &layout,
                            job.formula,
                            job.fingerprint,
                            job.dense_fp,
                            job.spectrum,
                            job.width,
                            job.max_tokens,
                            sampling,
                            job.diverse_groups,
                            job.diverse_floor,
                            job.fp_weights,
                            job.multi_prefixes,
                            job.gumbel_temp,
                            job.cfg_scale,
                            job.seed,
                            &device,
                        )?);
                    }
                }
            }
            let mut pools: Vec<Vec<(Vec<u32>, f64, usize)>> = (0..rows.len()).map(|_| Vec::new()).collect();
            for (j, out) in found.into_iter().enumerate() {
                let out = out.expect("every job was searched");
                let (w, f) = job_of[j];
                total_rows += out.row_steps;
                pools[w].extend(out.finished.into_iter().map(|(tokens, score)| (tokens, score, f)));
            }
            for (w, row) in rows.iter().enumerate() {
                let mut pool = std::mem::take(&mut pools[w]);
                pool.sort_by(|x, y| y.1.total_cmp(&x.1));
                pool.truncate(args.returned);
                with_candidates += usize::from(!pool.is_empty());
                candidates_total += pool.len();
                let line = json!({
                    "query": args.query_offset + q,
                    "index": row.index,
                    "key": row.key,
                    "spectrum_id": row.spectra.first(),
                    "target_tokens": row.tokens,
                    "target_formula": row.formula,
                    "formulas": formulas_of[w],
                    "fingerprint_tokens": prints[w].entries.len(),
                    "candidates": pool.iter().map(|(tokens, score, f)| json!({"tokens": tokens, "log_prob": score, "formula": f})).collect::<Vec<_>>(),
                });
                writeln!(stream, "{line}")?;
                q += 1;
                if q % 20 == 0 {
                    eprintln!(
                        "searched {q}/{} queries ({:.1}s)",
                        wanted.len(),
                        clock.elapsed().as_secs_f64()
                    );
                }
            }
        }
        stream.flush()?;
        summary["search"] = json!({
            "queries": args.queries,
            "query_offset": args.query_offset,
            "beam": args.beam,
            "returned": args.returned,
            "formula_source": if args.hypotheses.is_some() { "hypotheses file" } else { "the query's own formula (oracle)" },
            "queries_with_a_candidate": with_candidates,
            "candidates": candidates_total,
            "decoder_row_steps": total_rows,
            "seconds": clock.elapsed().as_secs_f64(),
        });
        let mut report = out_path.clone().into_os_string();
        report.push(".report.json");
        std::fs::write(PathBuf::from(report), serde_json::to_string_pretty(&summary)?)?;
    }
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}
