//! Motif-level decoding: a molecule as a sequence of whole ring systems,
//! groups and single atoms.
//!
//! The completion model builds a graph one atom at a time. Here the alphabet
//! is coarser: `tools/ms2/motif_tokens.py` cuts every training molecule into
//! motifs (ring systems, acyclic groups, single atoms) that form a tree, and
//! writes it as
//!
//! ```text
//! molecule := MOTIF m  body  END
//! body     := ( ATOM a  BOND o  MOTIF m'  ATOM b  body  END )*
//! ```
//!
//! `ATOM a BOND o MOTIF m' ATOM b` attaches motif `m'` by a bond of order `o`
//! from atom `a` of the motif on top of the stack to atom `b` of the new one
//! and pushes it; `END` pops. This module holds the host side: the
//! vocabulary ([`MotifVocab`]), the stack machine that reads the tokens and
//! decides which one may come next ([`MotifMachine`]), the token ids of the
//! sequence model ([`Layout`]) and the conditioning prefix
//! ([`Layout::prefix`]) and the search ([`beam_search`]). The sequence model
//! itself is a plain [`Mamba3Lm`](crate::models::lm::Mamba3Lm);
//! `examples/ms2_motif_decoder.rs` trains it and searches it with
//! [`MotifMachine::allowed`] as the mask.
//!
//! The machine is specified token by token so that a mask can be read off it
//! and so that it can be stated exactly elsewhere: `lean/MotifDecoder` holds
//! the same machine in Lean 4 with proofs of what it guarantees for a
//! vocabulary whose motifs are well-formed and connected, which is what
//! [`MotifVocab`] checks on load: every accepted sequence is a connected
//! graph, no atom spends more bond order than it has, the number of bonds is
//! the motifs' own plus one per attachment (a counting identity; cycles are
//! not formalised), and with a budget the formula is exact. The proofs are
//! about the Lean definitions: this implementation is tested against the Lean
//! executable's output (`tests/ms2_motif.rs`, `examples/ms2_motif_check.rs`),
//! not proven equal to it, and it adds what the model does not have — a
//! bound on the graph ([`MAX_GRAPH_ATOMS`]), the pruning rule
//! [`MotifMachine::dead`] and the search.

use std::path::Path;

use cubecl_runtime::runtime::Runtime;
use serde::Deserialize;

use crate::autograd::Var;
use crate::backend::FloatElem;
use crate::error::{Error, Result};
use crate::models::hybrid::LayerCache;
use crate::models::mamba3::MixerCache;
use crate::nn::attention::AttentionCache;
use crate::ssm::SsmState;
use crate::tensor::ops::index::{IdTensor, check_gather_ids, gather_rows};
use crate::tensor::{Shape, Tensor};

use super::completion_fingerprint::SparseFingerprint;

/// Padding id; also the loss's ignore index.
pub const PAD: u32 = 0;
/// `END`: pop the open motif.
pub const END: u32 = 1;
/// `BOND o` is `BOND_BASE + o` for `o` in `1..=3`.
pub const BOND_BASE: u32 = 1;
/// `ATOM a` is `ATOM_BASE + a`.
pub const ATOM_BASE: u32 = 5;
/// `MOTIF m` is `MOTIF_BASE + m`.
pub const MOTIF_BASE: u32 = 37;
/// Atoms a motif may hold (the number of `ATOM` ids).
pub const MAX_MOTIF_ATOMS: usize = 32;
/// Atoms a graph may hold. The machine refuses a motif that would pass it,
/// which keeps every index in `u16`, every count in `u16` and `free_sum`
/// below `u16::MAX` (256 atoms of at most 255 each). The Lean model has no
/// such bound; the two agree on every sequence that stays under it.
pub const MAX_GRAPH_ATOMS: usize = 256;
/// Motifs a vocabulary may hold (keeps every token id far inside `u32`).
pub const MAX_MOTIFS: usize = 1 << 20;
/// Elements of a formula, in the order of every composition array:
/// C H N O F P S Cl Br I (atomic numbers).
pub const ELEMENTS: [u8; 10] = [6, 1, 7, 8, 9, 15, 16, 17, 35, 53];
/// Index of hydrogen in [`ELEMENTS`].
pub const HYDROGEN: usize = 1;
/// Largest element count a formula token can carry.
pub const MAX_COUNT: u16 = 127;
/// Fingerprint tokens a prefix holds at most.
pub const FINGERPRINT_TOKENS: usize = 128;
/// Longest conditioning prefix: BOS, one count token per element, the
/// fingerprint tokens with two level separators, SEP.
pub const PREFIX_LEN: usize = 1 + 10 + FINGERPRINT_TOKENS + 2 + 1;

/// Per-step dynamic state feature width of [`MotifMachine::step_progress_features`].
pub const MOTIF_STEP_FEATURES: usize = 40;
/// Bitset words (`201 * 64 = 12864 >= 12858`) for tracking satisfied fingerprint bits.
pub const SATISFIED_FP_WORDS: usize = 201;

/// Element counts in [`ELEMENTS`] order.
pub type Formula = [u16; 10];

/// One motif of the vocabulary.
#[derive(Clone, Debug)]
pub struct Motif {
    /// Element index (into [`ELEMENTS`]) of each atom.
    pub elements: Vec<u8>,
    /// Bond order each atom can still spend on attachments.
    pub free: Vec<u8>,
    /// Formal charge of each atom (0 for neutral atoms; sums to 0 on dipolar motifs).
    pub charges: Vec<i8>,
    /// Atoms with a limit below their attachment capacity on terminal hydrogens.
    terminal_h_limits: Vec<(u16, u8)>,
    /// Bonds inside the motif, `(i, j, order)`.
    pub bonds: Vec<(u8, u8, u8)>,
    /// Precomputed intrinsic fingerprint bit indices present in this motif.
    pub fp_bits: Vec<u16>,
    /// Heavy-atom counts (the hydrogen entry is 0).
    pub composition: Formula,
    /// Sum of `free`.
    pub free_sum: u32,
    /// Largest entry of `free`.
    pub max_free: u8,
    /// Precomputed upper-bound saturation excess `sum_{e != H} vocab.bounds.u[e] * composition[e]`.
    pub ub_excess: i32,
    /// Precomputed vocabulary-relative `2 * RDBE` of this motif (`ub_excess - (free_sum - 2) >= 0`).
    pub rdbe_two: i32,
    /// Precomputed pure-motif lower-bound delta `sum_{e != H} vocab.bounds.l_tree[e] * composition[e]`.
    pub lb_tree: i32,
}

#[derive(Deserialize)]
struct RawMotif {
    elements: Vec<u8>,
    free: Vec<u8>,
    #[serde(default)]
    charges: Vec<i8>,
    bonds: Vec<(u8, u8, u8)>,
    #[serde(default)]
    fp_bits: Vec<u16>,
}

#[derive(Deserialize)]
struct RawJunctionFpBits {
    parent_motif: u16,
    parent_atom: u8,
    bond_order: u8,
    child_motif: u16,
    child_atom: u8,
    #[serde(default)]
    fp_bits: Vec<u16>,
}

#[derive(Deserialize)]
struct RawWlBallFpBits {
    hash: u64,
    #[serde(default)]
    fp_bits: Vec<u16>,
}

#[derive(Deserialize)]
struct RawVocab {
    format: String,
    elements: Vec<u8>,
    #[serde(default)]
    hybrid: bool,
    motifs: Vec<RawMotif>,
    #[serde(default)]
    junction_fp_bits: Vec<RawJunctionFpBits>,
    #[serde(default)]
    wl_ball_fp_bits: Vec<RawWlBallFpBits>,
}

/// Precomputed per-element valence, RDBE, and parity bounds of a [`MotifVocab`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VocabBounds {
    /// Bit `e` is set iff at least one motif in the vocabulary contains element `e`.
    pub present_mask: u16,
    /// Tight sound per-element upper saturation excess `u[e]` (`F_m - 2 <= sum_{e != H} u[e] * c_m[e]`).
    pub u: [i32; 10],
    /// Tight sound per-element tree-attachment lower bound `l_tree[e]` (`F_m - 2*min(3, max_free) >= sum l_tree[e] * c_m[e]`).
    pub l_tree: [i32; 10],
    /// Odd-valence parity table when every motif preserves valence parity mod 2.
    pub parity: Option<[u8; 10]>,
}

/// Standard reference `(v_std - 2)` for `[C, H, N, O, F, P, S, Cl, Br, I]`.
pub const STD_VALENCE_EXCESS: [i32; 10] = [2, 0, 1, 0, -1, 1, 0, -1, -1, -1];
/// Standard odd-valence parity `[C, H, N, O, F, P, S, Cl, Br, I]`.
pub const STD_PARITY: [u8; 10] = [0, 1, 1, 0, 1, 1, 0, 1, 1, 1];

/// The motif vocabulary written by `tools/ms2/motif_tokens.py prepare`.
#[derive(Clone, Debug)]
pub struct MotifVocab {
    /// Motifs in id order.
    pub motifs: Vec<Motif>,
    /// Precomputed element-wise lookahead bounds.
    pub bounds: VocabBounds,
    /// Whether mid-generation ring-closure tokens (`CLOSE back`) are enabled.
    pub hybrid: bool,
    /// Whether RDBE & hydrogen-interval lookahead pruning is enforced in the mask and search.
    pub lookahead: bool,
    /// Require neutral hypervalent atoms to meet their terminal hydrogen limits.
    pub physical_closure: bool,
    /// Precomputed attachment-invariant inter-motif junction fingerprint bits
    /// keyed by `(parent_motif, parent_atom, bond_order, child_motif, child_atom)`.
    pub junction_fp_bits: std::collections::HashMap<(u16, u8, u8, u16, u8), Vec<u16>>,
    /// Motif-agnostic Kekulé-invariant Weisfeiler-Lehman `r`-ball (`r in {1, 2, 3}`)
    /// fingerprint bits evaluated live on valence-frozen subgraphs and terminal `END`.
    pub wl_ball_fp_bits: std::collections::HashMap<u64, Vec<u16>>,
    /// Optional depth-2 `(root, first_child)` core-dimer protection multiplicity (`0` or `1` = root-only `FPGO`).
    pub diverse_depth2: usize,
}

impl MotifVocab {
    /// Load `lm_vocab.json`.
    pub fn load(path: &Path) -> Result<Self> {
        Self::load_json(&std::fs::read_to_string(path)?)
    }

    /// Load from JSON text. Requires format `motif_lm_vocab_v1`, the element
    /// order of [`ELEMENTS`], at most [`MAX_MOTIFS`] motifs, and for every
    /// motif: 1 to [`MAX_MOTIF_ATOMS`] atoms, as many `free` entries as
    /// atoms, known elements other than hydrogen, bonds with distinct
    /// in-range ends and an order in `1..=3`, and all atoms connected through
    /// those bonds. Anything else is [`Error::Config`].
    pub fn load_json(text: &str) -> Result<Self> {
        let raw: RawVocab = serde_json::from_str(text)?;
        if raw.format != "motif_lm_vocab_v1" && raw.format != "motif_lm_vocab_v2" {
            return Err(Error::config(format!(
                "MotifVocab::load: format {:?} is not \"motif_lm_vocab_v1\" or \"motif_lm_vocab_v2\"",
                raw.format
            )));
        }
        if raw.elements != ELEMENTS {
            return Err(Error::config(format!(
                "MotifVocab::load: element order {:?} is not {ELEMENTS:?}",
                raw.elements
            )));
        }
        let raw_fp_bits: Vec<Vec<u16>> = raw.motifs.iter().map(|m| m.fp_bits.clone()).collect();
        let raw_junctions = raw.junction_fp_bits;
        let raw_wl_balls = raw.wl_ball_fp_bits;
        let mut vocab = Self::from_parts_with_charges(
            raw.motifs
                .into_iter()
                .map(|motif| (motif.elements, motif.free, motif.charges, motif.bonds))
                .collect(),
        )?;
        for (m, mut bits) in vocab.motifs.iter_mut().zip(raw_fp_bits) {
            bits.sort_unstable();
            bits.dedup();
            m.fp_bits = bits;
        }
        for mut j in raw_junctions {
            j.fp_bits.sort_unstable();
            j.fp_bits.dedup();
            if !j.fp_bits.is_empty() {
                vocab.junction_fp_bits.insert(
                    (j.parent_motif, j.parent_atom, j.bond_order, j.child_motif, j.child_atom),
                    j.fp_bits,
                );
            }
        }
        for mut wb in raw_wl_balls {
            wb.fp_bits.sort_unstable();
            wb.fp_bits.dedup();
            if !wb.fp_bits.is_empty() {
                vocab.wl_ball_fp_bits.insert(wb.hash, wb.fp_bits);
            }
        }
        vocab.hybrid = raw.hybrid;
        Ok(vocab)
    }

    /// Build a vocabulary from `(atomic numbers, free, bonds)` per motif,
    /// with the checks [`load_json`](Self::load_json) lists.
    pub fn from_parts(parts: Vec<(Vec<u8>, Vec<u8>, Vec<(u8, u8, u8)>)>) -> Result<Self> {
        Self::from_parts_with_charges(
            parts
                .into_iter()
                .map(|(atomic, free, bonds)| (atomic, free, Vec::new(), bonds))
                .collect(),
        )
    }

    /// Build a vocabulary from `(atomic numbers, free, formal charges, bonds)`
    /// per motif. Every motif must have net formal charge 0 (neutral or dipolar).
    pub fn from_parts_with_charges(
        parts: Vec<(Vec<u8>, Vec<u8>, Vec<i8>, Vec<(u8, u8, u8)>)>,
    ) -> Result<Self> {
        let bad = |what: String| Error::config(format!("MotifVocab: {what}"));
        let mut motifs = Vec::with_capacity(parts.len());
        let mut present_mask = 0u16;
        let mut u = STD_VALENCE_EXCESS;
        let mut l_tree = [-2, 0, -3, -2, -1, -3, -2, -1, -1, -1];
        let mut parity_ok = true;
        for (m, (atomic, free, raw_charges, bonds)) in parts.into_iter().enumerate() {
            let n = atomic.len();
            if n == 0 || n > MAX_MOTIF_ATOMS || free.len() != n {
                return Err(bad(format!(
                    "motif {m} has {n} atoms and {} free entries",
                    free.len()
                )));
            }
            let charges = if raw_charges.is_empty() {
                vec![0i8; n]
            } else {
                if raw_charges.len() != n {
                    return Err(bad(format!(
                        "motif {m} has {n} atoms and {} charge entries",
                        raw_charges.len()
                    )));
                }
                let net_charge: i32 = raw_charges.iter().map(|&q| i32::from(q)).sum();
                if net_charge != 0 {
                    return Err(bad(format!(
                        "motif {m} has non-zero net formal charge {net_charge}"
                    )));
                }
                raw_charges
            };
            let mut composition = [0u16; 10];
            let mut elements = Vec::with_capacity(n);
            for &z in &atomic {
                let e = ELEMENTS
                    .iter()
                    .position(|&known| known == z)
                    .filter(|&e| e != HYDROGEN)
                    .ok_or_else(|| bad(format!("motif {m} holds element {z}")))?;
                composition[e] += 1;
                present_mask |= 1u16 << e;
                elements.push(e as u8);
            }
            // Union-find over the bonds: a motif must be one connected piece,
            // which is the hypothesis the connectivity proof needs.
            let mut parent: Vec<usize> = (0..n).collect();
            fn find(parent: &mut [usize], mut x: usize) -> usize {
                while parent[x] != x {
                    parent[x] = parent[parent[x]];
                    x = parent[x];
                }
                x
            }
            let mut deg_order = vec![0u32; n];
            for &(i, j, order) in &bonds {
                if i == j || usize::from(i) >= n || usize::from(j) >= n || !(1..=3).contains(&order)
                {
                    return Err(bad(format!("motif {m} has the bond ({i}, {j}, {order})")));
                }
                deg_order[usize::from(i)] += u32::from(order);
                deg_order[usize::from(j)] += u32::from(order);
                let (a, b) = (find(&mut parent, usize::from(i)), find(&mut parent, usize::from(j)));
                parent[a] = b;
            }
            let root = find(&mut parent, 0);
            if (1..n).any(|i| find(&mut parent, i) != root) {
                return Err(bad(format!("motif {m} is not connected")));
            }
            let free_sum: u32 = free.iter().map(|&f| u32::from(f)).sum();
            let max_free = free.iter().copied().max().unwrap_or(0);
            let phi = (free_sum as i32) - 2;
            let cur_ub: i32 = (0..10)
                .filter(|&e| e != HYDROGEN)
                .map(|e| u[e] * i32::from(composition[e]))
                .sum();
            if phi > cur_ub {
                for idx in 0..n {
                    let e = usize::from(elements[idx]);
                    let val_excess = (u32::from(free[idx]) + deg_order[idx]) as i32 - 2;
                    if val_excess > u[e] {
                        u[e] = val_excess;
                    }
                }
            }
            let psi = (free_sum as i32) - 2 * i32::from(max_free.min(3));
            let cur_lb: i32 = (0..10)
                .filter(|&e| e != HYDROGEN)
                .map(|e| l_tree[e] * i32::from(composition[e]))
                .sum();
            if psi < cur_lb {
                for &el in &elements {
                    let e = usize::from(el);
                    l_tree[e] = l_tree[e].min(-3);
                }
            }
            let expected_parity: u32 = (0..10)
                .filter(|&e| e != HYDROGEN)
                .map(|e| u32::from(STD_PARITY[e]) * u32::from(composition[e]))
                .sum();
            if (free_sum & 1) != (expected_parity & 1) {
                parity_ok = false;
            }
            let normal_valence = [4, 0, 3, 2, 1, 3, 2, 1, 1, 1];
            let terminal_h_limits = (0..n)
                .filter_map(|idx| {
                    let element = usize::from(elements[idx]);
                    let limit = if ELEMENTS[element] == 15 { 2 } else { 0 };
                    (charges[idx] == 0
                        && u32::from(free[idx]) + deg_order[idx] > normal_valence[element]
                        && free[idx] > limit)
                        .then_some((idx as u16, limit))
                })
                .collect();
            motifs.push(Motif {
                free_sum,
                max_free,
                elements,
                free,
                charges,
                terminal_h_limits,
                bonds,
                fp_bits: Vec::new(),
                composition,
                ub_excess: 0,
                rdbe_two: 0,
                lb_tree: 0,
            });
        }
        if motifs.is_empty() || motifs.len() > MAX_MOTIFS {
            return Err(bad(format!("{} motifs (needs 1 to {MAX_MOTIFS})", motifs.len())));
        }
        for motif in &mut motifs {
            let ub_excess: i32 = (0..10)
                .filter(|&e| e != HYDROGEN)
                .map(|e| u[e] * i32::from(motif.composition[e]))
                .sum();
            let phi = (motif.free_sum as i32) - 2;
            debug_assert!(phi <= ub_excess, "connected motif violated upper bound");
            let lb_tree: i32 = (0..10)
                .filter(|&e| e != HYDROGEN)
                .map(|e| l_tree[e] * i32::from(motif.composition[e]))
                .sum();
            let psi = (motif.free_sum as i32) - 2 * i32::from(motif.max_free.min(3));
            debug_assert!(psi >= lb_tree, "motif violated lower tree bound");
            motif.ub_excess = ub_excess;
            motif.rdbe_two = ub_excess - phi;
            motif.lb_tree = lb_tree;
        }
        let bounds = VocabBounds {
            present_mask,
            u,
            l_tree,
            parity: parity_ok.then_some(STD_PARITY),
        };
        Ok(Self {
            motifs,
            bounds,
            hybrid: false,
            lookahead: false,
            physical_closure: false,
            junction_fp_bits: std::collections::HashMap::new(),
            wl_ball_fp_bits: std::collections::HashMap::new(),
            diverse_depth2: 0,
        })
    }

    /// Return a copy with hybrid ring-closure tokens enabled or disabled.
    pub fn with_hybrid(mut self, hybrid: bool) -> Self {
        self.hybrid = hybrid;
        self
    }

    /// Return a copy with RDBE & hydrogen-interval lookahead pruning enabled or disabled.
    pub fn with_lookahead(mut self, lookahead: bool) -> Self {
        self.lookahead = lookahead;
        self
    }

    /// First token id of `CLOSE back` (`MOTIF_BASE + self.len()`).
    pub fn close_base(&self) -> u32 {
        MOTIF_BASE + self.motifs.len() as u32
    }

    /// Total number of output-side token ids for this vocabulary configuration.
    pub fn n_out(&self) -> usize {
        MOTIF_BASE as usize + self.motifs.len() + if self.hybrid { MAX_GRAPH_ATOMS } else { 0 }
    }

    /// Number of motifs.
    pub fn len(&self) -> usize {
        self.motifs.len()
    }

    /// Whether the vocabulary is empty (never, for a loaded one).
    pub fn is_empty(&self) -> bool {
        self.motifs.is_empty()
    }
}

/// Where the machine is inside one attachment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Nothing read yet: the root motif comes next.
    Start,
    /// Between attachments: `ATOM a` opens one, `END` pops.
    Body,
    /// `ATOM a` read.
    AfterAtom(u8),
    /// `ATOM a BOND o` read.
    AfterBond(u8, u8),
    /// `ATOM a BOND o MOTIF m` read: the entry atom comes next.
    AfterMotif(u8, u8, u32),
    /// The root was popped.
    Done,
}

/// The stack machine that reads a motif sequence and builds the graph.
///
/// [`allowed`](Self::allowed) is the decoder's mask and
/// [`apply`](Self::apply) the transition; `apply` on a token that is not
/// allowed is an error and leaves the machine unchanged.
#[derive(Clone, Debug)]
pub struct MotifMachine {
    /// Element index of every atom added so far.
    pub elements: Vec<u8>,
    /// Bond order every atom can still spend.
    pub free: Vec<u8>,
    terminal_h_limits: Vec<(u16, u8)>,
    /// Formal charge of every atom added so far.
    pub charges: Vec<i8>,
    /// Whether each atom belongs to a motif currently open on `stack`.
    pub in_open: Vec<bool>,
    /// Bonds in the order they were added, `(i, j, order)`.
    pub bonds: Vec<(u16, u16, u8)>,
    /// Open motifs as `(first atom, atoms)`, the top last.
    pub stack: Vec<(u16, u16)>,
    /// Open motif ids parallel to `stack`, enabling exact `(parent_motif, a, o, child_motif, b)` junction lookup.
    pub motif_stack: Vec<u16>,
    /// Position inside the grammar.
    pub phase: Phase,
    /// Heavy-atom counts so far (the hydrogen entry stays 0).
    pub counts: Formula,
    /// Sum of `free`: the hydrogens the graph would carry if closed now.
    pub free_sum: u32,
    /// Sum of `free` over atoms currently open on `stack`.
    pub open_free: u32,
    /// Motifs added.
    pub motifs: u32,
    /// Ring-closure bonds added.
    pub closures: u32,
    /// Bitset of fingerprint bit indices satisfied by placed motifs so far.
    pub satisfied_fp: Vec<u64>,
}

impl Default for MotifMachine {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy)]
struct LookaheadCtx {
    target_h: i32,
    rem_atoms: usize,
    u_rem: i32,
    l_tree_rem: i32,
    f_cur: i32,
    f_open: i32,
    f_frozen: i32,
}

impl LookaheadCtx {
    #[inline]
    fn body_interval(
        hybrid: bool,
        rem_atoms: usize,
        f_after: i32,
        open_after: i32,
        frozen_after: i32,
        u_after: i32,
        l_after: i32,
    ) -> Option<(i32, i32)> {
        if rem_atoms > 0 && open_after <= 0 {
            return None;
        }
        if rem_atoms == 0 && open_after == 0 {
            return (f_after >= 0).then_some((f_after, f_after));
        }
        let h_max = f_after + u_after;
        let h_min = if hybrid {
            (frozen_after - open_after - u_after).max(0)
        } else {
            let stack_lb = frozen_after + (open_after - 3 * (rem_atoms as i32)).max(0);
            (f_after + l_after).max(stack_lb).max(0)
        };
        (h_max >= 0 && h_min <= h_max).then_some((h_min, h_max))
    }

    #[inline]
    fn contains(&self, interval: Option<(i32, i32)>) -> bool {
        interval.is_some_and(|(lo, hi)| lo <= self.target_h && self.target_h <= hi)
    }

    #[inline]
    fn allows_start_motif(&self, vocab: &MotifVocab, motif: &Motif) -> bool {
        let rem_after = self.rem_atoms - motif.elements.len();
        let f_after = motif.free_sum as i32;
        self.contains(Self::body_interval(
            vocab.hybrid,
            rem_after,
            f_after,
            f_after,
            0,
            self.u_rem - motif.ub_excess,
            self.l_tree_rem - motif.lb_tree,
        ))
    }

    #[inline]
    fn allows_attach_motif(&self, vocab: &MotifVocab, o: u8, motif: &Motif) -> bool {
        let rem_after = self.rem_atoms - motif.elements.len();
        let delta_f = (motif.free_sum as i32) - 2 * i32::from(o);
        self.contains(Self::body_interval(
            vocab.hybrid,
            rem_after,
            self.f_cur + delta_f,
            self.f_open + delta_f,
            self.f_frozen,
            self.u_rem - motif.ub_excess,
            self.l_tree_rem - motif.lb_tree,
        ))
    }

    #[inline]
    fn allows_pop_frame(&self, vocab: &MotifVocab, frame_free: u32) -> bool {
        let ff = frame_free as i32;
        self.contains(Self::body_interval(
            vocab.hybrid,
            self.rem_atoms,
            self.f_cur,
            self.f_open - ff,
            self.f_frozen + ff,
            self.u_rem,
            self.l_tree_rem,
        ))
    }

    #[inline]
    fn allows_open_atom(&self, machine: &MotifMachine, vocab: &MotifVocab, src: u16) -> bool {
        let can_attach = self.rem_atoms > 0;
        let can_close = vocab.hybrid && machine.can_close_from(src, 1);
        if !can_attach && !can_close {
            return false;
        }
        let h_max = if can_attach {
            self.f_cur + self.u_rem
        } else {
            self.f_cur - 2 + self.u_rem
        };
        let h_min = if vocab.hybrid {
            (self.f_frozen - self.f_open - self.u_rem).max(0)
        } else {
            let stack_lb = self.f_frozen + (self.f_open - 3 * (self.rem_atoms as i32)).max(0);
            (self.f_cur + self.l_tree_rem).max(stack_lb).max(0)
        };
        h_max >= 0 && h_min <= self.target_h && self.target_h <= h_max
    }

    #[inline]
    fn allows_bond(&self, machine: &MotifMachine, vocab: &MotifVocab, src: u16, o: u8) -> bool {
        let o_i = i32::from(o);
        let can_attach = self.rem_atoms > 0;
        let can_close = vocab.hybrid && machine.can_close_from(src, o);
        if !can_attach && !can_close {
            return false;
        }
        let h_max = if can_attach {
            self.f_cur - 2 * (o_i - 1) + self.u_rem
        } else {
            self.f_cur - 2 * o_i + self.u_rem
        };
        let h_min = if vocab.hybrid {
            (self.f_frozen - self.f_open - self.u_rem).max(0)
        } else {
            let stack_lb = self.f_frozen
                + (self.f_open - o_i - 3 * (self.rem_atoms.saturating_sub(1) as i32)).max(0);
            (self.f_cur + self.l_tree_rem).max(stack_lb).max(0)
        };
        h_max >= 0 && h_min <= self.target_h && self.target_h <= h_max
    }

    #[inline]
    fn allows_close(&self, machine: &MotifMachine, vocab: &MotifVocab, o: u8, dst: u16) -> bool {
        let o_i = i32::from(o);
        let dst_open = machine.in_open[usize::from(dst)];
        let open_after = self.f_open - o_i - if dst_open { o_i } else { 0 };
        let frozen_after = self.f_frozen - if dst_open { 0 } else { o_i };
        self.contains(Self::body_interval(
            vocab.hybrid,
            self.rem_atoms,
            self.f_cur - 2 * o_i,
            open_after,
            frozen_after,
            self.u_rem,
            self.l_tree_rem,
        ))
    }
}

#[inline]
fn splitmix64_wl(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Compute Kekulé-invariant Weisfeiler-Lehman `r`-ball (`r in 1..=3`) 64-bit hashes
/// over all valence-frozen balls (`free[u] == 0` when `!all_closed`, or all atoms with
/// `final_h = free[u]` when `all_closed`). Stack-allocated graph traversal.
pub fn compute_frozen_wl_hashes(
    elements: &[u8],
    charges: &[i8],
    free: &[u8],
    bonds: &[(u16, u16, u8)],
    all_closed: bool,
    out: &mut Vec<u64>,
) {
    out.clear();
    let n = elements.len();
    if n == 0 || n > MAX_GRAPH_ATOMS {
        return;
    }
    let mut adj_nbr = [[0u8; 8]; MAX_GRAPH_ATOMS];
    let mut adj_ord = [[0u8; 8]; MAX_GRAPH_ATOMS];
    let mut deg = [0u8; MAX_GRAPH_ATOMS];
    let mut has_pi = [false; MAX_GRAPH_ATOMS];

    for &(u16_a, u16_b, ord) in bonds {
        let u = usize::from(u16_a);
        let v = usize::from(u16_b);
        if u >= n || v >= n || u == v {
            continue;
        }
        if ord >= 2 {
            has_pi[u] = true;
            has_pi[v] = true;
        }
        let du = usize::from(deg[u]);
        if du < 8 {
            adj_nbr[u][du] = v as u8;
            adj_ord[u][du] = ord;
            deg[u] += 1;
        }
        let dv = usize::from(deg[v]);
        if dv < 8 {
            adj_nbr[v][dv] = u as u8;
            adj_ord[v][dv] = ord;
            deg[v] += 1;
        }
    }

    let shares_ring_le6 = |src: usize, dst: usize| -> bool {
        let mut dist = [255u8; MAX_GRAPH_ATOMS];
        let mut q = [0u8; MAX_GRAPH_ATOMS];
        let mut head = 0usize;
        let mut tail = 0usize;
        dist[src] = 0;
        q[tail] = src as u8;
        tail += 1;
        while head < tail {
            let cur = usize::from(q[head]);
            head += 1;
            let d_cur = dist[cur];
            if d_cur >= 5 {
                continue;
            }
            let dc = usize::from(deg[cur]);
            for k in 0..dc {
                let nb = usize::from(adj_nbr[cur][k]);
                if (cur == src && nb == dst) || (cur == dst && nb == src) {
                    continue;
                }
                if nb == dst {
                    return true;
                }
                if dist[nb] == 255 {
                    dist[nb] = d_cur + 1;
                    q[tail] = nb as u8;
                    tail += 1;
                }
            }
        }
        false
    };

    let mut froz_prev = [false; MAX_GRAPH_ATOMS];
    let mut h_prev = [0u64; MAX_GRAPH_ATOMS];
    for u in 0..n {
        let is_f = all_closed || free[u] == 0;
        froz_prev[u] = is_f;
        if is_f {
            let final_h = u64::from(free[u]);
            let c_enc = ((i16::from(charges[u]) + 16).clamp(0, 31)) as u64;
            let raw0 = u64::from(elements[u])
                | (c_enc << 8)
                | (final_h << 16)
                | (u64::from(deg[u]) << 24);
            h_prev[u] = splitmix64_wl(raw0);
        }
    }

    for r in 1u64..=3u64 {
        let mut froz_cur = [false; MAX_GRAPH_ATOMS];
        let mut h_cur = [0u64; MAX_GRAPH_ATOMS];
        let mut any_frozen = false;
        for u in 0..n {
            if !froz_prev[u] {
                continue;
            }
            let du = usize::from(deg[u]);
            let mut all_nb_froz = true;
            for k in 0..du {
                if !froz_prev[usize::from(adj_nbr[u][k])] {
                    all_nb_froz = false;
                    break;
                }
            }
            if !all_nb_froz {
                continue;
            }
            froz_cur[u] = true;
            any_frozen = true;
            let mut nb_codes = [0u64; 8];
            for k in 0..du {
                let v = usize::from(adj_nbr[u][k]);
                let ord = adj_ord[u][k];
                // Each later radius is eligible at a subset of the centres
                // processed at radius 1. Bond classes only depend on the graph.
                if r == 1 && ord <= 2 && has_pi[u] && has_pi[v] && shares_ring_le6(u, v) {
                    adj_ord[u][k] = 4;
                }
                let bclass = u64::from(adj_ord[u][k]);
                nb_codes[k] = splitmix64_wl((bclass << 56) ^ (h_prev[v] & 0x00FF_FFFF_FFFF_FFFF));
            }
            nb_codes[..du].sort_unstable();
            let mut acc = splitmix64_wl(h_prev[u] ^ r.wrapping_mul(0x517C_C1B7_2722_0A95));
            for &code in &nb_codes[..du] {
                acc = splitmix64_wl(acc ^ code);
            }
            h_cur[u] = acc;
            out.push((r << 62) | (acc & 0x3FFF_FFFF_FFFF_FFFF));
        }
        if !any_frozen {
            break;
        }
        froz_prev = froz_cur;
        h_prev = h_cur;
    }
}

impl MotifMachine {
    /// The initial state.
    pub fn new() -> Self {
        Self {
            elements: Vec::new(),
            free: Vec::new(),
            terminal_h_limits: Vec::new(),
            charges: Vec::new(),
            in_open: Vec::new(),
            bonds: Vec::new(),
            stack: Vec::new(),
            motif_stack: Vec::new(),
            phase: Phase::Start,
            counts: [0; 10],
            free_sum: 0,
            open_free: 0,
            motifs: 0,
            closures: 0,
            satisfied_fp: Vec::new(),
        }
    }

    /// Whether fingerprint bit `bit` has been marked satisfied by placed motifs.
    #[inline]
    pub fn is_fp_bit_satisfied(&self, bit: u16) -> bool {
        let idx = usize::from(bit);
        let word = idx >> 6;
        word < self.satisfied_fp.len() && ((self.satisfied_fp[word] >> (idx & 63)) & 1) != 0
    }

    /// Compute the 40-element per-step dynamic progress features and `[slots]`
    /// confidence-weighted unsatisfied-positive fingerprint weights for `budget`
    /// and query fingerprint slot pairs `(token_ids, bucket_ids)` (`len == slots`).
    pub fn step_progress_features(
        &self,
        budget: &Formula,
        token_ids: &[u32],
        bucket_ids: &[u32],
        out_feat: &mut [f32; MOTIF_STEP_FEATURES],
        out_unsat_weights: &mut [f32],
    ) {
        debug_assert_eq!(token_ids.len(), bucket_ids.len());
        debug_assert_eq!(token_ids.len(), out_unsat_weights.len());
        out_feat.fill(0.0);
        const SCALE: f32 = 1.0 / 32.0;
        let mut h_idx = 0usize;
        for e in 0..10 {
            if e == HYDROGEN {
                continue;
            }
            let rem = budget[e].saturating_sub(self.counts[e]);
            out_feat[h_idx] = f32::from(rem) * SCALE;
            out_feat[9 + h_idx] = (f32::from(rem)).ln_1p() * 0.25;
            out_feat[18 + h_idx] = if self.counts[e] >= budget[e] { 1.0 } else { 0.0 };
            h_idx += 1;
        }
        let h_diff = i32::from(budget[HYDROGEN]) - (self.free_sum as i32);
        out_feat[27] = (h_diff as f32) * SCALE;
        out_feat[28] = (h_diff.abs() as f32) * SCALE;
        out_feat[29] = (self.open_free as f32) * SCALE;
        out_feat[30] = (self.free_sum.saturating_sub(self.open_free) as f32) * SCALE;
        out_feat[31] = (self.stack.len() as f32) * 0.125;
        out_feat[32] = (self.closures as f32) * 0.25;
        match self.phase {
            Phase::Start => out_feat[33] = 1.0,
            Phase::Body => out_feat[34] = 1.0,
            Phase::AfterAtom(_) => out_feat[35] = 1.0,
            Phase::AfterBond(..) => out_feat[36] = 1.0,
            Phase::AfterMotif(..) => out_feat[37] = 1.0,
            Phase::Done => {}
        }

        let mut pos_total = 0u32;
        let mut pos_unsat = 0u32;
        let mut neg_total = 0u32;
        let mut neg_violated = 0u32;
        let mut unsat_weight_sum = 0.0f32;
        for (s, (&tid, &bucket)) in token_ids.iter().zip(bucket_ids).enumerate() {
            if tid == 0 || bucket == 0 {
                out_unsat_weights[s] = 0.0;
                continue;
            }
            let bit = (tid - 1) as u16;
            let sat = self.is_fp_bit_satisfied(bit);
            if bucket <= 8 {
                pos_total += 1;
                if !sat {
                    pos_unsat += 1;
                    let w = bucket as f32;
                    out_unsat_weights[s] = w;
                    unsat_weight_sum += w;
                } else {
                    out_unsat_weights[s] = 0.0;
                }
            } else {
                out_unsat_weights[s] = 0.0;
                neg_total += 1;
                if sat {
                    neg_violated += 1;
                }
            }
        }
        if unsat_weight_sum > 0.0 {
            let inv = 1.0 / unsat_weight_sum;
            for w in out_unsat_weights.iter_mut() {
                *w *= inv;
            }
        }
        out_feat[38] = if pos_total > 0 {
            (pos_unsat as f32) / (pos_total as f32)
        } else {
            0.0
        };
        out_feat[39] = if neg_total > 0 {
            (neg_violated as f32) / (neg_total as f32)
        } else {
            0.0
        };
    }

    /// Whether the sequence is complete.
    pub fn done(&self) -> bool {
        self.phase == Phase::Done
    }

    /// The formula of the graph as it stands: heavy atoms plus the hydrogens
    /// that `free` leaves (exact: [`MAX_GRAPH_ATOMS`] keeps the sum in range).
    pub fn formula(&self) -> Formula {
        let mut out = self.counts;
        out[HYDROGEN] = u16::try_from(self.free_sum).expect("free_sum is bounded by MAX_GRAPH_ATOMS");
        out
    }

    /// Whether atoms `u` and `v` already share a bond.
    #[inline]
    pub fn has_bond(&self, u: u16, v: u16) -> bool {
        self.bonds
            .iter()
            .any(|&(a, b, _)| (a == u && b == v) || (a == v && b == u))
    }

    /// Whether `src` can form a valid ring-closure bond of order at least `min_order`
    /// with some already-placed non-adjacent atom `dst != src`.
    #[inline]
    pub fn can_close_from(&self, src: u16, min_order: u8) -> bool {
        if !self
            .free
            .get(usize::from(src))
            .is_some_and(|&f| f >= min_order)
        {
            return false;
        }
        let n = self.elements.len() as u16;
        (0..n).any(|dst| {
            dst != src
                && self.free[usize::from(dst)] >= min_order
                && !self.has_bond(src, dst)
        })
    }

    fn lookahead_ctx(&self, vocab: &MotifVocab, budget: &Formula) -> Option<LookaheadCtx> {
        if self.elements.len() > MAX_GRAPH_ATOMS {
            return None;
        }
        let mut rem_atoms = 0usize;
        let mut u_rem = 0i32;
        let mut l_tree_rem = 0i32;
        let mut rem_parity = 0u32;
        let parity_tbl = vocab.bounds.parity;
        for e in 0..10 {
            if e == HYDROGEN {
                continue;
            }
            if self.counts[e] > budget[e] {
                return None;
            }
            let rem = budget[e] - self.counts[e];
            if rem > 0 && (vocab.bounds.present_mask & (1u16 << e)) == 0 {
                return None;
            }
            rem_atoms += usize::from(rem);
            u_rem += vocab.bounds.u[e] * i32::from(rem);
            l_tree_rem += vocab.bounds.l_tree[e] * i32::from(rem);
            if let Some(p) = parity_tbl {
                rem_parity += u32::from(p[e]) * u32::from(rem);
            }
        }
        if self.elements.len() + rem_atoms > MAX_GRAPH_ATOMS {
            return None;
        }
        if parity_tbl.is_some() {
            let cur_f = if self.phase == Phase::Start {
                0
            } else {
                self.free_sum
            };
            if ((cur_f + rem_parity) & 1) != (u32::from(budget[HYDROGEN]) & 1) {
                return None;
            }
        }
        let f_cur = self.free_sum as i32;
        let f_open = self.open_free as i32;
        Some(LookaheadCtx {
            target_h: i32::from(budget[HYDROGEN]),
            rem_atoms,
            u_rem,
            l_tree_rem,
            f_cur,
            f_open,
            f_frozen: f_cur - f_open,
        })
    }

    /// Achievable final hydrogen-count interval `(h_min, h_max)` from the current
    /// state given `budget`'s heavy-atom counts, or `None` if no valid completion
    /// can satisfy `budget` (due to heavy-atom overflow, missing vocabulary element,
    /// valence parity mismatch, or no reachable attachment site).
    pub fn h_interval(&self, vocab: &MotifVocab, budget: &Formula) -> Option<(u32, u32)> {
        let ctx = self.lookahead_ctx(vocab, budget)?;
        let (lo, hi) = match self.phase {
            Phase::Start => {
                if ctx.rem_atoms == 0 {
                    return None;
                }
                let h_max = 2 + ctx.u_rem;
                let h_min = if vocab.hybrid {
                    0
                } else {
                    ctx.l_tree_rem.max(0)
                };
                (h_min, h_max)
            }
            Phase::Body => LookaheadCtx::body_interval(
                vocab.hybrid,
                ctx.rem_atoms,
                ctx.f_cur,
                ctx.f_open,
                ctx.f_frozen,
                ctx.u_rem,
                ctx.l_tree_rem,
            )?,
            Phase::AfterAtom(a) => {
                let &(start, size) = self.stack.last()?;
                if u16::from(a) >= size {
                    return None;
                }
                let src = start + u16::from(a);
                let can_attach = ctx.rem_atoms > 0;
                let can_close = vocab.hybrid && self.can_close_from(src, 1);
                if !can_attach && !can_close {
                    return None;
                }
                let h_max = if can_attach {
                    ctx.f_cur + ctx.u_rem
                } else {
                    ctx.f_cur - 2 + ctx.u_rem
                };
                let h_min = if vocab.hybrid {
                    (ctx.f_frozen - ctx.f_open - ctx.u_rem).max(0)
                } else {
                    let stack_lb =
                        ctx.f_frozen + (ctx.f_open - 3 * (ctx.rem_atoms as i32)).max(0);
                    (ctx.f_cur + ctx.l_tree_rem).max(stack_lb).max(0)
                };
                (h_min, h_max)
            }
            Phase::AfterBond(a, o) => {
                let &(start, size) = self.stack.last()?;
                if u16::from(a) >= size {
                    return None;
                }
                let src = start + u16::from(a);
                let o_i = i32::from(o);
                let can_attach = ctx.rem_atoms > 0;
                let can_close = vocab.hybrid && self.can_close_from(src, o);
                if !can_attach && !can_close {
                    return None;
                }
                let h_max = if can_attach {
                    ctx.f_cur - 2 * (o_i - 1) + ctx.u_rem
                } else {
                    ctx.f_cur - 2 * o_i + ctx.u_rem
                };
                let h_min = if vocab.hybrid {
                    (ctx.f_frozen - ctx.f_open - ctx.u_rem).max(0)
                } else {
                    let stack_lb = ctx.f_frozen
                        + (ctx.f_open - o_i - 3 * (ctx.rem_atoms.saturating_sub(1) as i32)).max(0);
                    (ctx.f_cur + ctx.l_tree_rem).max(stack_lb).max(0)
                };
                (h_min, h_max)
            }
            Phase::AfterMotif(_, o, m) => {
                let motif = vocab.motifs.get(m as usize)?;
                if !self.fits(motif, Some(budget)) {
                    return None;
                }
                let rem_after = ctx.rem_atoms - motif.elements.len();
                let delta_f = (motif.free_sum as i32) - 2 * i32::from(o);
                LookaheadCtx::body_interval(
                    vocab.hybrid,
                    rem_after,
                    ctx.f_cur + delta_f,
                    ctx.f_open + delta_f,
                    ctx.f_frozen,
                    ctx.u_rem - motif.ub_excess,
                    ctx.l_tree_rem - motif.lb_tree,
                )?
            }
            Phase::Done => {
                if ctx.rem_atoms != 0 {
                    return None;
                }
                (ctx.f_cur, ctx.f_cur)
            }
        };
        if hi < 0 || lo > hi {
            return None;
        }
        Some((lo as u32, hi as u32))
    }

    /// Achievable final `2 * RDBE` interval `(rdbe_two_min, rdbe_two_max)` under
    /// standard valence reference (`2 + sum_{e != H} (v_std(e) - 2)*budget[e] - H`).
    pub fn rdbe_two_interval(&self, vocab: &MotifVocab, budget: &Formula) -> Option<(i32, i32)> {
        let (h_min, h_max) = self.h_interval(vocab, budget)?;
        let s_std: i32 = 2
            + (0..10)
                .filter(|&e| e != HYDROGEN)
                .map(|e| STD_VALENCE_EXCESS[e] * i32::from(budget[e]))
                .sum::<i32>();
        Some((s_std - (h_max as i32), s_std - (h_min as i32)))
    }

    /// Whether the target formula `budget` lies inside the achievable RDBE and
    /// hydrogen-count interval from this state.
    #[inline]
    pub fn lookahead_ok(&self, vocab: &MotifVocab, budget: &Formula) -> bool {
        self.h_interval(vocab, budget).is_some_and(|(lo, hi)| {
            let h = u32::from(budget[HYDROGEN]);
            lo <= h && h <= hi
        })
    }

    fn fits(&self, motif: &Motif, budget: Option<&Formula>) -> bool {
        if self.elements.len() + motif.elements.len() > MAX_GRAPH_ATOMS {
            return false;
        }
        match budget {
            None => true,
            // Counts stay at or below MAX_GRAPH_ATOMS, so the sum cannot wrap.
            Some(target) => (0..10)
                .all(|e| e == HYDROGEN || self.counts[e] + motif.composition[e] <= target[e]),
        }
    }

    fn top_free(&self, a: u8) -> Option<u8> {
        let &(start, size) = self.stack.last()?;
        (u16::from(a) < size).then(|| self.free[usize::from(start) + usize::from(a)])
    }

    /// Whether `token` may come next. `budget` adds the exact-formula rule:
    /// a motif must fit the heavy atoms still missing, and the `END` that
    /// empties the stack needs every heavy count met and `free_sum` equal to
    /// the target's hydrogens. When `vocab.hybrid` is enabled, `CLOSE back`
    /// tokens are permitted in `Phase::AfterBond`. When `vocab.lookahead` is
    /// enabled with `budget`, any token whose successor state violates the
    /// RDBE & hydrogen-interval lookahead bounds is immediately rejected.
    pub fn allowed(&self, vocab: &MotifVocab, budget: Option<&Formula>, token: u32) -> bool {
        let la_ctx = match (vocab.lookahead, budget) {
            (true, Some(target)) => {
                if !self.lookahead_ok(vocab, target) {
                    return false;
                }
                Some(self.lookahead_ctx(vocab, target).expect("checked by lookahead_ok"))
            }
            _ => None,
        };
        let motif_of = |token: u32| {
            token
                .checked_sub(MOTIF_BASE)
                .and_then(|m| vocab.motifs.get(m as usize))
        };
        let close_of = |token: u32| {
            if !vocab.hybrid {
                return None;
            }
            token
                .checked_sub(vocab.close_base())
                .filter(|&back| (back as usize) < MAX_GRAPH_ATOMS && (back as usize) < self.elements.len())
                .map(|back| (self.elements.len() - 1 - back as usize) as u16)
        };
        let atom_of = |token: u32| {
            (ATOM_BASE..ATOM_BASE + MAX_MOTIF_ATOMS as u32)
                .contains(&token)
                .then(|| (token - ATOM_BASE) as u8)
        };
        let bond_of =
            |token: u32| (BOND_BASE + 1..=BOND_BASE + 3).contains(&token).then(|| (token - BOND_BASE) as u8);
        match self.phase {
            Phase::Start => motif_of(token).is_some_and(|motif| {
                self.fits(motif, budget)
                    && la_ctx.is_none_or(|ctx| ctx.allows_start_motif(vocab, motif))
            }),
            Phase::Body => {
                if token == END {
                    if !self.end_respects_hydrogen_limits(vocab) {
                        return false;
                    }
                    return match budget {
                        Some(target) if self.stack.len() == 1 => {
                            (0..10).all(|e| e == HYDROGEN || self.counts[e] == target[e])
                                && self.free_sum == u32::from(target[HYDROGEN])
                        }
                        _ => la_ctx.is_none_or(|ctx| {
                            let &(start, size) = self.stack.last().expect("body has a frame");
                            let ff: u32 = self.free
                                [usize::from(start)..usize::from(start) + usize::from(size)]
                                .iter()
                                .map(|&f| u32::from(f))
                                .sum();
                            ctx.allows_pop_frame(vocab, ff)
                        }),
                    };
                }
                atom_of(token).is_some_and(|a| {
                    self.top_free(a).is_some_and(|f| f >= 1)
                        && la_ctx.is_none_or(|ctx| {
                            let src = self.stack.last().expect("body has a frame").0 + u16::from(a);
                            ctx.allows_open_atom(self, vocab, src)
                        })
                })
            }
            Phase::AfterAtom(a) => bond_of(token).is_some_and(|o| {
                self.top_free(a).is_some_and(|f| f >= o)
                    && la_ctx.is_none_or(|ctx| {
                        let src = self.stack.last().expect("after_atom has a frame").0 + u16::from(a);
                        ctx.allows_bond(self, vocab, src, o)
                    })
            }),
            Phase::AfterBond(a, o) => {
                if let Some(motif) = motif_of(token) {
                    return motif.max_free >= o
                        && self.fits(motif, budget)
                        && la_ctx.is_none_or(|ctx| ctx.allows_attach_motif(vocab, o, motif));
                }
                close_of(token).is_some_and(|dst| {
                    let Some(f_src) = self.top_free(a) else {
                        return false;
                    };
                    let src = self.stack.last().expect("after_bond has a frame").0 + u16::from(a);
                    f_src >= o
                        && dst != src
                        && self.free[usize::from(dst)] >= o
                        && !self.has_bond(src, dst)
                        && la_ctx.is_none_or(|ctx| ctx.allows_close(self, vocab, o, dst))
                })
            }
            Phase::AfterMotif(_, o, m) => atom_of(token).is_some_and(|b| {
                vocab.motifs[m as usize]
                    .free
                    .get(usize::from(b))
                    .is_some_and(|&f| f >= o)
            }),
            Phase::Done => false,
        }
    }

    #[inline]
    fn end_respects_hydrogen_limits(&self, vocab: &MotifVocab) -> bool {
        // Popped atoms can still receive a ring-closure bond. Check only the terminal END.
        !vocab.physical_closure
            || self.stack.len() != 1
            || self.terminal_h_limits.iter().all(|&(i, limit)| self.free[usize::from(i)] <= limit)
    }

    /// Every token [`allowed`](Self::allowed) accepts, in id order.
    pub fn allowed_tokens(&self, vocab: &MotifVocab, budget: Option<&Formula>, out: &mut Vec<u32>) {
        out.clear();
        let la_ctx = match (vocab.lookahead, budget) {
            (true, Some(target)) => {
                if !self.lookahead_ok(vocab, target) {
                    return;
                }
                Some(self.lookahead_ctx(vocab, target).expect("checked by lookahead_ok"))
            }
            _ => None,
        };
        match self.phase {
            Phase::Start => {
                for (m, motif) in vocab.motifs.iter().enumerate() {
                    if self.fits(motif, budget)
                        && la_ctx.is_none_or(|ctx| ctx.allows_start_motif(vocab, motif))
                    {
                        out.push(MOTIF_BASE + m as u32);
                    }
                }
            }
            Phase::Body => {
                let end_ok = match budget {
                    Some(target) if self.stack.len() == 1 => {
                        (0..10).all(|e| e == HYDROGEN || self.counts[e] == target[e])
                            && self.free_sum == u32::from(target[HYDROGEN])
                    }
                    _ => la_ctx.is_none_or(|ctx| {
                        let &(start, size) = self.stack.last().expect("body has a frame");
                        let ff: u32 = self.free
                            [usize::from(start)..usize::from(start) + usize::from(size)]
                            .iter()
                            .map(|&f| u32::from(f))
                            .sum();
                        ctx.allows_pop_frame(vocab, ff)
                    }),
                };
                if end_ok && self.end_respects_hydrogen_limits(vocab) {
                    out.push(END);
                }
                if let Some(&(start, size)) = self.stack.last() {
                    let lim = usize::from(size).min(MAX_MOTIF_ATOMS);
                    for a in 0..lim {
                        if self.free[usize::from(start) + a] >= 1
                            && la_ctx.is_none_or(|ctx| {
                                ctx.allows_open_atom(self, vocab, start + a as u16)
                            })
                        {
                            out.push(ATOM_BASE + a as u32);
                        }
                    }
                }
            }
            Phase::AfterAtom(a) => {
                if let Some(f_src) = self.top_free(a) {
                    let src = self.stack.last().expect("after_atom has a frame").0 + u16::from(a);
                    for o in 1..=3u8.min(f_src) {
                        if la_ctx.is_none_or(|ctx| ctx.allows_bond(self, vocab, src, o)) {
                            out.push(BOND_BASE + u32::from(o));
                        }
                    }
                }
            }
            Phase::AfterBond(a, o) => {
                for (m, motif) in vocab.motifs.iter().enumerate() {
                    if motif.max_free >= o
                        && self.fits(motif, budget)
                        && la_ctx.is_none_or(|ctx| ctx.allows_attach_motif(vocab, o, motif))
                    {
                        out.push(MOTIF_BASE + m as u32);
                    }
                }
                if vocab.hybrid
                    && self.top_free(a).is_some_and(|f| f >= o)
                    && !self.elements.is_empty()
                {
                    let src = self.stack.last().expect("after_bond has a frame").0 + u16::from(a);
                    let mut adj = [false; MAX_GRAPH_ATOMS];
                    adj[usize::from(src)] = true;
                    for &(u, v, _) in &self.bonds {
                        if u == src {
                            adj[usize::from(v)] = true;
                        } else if v == src {
                            adj[usize::from(u)] = true;
                        }
                    }
                    let n = self.elements.len();
                    let close_base = vocab.close_base();
                    for back in 0..n {
                        let dst = n - 1 - back;
                        if !adj[dst]
                            && self.free[dst] >= o
                            && la_ctx.is_none_or(|ctx| ctx.allows_close(self, vocab, o, dst as u16))
                        {
                            out.push(close_base + back as u32);
                        }
                    }
                }
            }
            Phase::AfterMotif(_, o, m) => {
                let free = &vocab.motifs[m as usize].free;
                for (b, &f) in free.iter().enumerate() {
                    if f >= o {
                        out.push(ATOM_BASE + b as u32);
                    }
                }
            }
            Phase::Done => {}
        }
    }

    /// Whether no continuation can be accepted under `budget`. Once every
    /// heavy atom is placed no motif fits any more, so `free_sum` is final:
    /// the state is dead if that is not the target's hydrogen count, or if
    /// an attachment is already open. A search may drop such a state; it
    /// never drops one that could still be completed.
    pub fn dead(&self, budget: &Formula) -> bool {
        let placed = (0..10).all(|e| e == HYDROGEN || self.counts[e] == budget[e]);
        match self.phase {
            // Closing is all that is left, and the last `END` will be refused.
            Phase::Body => placed && self.free_sum != u32::from(budget[HYDROGEN]),
            // An attachment is open and no motif can complete it.
            Phase::AfterAtom(_) | Phase::AfterBond(..) => placed,
            Phase::Start | Phase::AfterMotif(..) | Phase::Done => false,
        }
    }

    /// Vocabulary-aware dead-state check supporting both hybrid ring closures
    /// and RDBE & hydrogen-interval lookahead pruning.
    pub fn dead_with(&self, vocab: &MotifVocab, budget: &Formula) -> bool {
        if vocab.lookahead {
            return !self.lookahead_ok(vocab, budget);
        }
        if !vocab.hybrid {
            return self.dead(budget);
        }
        let placed = (0..10).all(|e| e == HYDROGEN || self.counts[e] == budget[e]);
        let target_h = u32::from(budget[HYDROGEN]);
        match self.phase {
            Phase::Body => {
                placed
                    && (self.free_sum < target_h
                        || (self.open_free == 0 && self.free_sum != target_h))
            }
            Phase::AfterAtom(_) => placed && self.free_sum < target_h + 2,
            Phase::AfterBond(_, o) => placed && self.free_sum < target_h + 2 * u32::from(o),
            Phase::Start | Phase::AfterMotif(..) | Phase::Done => false,
        }
    }

    #[inline]
    fn mark_fp_bits(&mut self, bits: &[u16]) {
        mark_fp_bits(&mut self.satisfied_fp, bits);
    }

    fn mark_frozen_wl_bits(&mut self, vocab: &MotifVocab, all_closed: bool) {
        if vocab.wl_ball_fp_bits.is_empty() {
            return;
        }
        let mut hashes = Vec::with_capacity(64);
        compute_frozen_wl_hashes(
            &self.elements,
            &self.charges,
            &self.free,
            &self.bonds,
            all_closed,
            &mut hashes,
        );
        for h in hashes {
            if let Some(bits) = vocab.wl_ball_fp_bits.get(&h) {
                self.mark_fp_bits(bits);
            }
        }
    }

    fn push_motif(&mut self, motif_id: u16, motif: &Motif) -> u16 {
        let start = self.elements.len() as u16;
        self.elements.extend_from_slice(&motif.elements);
        self.free.extend_from_slice(&motif.free);
        self.charges.extend_from_slice(&motif.charges);
        self.terminal_h_limits.extend(motif.terminal_h_limits.iter().map(|&(i, limit)| (start + i, limit)));
        self.in_open
            .extend(std::iter::repeat_n(true, motif.elements.len()));
        for &(i, j, order) in &motif.bonds {
            self.bonds
                .push((start + u16::from(i), start + u16::from(j), order));
        }
        for e in 0..10 {
            self.counts[e] += motif.composition[e];
        }
        self.mark_fp_bits(&motif.fp_bits);
        self.free_sum += motif.free_sum;
        self.open_free += motif.free_sum;
        self.motifs += 1;
        self.stack.push((start, motif.elements.len() as u16));
        self.motif_stack.push(motif_id);
        start
    }

    /// Read `token`. [`Error::Config`] when it is not allowed (the machine
    /// is then unchanged); `budget` is the one given to
    /// [`allowed`](Self::allowed).
    pub fn apply(&mut self, vocab: &MotifVocab, budget: Option<&Formula>, token: u32) -> Result<()> {
        if !self.allowed(vocab, budget, token) {
            return Err(Error::config(format!(
                "MotifMachine::apply: token {token} is not allowed in {:?}",
                self.phase
            )));
        }
        match self.phase {
            Phase::Start => {
                let mid = (token - MOTIF_BASE) as u16;
                self.push_motif(mid, &vocab.motifs[usize::from(mid)]);
                self.phase = Phase::Body;
                self.mark_frozen_wl_bits(vocab, false);
            }
            Phase::Body if token == END => {
                let (start, size) = self.stack.pop().expect("allowed checked stack");
                let _ = self.motif_stack.pop();
                let s = usize::from(start);
                let e = s + usize::from(size);
                let mut popped_free = 0u32;
                for idx in s..e {
                    popped_free += u32::from(self.free[idx]);
                    self.in_open[idx] = false;
                }
                self.open_free -= popped_free;
                self.phase = if self.stack.is_empty() {
                    Phase::Done
                } else {
                    Phase::Body
                };
                if self.phase == Phase::Done {
                    self.mark_frozen_wl_bits(vocab, true);
                }
            }
            Phase::Body => self.phase = Phase::AfterAtom((token - ATOM_BASE) as u8),
            Phase::AfterAtom(a) => self.phase = Phase::AfterBond(a, (token - BOND_BASE) as u8),
            Phase::AfterBond(a, o) if vocab.hybrid && token >= vocab.close_base() => {
                let back = (token - vocab.close_base()) as usize;
                let dst = (self.elements.len() - 1 - back) as u16;
                let (parent, _) = *self.stack.last().expect("body phases keep a frame");
                let source = parent + u16::from(a);
                self.bonds.push((source, dst, o));
                self.free[usize::from(source)] -= o;
                self.free[usize::from(dst)] -= o;
                self.free_sum -= 2 * u32::from(o);
                self.open_free -= u32::from(o);
                if self.in_open[usize::from(dst)] {
                    self.open_free -= u32::from(o);
                }
                self.closures += 1;
                self.phase = Phase::Body;
                self.mark_frozen_wl_bits(vocab, false);
            }
            Phase::AfterBond(a, o) => self.phase = Phase::AfterMotif(a, o, token - MOTIF_BASE),
            Phase::AfterMotif(a, o, m) => {
                let b = (token - ATOM_BASE) as u16;
                let (parent, _) = *self.stack.last().expect("body phases keep a frame");
                let parent_mid = *self.motif_stack.last().expect("motif_stack matches stack");
                let source = parent + u16::from(a);
                let child_mid = m as u16;
                let start = self.push_motif(child_mid, &vocab.motifs[m as usize]);
                if !vocab.junction_fp_bits.is_empty()
                    && let Ok(b_u8) = u8::try_from(b)
                    && let Some(jbits) = vocab.junction_fp_bits.get(&(parent_mid, a, o, child_mid, b_u8))
                {
                    self.mark_fp_bits(jbits);
                }
                let target = start + b;
                self.bonds.push((source, target, o));
                self.free[usize::from(source)] -= o;
                self.free[usize::from(target)] -= o;
                self.free_sum -= 2 * u32::from(o);
                self.open_free -= 2 * u32::from(o);
                self.phase = Phase::Body;
                self.mark_frozen_wl_bits(vocab, false);
            }
            Phase::Done => unreachable!("nothing is allowed after the end"),
        }
        Ok(())
    }

    /// Run a whole sequence from the initial state. `Ok(machine)` when every
    /// token was allowed and the sequence is complete, otherwise the index of
    /// the first rejected token (the sequence length if it stopped early).
    pub fn run(
        vocab: &MotifVocab,
        budget: Option<&Formula>,
        tokens: &[u32],
    ) -> std::result::Result<Self, usize> {
        let mut machine = Self::new();
        for (i, &token) in tokens.iter().enumerate() {
            if machine.apply(vocab, budget, token).is_err() {
                return Err(i);
            }
        }
        if machine.done() {
            Ok(machine)
        } else {
            Err(tokens.len())
        }
    }
}

/// The text formats of the Lean reference executable (`lean/MotifDecoder`,
/// `motifcheck`), so this machine can be run on the same files and its output
/// compared line by line.
pub mod text {
    use super::*;

    /// A token id no phase allows: what an unreadable word becomes.
    pub const REJECTED: u32 = u32::MAX;

    /// A vocabulary file: `N`, then per motif
    /// `n e_0.. f_0.. k i_1 j_1 o_1 ..` (atomic numbers, free valences,
    /// bonds).
    pub fn vocab(text: &str) -> Result<MotifVocab> {
        let bad = |what: &str| Error::config(format!("motif vocab text: {what}"));
        let mut lines = text.lines().filter(|line| !line.trim().is_empty());
        let count: usize = lines
            .next()
            .and_then(|line| line.trim().parse().ok())
            .ok_or_else(|| bad("missing motif count"))?;
        let mut parts = Vec::with_capacity(count);
        for line in lines.by_ref().take(count) {
            let numbers: Vec<u8> = line
                .split_whitespace()
                .map(|w| w.parse().map_err(|_| bad("a word is not a small number")))
                .collect::<Result<_>>()?;
            let n = usize::from(*numbers.first().ok_or_else(|| bad("empty motif line"))?);
            let k = usize::from(*numbers.get(1 + 2 * n).ok_or_else(|| bad("short motif line"))?);
            if numbers.len() != 2 + 2 * n + 3 * k {
                return Err(bad("a motif line has the wrong length"));
            }
            parts.push((
                numbers[1..1 + n].to_vec(),
                numbers[1 + n..1 + 2 * n].to_vec(),
                numbers[2 + 2 * n..].chunks(3).map(|b| (b[0], b[1], b[2])).collect(),
            ));
        }
        if parts.len() != count || lines.next().is_some() {
            return Err(bad("the number of motif lines is not the count"));
        }
        MotifVocab::from_parts(parts)
    }

    /// One word of a sequence line: `M<id>`, `A<index>`, `B<order>` or `E`.
    /// Anything else, and any number outside the id space, is [`REJECTED`].
    pub fn token(word: &str) -> u32 {
        let number = |text: &str| text.parse::<u32>().ok();
        match word.split_at_checked(1) {
            Some(("E", "")) => END,
            Some(("M", rest)) => number(rest)
                .and_then(|m| m.checked_add(MOTIF_BASE))
                .unwrap_or(REJECTED),
            Some(("A", rest)) => number(rest)
                .filter(|&a| (a as usize) < MAX_MOTIF_ATOMS)
                .map_or(REJECTED, |a| ATOM_BASE + a),
            Some(("B", rest)) => number(rest)
                .filter(|o| (1..=3).contains(o))
                .map_or(REJECTED, |o| BOND_BASE + o),
            _ => REJECTED,
        }
    }

    /// Vocabulary-aware token parser: also reads `C<back>` when `vocab.hybrid`
    /// is set (`back < MAX_GRAPH_ATOMS`), while rejecting `M<id>` past
    /// `vocab.len()` when hybrid is enabled.
    pub fn token_with(vocab: &MotifVocab, word: &str) -> u32 {
        let number = |text: &str| text.parse::<u32>().ok();
        match word.split_at_checked(1) {
            Some(("C", rest)) if vocab.hybrid => number(rest)
                .filter(|&back| (back as usize) < MAX_GRAPH_ATOMS)
                .map_or(REJECTED, |back| vocab.close_base() + back),
            Some(("M", rest)) if vocab.hybrid => number(rest)
                .filter(|&m| (m as usize) < vocab.len())
                .map_or(REJECTED, |m| MOTIF_BASE + m),
            _ => token(word),
        }
    }

    /// One line of a budgets file: `-` or an empty line for none, else
    /// `H e_1 c_1 ..` (hydrogens, then atomic number and count pairs; the
    /// first entry for an element wins; an element without a count is an
    /// error).
    pub fn budget(line: &str) -> Result<Option<Formula>> {
        if line.trim() == "-" || line.trim().is_empty() {
            return Ok(None);
        }
        let bad = |what: &str| Error::config(format!("motif budget text: {what}"));
        let numbers: Vec<u16> = line
            .split_whitespace()
            .map(|w| w.parse().map_err(|_| bad("a word is not a number")))
            .collect::<Result<_>>()?;
        let (&hydrogens, pairs) = numbers.split_first().ok_or_else(|| bad("empty line"))?;
        if pairs.len() % 2 != 0 {
            return Err(bad("an element without a count"));
        }
        let mut formula = [0u16; 10];
        formula[HYDROGEN] = hydrogens;
        let mut seen = [false; 10];
        for pair in pairs.chunks(2) {
            let e = ELEMENTS
                .iter()
                .position(|&z| u16::from(z) == pair[0])
                .filter(|&e| e != HYDROGEN)
                .ok_or_else(|| bad("an element outside the alphabet"))?;
            if !seen[e] {
                seen[e] = true;
                formula[e] = pair[1];
            }
        }
        Ok(Some(formula))
    }

    /// The executable's output line for one sequence:
    /// `OK <atoms> <bonds> | <elements> | <free> | <bonds>` or
    /// `ERR <index of the first rejected token>`.
    pub fn check(vocab: &MotifVocab, budget: Option<&Formula>, line: &str) -> String {
        let tokens: Vec<u32> = line
            .split_whitespace()
            .map(|w| token_with(vocab, w))
            .collect();
        match MotifMachine::run(vocab, budget, &tokens) {
            Err(index) => format!("ERR {index}"),
            Ok(machine) => {
                let join = |values: Vec<String>| values.join(" ");
                format!(
                    "OK {} {} | {} | {} | {}",
                    machine.elements.len(),
                    machine.bonds.len(),
                    join(machine
                        .elements
                        .iter()
                        .map(|&e| ELEMENTS[usize::from(e)].to_string())
                        .collect()),
                    join(machine.free.iter().map(u8::to_string).collect()),
                    join(machine
                        .bonds
                        .iter()
                        .map(|(i, j, o)| format!("{i} {j} {o}"))
                        .collect()),
                )
            }
        }
    }
}

/// Token ids of the sequence model. The output side (what the decoder may
/// emit) comes first, so a logit row can be cut at [`n_out`](Self::n_out).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    /// Output ids: padding, `END`, bonds, atoms, motifs.
    pub n_out: u32,
    /// Start of a prefix.
    pub bos: u32,
    /// End of a prefix: the root motif is predicted from here.
    pub sep: u32,
    /// Separator between fingerprint confidence levels.
    pub level: u32,
    /// `count_base + e * (MAX_COUNT + 1) + c` says element `e` of
    /// [`ELEMENTS`] occurs `c` times.
    pub count_base: u32,
    /// `fingerprint_base + bit` is a fingerprint bit.
    pub fingerprint_base: u32,
    /// Size of the whole id space.
    pub vocab_size: u32,
}

impl Layout {
    /// The layout for a vocabulary of `motifs` motifs (pure-motif mode).
    pub fn new(motifs: usize) -> Self {
        Self::new_with(motifs, false)
    }

    /// The layout for a vocabulary of `motifs` motifs, optionally reserving
    /// `MAX_GRAPH_ATOMS` output ids for hybrid ring-closure tokens.
    pub fn new_with(motifs: usize, hybrid: bool) -> Self {
        let n_out =
            MOTIF_BASE + motifs as u32 + if hybrid { MAX_GRAPH_ATOMS as u32 } else { 0 };
        let count_base = n_out + 3;
        let fingerprint_base = count_base + 10 * (u32::from(MAX_COUNT) + 1);
        Self {
            n_out,
            bos: n_out,
            sep: n_out + 1,
            level: n_out + 2,
            count_base,
            fingerprint_base,
            vocab_size: fingerprint_base + 4096,
        }
    }

    /// The layout matching `vocab` (including `vocab.hybrid`).
    pub fn from_vocab(vocab: &MotifVocab) -> Self {
        Self::new_with(vocab.len(), vocab.hybrid)
    }

    /// The conditioning prefix of a query: `BOS`, the formula as one count
    /// token per element, the fingerprint bits in three confidence
    /// levels (probability above 0.5, above 0.25, the rest; each level in bit
    /// order, separated by the level token), `SEP`. At most
    /// [`FINGERPRINT_TOKENS`] bits are kept, the most probable first (ties
    /// by lower bit). Counts above [`MAX_COUNT`] are clamped. The result is
    /// at most [`PREFIX_LEN`] ids.
    pub fn prefix(&self, formula: &Formula, fingerprint: &SparseFingerprint) -> Vec<u32> {
        let mut out = Vec::with_capacity(PREFIX_LEN);
        out.push(self.bos);
        for (e, &count) in formula.iter().enumerate() {
            out.push(
                self.count_base
                    + e as u32 * (u32::from(MAX_COUNT) + 1)
                    + u32::from(count.min(MAX_COUNT)),
            );
        }
        let mut kept: Vec<(u16, f32)> = fingerprint.entries.clone();
        kept.sort_by(|x, y| y.1.total_cmp(&x.1).then_with(|| x.0.cmp(&y.0)));
        kept.truncate(FINGERPRINT_TOKENS);
        let level_of = |p: f32| {
            if p > 0.5 {
                0
            } else if p > 0.25 {
                1
            } else {
                2
            }
        };
        for level in 0..3 {
            let mut bits: Vec<u16> = kept
                .iter()
                .filter(|entry| level_of(entry.1) == level)
                .map(|entry| entry.0)
                .collect();
            bits.sort_unstable();
            out.extend(bits.into_iter().map(|bit| self.fingerprint_base + u32::from(bit)));
            if level < 2 {
                out.push(self.level);
            }
        }
        out.push(self.sep);
        out
    }
}

/// What [`beam_search`] returns.
#[derive(Clone, Debug, Default)]
pub struct BeamOutput {
    /// Finished sequences with their log-probability under the masked
    /// distribution, best first.
    pub finished: Vec<(Vec<u32>, f64)>,
    /// Decoder rows stepped.
    pub row_steps: usize,
}

/// One candidate continuation: the best score first, ties by the lower
/// parent row and then the lower token, so a search is deterministic.
#[derive(Clone, Copy, PartialEq)]
struct Candidate {
    score: f64,
    row: usize,
    token: u32,
}

impl Eq for Candidate {}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.row.cmp(&self.row))
            .then_with(|| other.token.cmp(&self.token))
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Beam search over motif sequences with [`MotifMachine::allowed`] as the
/// mask, for one query and one formula.
///
/// `first` holds the logits of the root position (`n_out` values).
/// `advance(parents, tokens)` must continue row `parents[i]` of the decoder
/// with `tokens[i]` and return the next logits, `n_out` per row in that
/// order.
///
/// A hypothesis's score is the sum of its tokens' log-probabilities, each
/// normalised over the tokens the mask allows at that point. Every step
/// takes the continuations of all live hypotheses in score order: one that
/// completes the sequence is recorded, one the budget can no longer complete
/// ([`MotifMachine::dead`]) is skipped, and the first `width` others are
/// kept. Skipped and finished continuations never use up a slot, so a valid
/// completion is not lost to a better-scoring dead end from the same parent.
/// A finished sequence is recorded only if it is reached before the step's
/// `width` live continuations are found; this is a beam, not an exhaustive
/// search, and a completion behind that cut is not returned. A logit of
/// negative infinity is a continuation of probability zero and is never
/// taken; a row with a NaN or positive-infinite allowed logit, or with no
/// finite one, is dropped. The search stops when no hypothesis is live or
/// after `max_tokens` tokens: a sequence of exactly `max_tokens` tokens can
/// be returned, and `advance` is called at most `max_tokens - 1` times.
/// `n_out` must cover every output id of `vocab`.
///
/// Memory: one candidate (24 bytes) per allowed token per live row, so about
/// `width * vocab.len()` candidates in a motif step.
pub fn beam_search<F>(
    vocab: &MotifVocab,
    budget: &Formula,
    n_out: usize,
    first: Vec<f32>,
    width: usize,
    max_tokens: usize,
    mut advance: F,
) -> Result<BeamOutput>
where
    F: FnMut(&[u32], &[u32]) -> Result<Vec<f32>>,
{
    beam_search_with_machines(
        vocab,
        budget,
        n_out,
        first,
        width,
        max_tokens,
        |parents, tokens, _machines| advance(parents, tokens),
    )
}

/// [`beam_search`] passing each kept continuation's [`MotifMachine`] to `advance`
/// so per-step dynamic state tracking can condition on the exact partial graph.
pub fn beam_search_with_machines<F>(
    vocab: &MotifVocab,
    budget: &Formula,
    n_out: usize,
    first: Vec<f32>,
    width: usize,
    max_tokens: usize,
    mut advance: F,
) -> Result<BeamOutput>
where
    F: FnMut(&[u32], &[u32], &[&MotifMachine]) -> Result<Vec<f32>>,
{
    if width == 0 || first.len() != n_out || n_out < vocab.n_out() {
        return Err(Error::config(format!(
            "beam_search: width {width}, {} first logits, {n_out} output ids for {} motifs",
            first.len(),
            vocab.len()
        )));
    }
    let mut logits = first;
    let mut live = vec![(MotifMachine::new(), Vec::<u32>::new(), 0.0f64)];
    let mut out = BeamOutput::default();
    for step in 0..max_tokens {
        let (next, parents, fed) =
            beam_step(vocab, budget, n_out, &live, &logits, width, &mut out.finished)?;
        if next.is_empty() || step + 1 == max_tokens {
            break;
        }
        let machines: Vec<&MotifMachine> = next.iter().map(|(m, _, _)| m).collect();
        logits = advance(&parents, &fed, &machines)?;
        if logits.len() != fed.len() * n_out {
            return Err(Error::shape(format!(
                "beam_search: advance returned {} logits for {} rows of {n_out}",
                logits.len(),
                fed.len()
            )));
        }
        out.row_steps += fed.len();
        live = next;
    }
    out.finished.sort_by(|x, y| y.1.total_cmp(&x.1));
    Ok(out)
}

/// A live hypothesis of a beam: the machine after its tokens, the tokens and
/// their score.
type Live = (MotifMachine, Vec<u32>, f64);

/// One step of [`beam_search`] for one query and formula: from the live
/// hypotheses and their logits (`n_out` per row, row `i` at `i * n_out`; any
/// values after the last live row are not read) to the kept continuations,
/// with the parent row and the token of each. Completed sequences are
/// appended to `finished`.
fn beam_step(
    vocab: &MotifVocab,
    budget: &Formula,
    n_out: usize,
    live: &[Live],
    logits: &[f32],
    width: usize,
    finished: &mut Vec<(Vec<u32>, f64)>,
) -> Result<(Vec<Live>, Vec<u32>, Vec<u32>)> {
    let mut allowed = Vec::new();
    {
        let mut candidates: Vec<Candidate> = Vec::new();
        for (row, (machine, _, score)) in live.iter().enumerate() {
            machine.allowed_tokens(vocab, Some(budget), &mut allowed);
            let scores = &logits[row * n_out..(row + 1) * n_out];
            let top = allowed
                .iter()
                .map(|&t| scores[t as usize])
                .fold(f32::NEG_INFINITY, f32::max);
            let norm = f64::from(top)
                + allowed
                    .iter()
                    .map(|&t| f64::from(scores[t as usize] - top).exp())
                    .sum::<f64>()
                    .ln();
            let unusable = |&t: &u32| {
                let logit = scores[t as usize];
                logit.is_nan() || logit == f32::INFINITY
            };
            if allowed.is_empty() || !norm.is_finite() || allowed.iter().any(unusable) {
                continue;
            }
            candidates.extend(
                allowed
                    .iter()
                    .filter(|&&token| scores[token as usize].is_finite())
                    .map(|&token| Candidate {
                        score: score + f64::from(scores[token as usize]) - norm,
                        row,
                        token,
                    }),
            );
        }
        let mut heap = std::collections::BinaryHeap::from(candidates);
        let mut next = Vec::with_capacity(width);
        let mut parents: Vec<u32> = Vec::with_capacity(width);
        let mut fed: Vec<u32> = Vec::with_capacity(width);
        while next.len() < width {
            let Some(candidate) = heap.pop() else { break };
            if !candidate.score.is_finite() {
                continue;
            }
            let (machine, tokens, _) = &live[candidate.row];
            let mut machine = machine.clone();
            machine.apply(vocab, Some(budget), candidate.token)?;
            if machine.dead_with(vocab, budget) {
                continue;
            }
            let mut tokens = tokens.clone();
            tokens.push(candidate.token);
            if machine.done() {
                finished.push((tokens, candidate.score));
                continue;
            }
            next.push((machine, tokens, candidate.score));
            parents.push(candidate.row as u32);
            fed.push(candidate.token);
        }
        Ok((next, parents, fed))
    }
}

/// One search of [`beam_search_groups`]: what [`beam_search`] takes per call.
#[derive(Clone, Copy, Debug)]
pub struct BeamGroup<'a> {
    /// The formula the sequence must spend.
    pub budget: &'a Formula,
    /// Live hypotheses kept per step.
    pub width: usize,
    /// Longest sequence returned.
    pub max_tokens: usize,
}

/// [`beam_search`] for several queries or formulas at once, with one decoder
/// call per step for all of them. Result `g` is what `beam_search` returns for
/// `groups[g]` alone, given the same logits.
///
/// The decoder's rows are laid out in blocks of equal size: row `r` of the
/// group at block `b` is decoder row `b * rows_per_group + r`. `first` holds
/// the root logits, one row of `n_out` per block; the first `groups.len()`
/// blocks are the groups, and the caller may add blocks after them to round
/// its rows (their logits are not read). `advance(from, rows_per_group,
/// parents, tokens)` continues the search with a new layout of `from.len()`
/// blocks: block `i` reads the conditioning that block `from[i]` of the
/// previous layout read, and row `i` continues row `parents[i]` of the
/// previous layout (always a row of block `from[i / rows_per_group]`) with
/// `tokens[i]`. It returns `n_out` logits per row of the new layout.
///
/// Rows are padded, never the search: `rows_per_group` is the largest number
/// of live hypotheses of any group, rounded up to a power of two below
/// `pad_rows` and to a multiple of `pad_rows` from there on, and the number
/// of blocks is rounded up so that the rows of a step are a multiple of
/// `pad_rows` (which must be a power of two): the decoder sees few shapes. A
/// group with fewer hypotheses fills its block with copies of its last row;
/// a block without a group repeats the last group's, or, where the layout
/// did not have to change, stays in place as the block of a group that has
/// ended. Their logits are not read.
///
/// The host work of a step (masks, normalisation, the cut) is independent per
/// group and runs on up to `threads` threads.
pub fn beam_search_groups<F>(
    vocab: &MotifVocab,
    groups: &[BeamGroup<'_>],
    n_out: usize,
    first: Vec<f32>,
    pad_rows: usize,
    threads: usize,
    mut advance: F,
) -> Result<Vec<BeamOutput>>
where
    F: FnMut(&[u32], usize, &[u32], &[u32]) -> Result<Vec<f32>>,
{
    beam_search_groups_with_machines(
        vocab,
        groups,
        n_out,
        first,
        pad_rows,
        threads,
        |from, per, parents, tokens, _machines| advance(from, per, parents, tokens),
    )
}

/// [`beam_search_groups`] also passing `Option<&MotifMachine>` per padded decoder row.
pub fn beam_search_groups_with_machines<F>(
    vocab: &MotifVocab,
    groups: &[BeamGroup<'_>],
    n_out: usize,
    first: Vec<f32>,
    pad_rows: usize,
    threads: usize,
    mut advance: F,
) -> Result<Vec<BeamOutput>>
where
    F: FnMut(&[u32], usize, &[u32], &[u32], &[Option<&MotifMachine>]) -> Result<Vec<f32>>,
{
    if groups.iter().any(|g| g.width == 0)
        || !first.len().is_multiple_of(n_out)
        || first.len() < groups.len() * n_out
        || n_out < vocab.n_out()
        || !pad_rows.is_power_of_two()
    {
        return Err(Error::config(format!(
            "beam_search_groups: {} groups (none may have width 0), {} first logits, {n_out} output ids for {} motifs, rows padded to {pad_rows} (a power of two)",
            groups.len(),
            first.len(),
            vocab.len()
        )));
    }
    let mut outs = vec![BeamOutput::default(); groups.len()];
    let mut blocks: Vec<Option<usize>> = (0..first.len() / n_out)
        .map(|b| (b < groups.len() && groups[b].max_tokens > 0).then_some(b))
        .collect();
    let mut lives: Vec<Vec<Live>> = blocks
        .iter()
        .map(|block| match block {
            Some(_) => vec![(MotifMachine::new(), Vec::<u32>::new(), 0.0f64)],
            None => Vec::new(),
        })
        .collect();
    let mut per = 1usize;
    let mut logits = first;
    type Stepped = (Vec<Live>, Vec<u32>, Vec<u32>, Vec<(Vec<u32>, f64)>);
    let mut step = 0usize;
    loop {
        let active: Vec<usize> = (0..blocks.len()).filter(|&b| blocks[b].is_some()).collect();
        if active.is_empty() {
            break;
        }
        let work = |b: usize| -> Result<Stepped> {
            let group = &groups[blocks[b].expect("an active block has a group")];
            let mut finished = Vec::new();
            let (next, parents, fed) = beam_step(
                vocab,
                group.budget,
                n_out,
                &lives[b],
                &logits[b * per * n_out..(b + 1) * per * n_out],
                group.width,
                &mut finished,
            )?;
            Ok((next, parents, fed, finished))
        };
        let workers = threads.min(active.len());
        let stepped: Vec<Result<Stepped>> = if workers <= 1 {
            active.iter().map(|&b| work(b)).collect()
        } else {
            let cursor = std::sync::atomic::AtomicUsize::new(0);
            let mut done: Vec<(usize, Result<Stepped>)> = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..workers)
                    .map(|_| {
                        scope.spawn(|| {
                            let mut mine = Vec::new();
                            loop {
                                let i = cursor.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if i >= active.len() {
                                    break;
                                }
                                mine.push((i, work(active[i])));
                            }
                            mine
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .flat_map(|handle| handle.join().expect("a beam step thread panicked"))
                    .collect()
            });
            done.sort_by_key(|(i, _)| *i);
            done.into_iter().map(|(_, result)| result).collect()
        };
        let mut going: Vec<(usize, usize, Vec<Live>, Vec<u32>, Vec<u32>)> = Vec::new();
        for (&b, result) in active.iter().zip(stepped) {
            let (next, parents, fed, finished) = result?;
            let g = blocks[b].expect("an active block has a group");
            outs[g].finished.extend(finished);
            if next.is_empty() || step + 1 == groups[g].max_tokens {
                continue;
            }
            outs[g].row_steps += fed.len();
            going.push((b, g, next, parents, fed));
        }
        if going.is_empty() {
            break;
        }
        let widest = going.iter().map(|entry| entry.4.len()).max().unwrap_or(1);
        let per_next = if widest < pad_rows {
            widest.next_power_of_two()
        } else {
            widest.div_ceil(pad_rows) * pad_rows
        };
        let unit = (pad_rows / per_next).max(1);
        let blocks_next = going.len().div_ceil(unit) * unit;
        let in_place = blocks_next == blocks.len();
        let mut from: Vec<u32> = Vec::with_capacity(blocks_next);
        let mut parents_all: Vec<u32> = Vec::with_capacity(blocks_next * per_next);
        let mut tokens_all: Vec<u32> = Vec::with_capacity(blocks_next * per_next);
        let mut next_blocks: Vec<Option<usize>> = Vec::with_capacity(blocks_next);
        let mut next_lives: Vec<Vec<Live>> = Vec::with_capacity(blocks_next);
        type Going = (usize, usize, Vec<Live>, Vec<u32>, Vec<u32>);
        let fill = |from: &mut Vec<u32>, parents_all: &mut Vec<u32>, tokens_all: &mut Vec<u32>, entry: &Going| {
            let (b, _, _, parents, fed) = entry;
            from.push(*b as u32);
            for r in 0..per_next {
                let i = r.min(fed.len() - 1);
                parents_all.push((b * per + parents[i] as usize) as u32);
                tokens_all.push(fed[i]);
            }
        };
        if in_place {
            let mut entries = going.into_iter().peekable();
            for b in 0..blocks_next {
                if entries.peek().is_some_and(|entry| entry.0 == b) {
                    let entry = entries.next().expect("peeked");
                    fill(&mut from, &mut parents_all, &mut tokens_all, &entry);
                    next_blocks.push(Some(entry.1));
                    next_lives.push(entry.2);
                } else {
                    from.push(b as u32);
                    parents_all.extend(std::iter::repeat_n((b * per) as u32, per_next));
                    tokens_all.extend(std::iter::repeat_n(0u32, per_next));
                    next_blocks.push(None);
                    next_lives.push(Vec::new());
                }
            }
        } else {
            let count = going.len();
            for i in 0..blocks_next {
                fill(&mut from, &mut parents_all, &mut tokens_all, &going[i.min(count - 1)]);
            }
            for (i, entry) in going.into_iter().enumerate() {
                debug_assert!(i < blocks_next);
                next_blocks.push(Some(entry.1));
                next_lives.push(entry.2);
            }
            next_blocks.resize(blocks_next, None);
            next_lives.resize_with(blocks_next, Vec::new);
        }
        let mut machines_all: Vec<Option<&MotifMachine>> = Vec::with_capacity(blocks_next * per_next);
        for b_idx in 0..blocks_next {
            let live_blk = &next_lives[b_idx];
            if live_blk.is_empty() {
                machines_all.extend(std::iter::repeat_n(None, per_next));
            } else {
                for r in 0..per_next {
                    let i = r.min(live_blk.len() - 1);
                    machines_all.push(Some(&live_blk[i].0));
                }
            }
        }
        logits = advance(&from, per_next, &parents_all, &tokens_all, &machines_all)?;
        if logits.len() != tokens_all.len() * n_out {
            return Err(Error::shape(format!(
                "beam_search_groups: advance returned {} logits for {} rows of {n_out}",
                logits.len(),
                tokens_all.len()
            )));
        }
        blocks = next_blocks;
        lives = next_lives;
        per = per_next;
        step += 1;
    }
    for out in &mut outs {
        out.finished.sort_by(|x, y| y.1.total_cmp(&x.1));
    }
    Ok(outs)
}

/// Configuration for one query/formula in [`beam_search_groups_guided`].
#[derive(Clone, Copy, Debug)]
pub struct GuidedBeamGroup<'a> {
    /// Target molecular formula budget.
    pub budget: &'a Formula,
    /// Total live trajectories kept per step across all subgroups.
    pub width: usize,
    /// Maximum sequence length.
    pub max_tokens: usize,
    /// Number of distinct root-motif subgroups protected from fan-out collapse (`0` = single global heap).
    pub diverse_groups: usize,
    /// Minimum per-root survival floor for the top `diverse_groups` root motifs (`0` = legacy equal
    /// quota `ceil(width / n_grp)`; `> 0` = Floor-Protected Global-Overflow `FPGO`, launching up to
    /// `width` distinct roots at step 0, reserving `diverse_floor` slots per protected root `fam < G`,
    /// and allocating all remaining `width - used` slots globally from `overflow`).
    pub diverse_floor: usize,
    /// Optional per-bit potential weights (already scaled by `fp_guide_alpha`) for telescoping motif guidance.
    pub fp_weights: Option<&'a [f32]>,
    /// Optional verified macro-prefixes for Round-2 prefix-resampling SMC (`Pilot-SMC`).
    pub prefixes: &'a [Vec<u32>],
    /// Optional Gumbel-Top-k stochastic perturbation temperature (`0.0` = deterministic).
    pub gumbel_temp: f64,
    /// Deterministic per-query RNG seed for Gumbel perturbations.
    pub seed: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
struct ParticleId {
    /// Index into `group.prefixes` when launched from a Round-1 prefix, or `None` for unprefixed search.
    pref_idx: Option<u16>,
    /// Protected family / root-group identifier (`0..`).
    fam: u16,
    /// Independent SMC sub-particle identifier within `fam` (`0..`).
    sub: u16,
}

type LiveGuided = (MotifMachine, Vec<u32>, f64, f64, ParticleId);

#[derive(Clone, Copy)]
struct GuidedCand {
    rank_score: f64,
    guided_score: f64,
    raw_log_prob: f64,
    row: usize,
    token: u32,
    pid: ParticleId,
}

impl PartialEq for GuidedCand {
    fn eq(&self, other: &Self) -> bool {
        self.rank_score.to_bits() == other.rank_score.to_bits()
            && self.row == other.row
            && self.token == other.token
            && self.pid == other.pid
    }
}

impl Eq for GuidedCand {}

impl PartialOrd for GuidedCand {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for GuidedCand {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.rank_score
            .total_cmp(&other.rank_score)
            .then_with(|| other.row.cmp(&self.row))
            .then_with(|| other.token.cmp(&self.token))
    }
}

#[inline]
fn gumbel_noise(seed: u64, step: usize, row: usize, token: u32) -> f64 {
    let mut z = seed
        ^ (step as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (row as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ u64::from(token).wrapping_mul(0x94D0_49BB_1331_11EB);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let u = ((z >> 11) as f64 + 0.5) / ((1u64 << 53) as f64);
    -(-u.clamp(1e-15, 1.0 - 1e-15).ln()).ln()
}

fn mark_fp_bits(words: &mut Vec<u64>, bits: &[u16]) {
    for &bit in bits {
        let idx = usize::from(bit);
        let word = idx >> 6;
        if word >= words.len() {
            words.resize(SATISFIED_FP_WORDS.max(word + 1), 0);
        }
        words[word] |= 1u64 << (idx & 63);
    }
}

#[inline]
fn sum_newly_satisfied_fp_weights(
    old_sat: &[u64],
    new_sat: &[u64],
    weights: &[f32],
) -> f64 {
    let mut sum = 0.0f64;
    for (w_idx, &new_word) in new_sat.iter().enumerate() {
        let old_word = old_sat.get(w_idx).copied().unwrap_or(0);
        let mut diff = new_word & !old_word;
        while diff != 0 {
            let tz = diff.trailing_zeros() as usize;
            let b = (w_idx << 6) + tz;
            if b < weights.len() {
                sum += f64::from(weights[b]);
            }
            diff &= diff - 1;
        }
    }
    sum
}

#[inline]
fn motif_potential_delta(
    vocab: &MotifVocab,
    machine: &MotifMachine,
    budget: Option<&Formula>,
    token: u32,
    fp_weights: Option<&[f32]>,
) -> f64 {
    let Some(weights) = fp_weights else {
        return 0.0;
    };
    if !vocab.wl_ball_fp_bits.is_empty() {
        let triggers_wl = match machine.phase {
            Phase::Start | Phase::AfterMotif(..) => true,
            Phase::AfterBond(..) => true,
            Phase::Body => token == END && machine.stack.len() == 1,
            Phase::AfterAtom(_) | Phase::Done => false,
        };
        if !triggers_wl {
            return 0.0;
        }
        // Pure motif lookahead step (`AfterBond -> AfterMotif` before child atom `b` is chosen):
        // `MotifMachine::apply` only sets `Phase::AfterMotif` without pushing atoms yet, so score
        // `motif.fp_bits` here and let `AfterMotif` score only the remaining newly frozen WL/junction bits
        // (note: `AfterMotif`'s `push_motif` marks `motif.fp_bits`, so to avoid counting `motif.fp_bits`
        // twice across `AfterBond` and `AfterMotif`, when `wl_ball_fp_bits` is active we score ALL newly
        // added motif + junction + frozen-WL bits atomically via exact bitset diff inside `apply`, PLUS
        // pre-score `motif.fp_bits` at `AfterBond` and subtract pre-scored `motif.fp_bits` at `AfterMotif`).
        if matches!(machine.phase, Phase::AfterBond(..))
            && !(vocab.hybrid && token >= vocab.close_base())
        {
            let Some(m_idx) = token
                .checked_sub(MOTIF_BASE)
                .map(|m| m as usize)
                .filter(|&m| m < vocab.len())
            else {
                return 0.0;
            };
            let mut sum = 0.0f64;
            for &bit in &vocab.motifs[m_idx].fp_bits {
                let b = usize::from(bit);
                if b < weights.len() && !machine.is_fp_bit_satisfied(bit) {
                    sum += f64::from(weights[b]);
                }
            }
            return sum;
        }
        let mut next_m = machine.clone();
        if next_m.apply(vocab, budget, token).is_err() {
            return 0.0;
        }
        let mut credited;
        let old_sat = if let Phase::AfterMotif(_, _, m) = machine.phase
            && let Some(motif) = vocab.motifs.get(m as usize)
        {
            // The preceding AfterBond step already credited the motif's bits.
            credited = machine.satisfied_fp.clone();
            mark_fp_bits(&mut credited, &motif.fp_bits);
            &credited
        } else {
            &machine.satisfied_fp
        };
        return sum_newly_satisfied_fp_weights(old_sat, &next_m.satisfied_fp, weights);
    }
    match machine.phase {
        Phase::Start | Phase::AfterBond(..) => {
            let Some(m_idx) = token
                .checked_sub(MOTIF_BASE)
                .map(|m| m as usize)
                .filter(|&m| m < vocab.len())
            else {
                return 0.0;
            };
            let mut sum = 0.0f64;
            for &bit in &vocab.motifs[m_idx].fp_bits {
                let b = usize::from(bit);
                if b < weights.len() && !machine.is_fp_bit_satisfied(bit) {
                    sum += f64::from(weights[b]);
                }
            }
            sum
        }
        Phase::AfterMotif(a, o, m) if !vocab.junction_fp_bits.is_empty() => {
            let Some(b_u8) = token
                .checked_sub(ATOM_BASE)
                .and_then(|x| u8::try_from(x).ok())
            else {
                return 0.0;
            };
            let Some(&parent_mid) = machine.motif_stack.last() else {
                return 0.0;
            };
            let Some(jbits) = vocab
                .junction_fp_bits
                .get(&(parent_mid, a, o, m as u16, b_u8))
            else {
                return 0.0;
            };
            let mut sum = 0.0f64;
            for &bit in jbits {
                let b = usize::from(bit);
                if b < weights.len() && !machine.is_fp_bit_satisfied(bit) {
                    sum += f64::from(weights[b]);
                }
            }
            sum
        }
        _ => 0.0,
    }
}

#[allow(clippy::too_many_arguments)]
fn beam_step_guided(
    vocab: &MotifVocab,
    group: &GuidedBeamGroup<'_>,
    step: usize,
    n_out: usize,
    live: &[LiveGuided],
    logits: &[f32],
    finished: &mut Vec<(Vec<u32>, f64)>,
) -> Result<(Vec<LiveGuided>, Vec<u32>, Vec<u32>)> {
    let budget = group.budget;
    let width = group.width;
    let mut allowed = Vec::new();

    // Step 0 with non-empty Round-1 prefixes: launch one trajectory per valid prefix.
    // If zero prefixes are valid for `budget` (e.g. empty `[]` or incompatible `--hypotheses` formula),
    // falls through cleanly to unprefixed search with `pref_idx: None`.
    if step == 0 && !group.prefixes.is_empty() && !live.is_empty() {
        let (base_mach, _, base_raw, base_guided, _) = &live[0];
        base_mach.allowed_tokens(vocab, Some(budget), &mut allowed);
        let scores = &logits[..n_out];
        let top = allowed
            .iter()
            .map(|&t| scores[t as usize])
            .fold(f32::NEG_INFINITY, f32::max);
        let norm = f64::from(top)
            + allowed
                .iter()
                .map(|&t| f64::from(scores[t as usize] - top).exp())
                .sum::<f64>()
                .ln();
        if !allowed.is_empty() && norm.is_finite() {
            let mut next = Vec::new();
            let mut parents = Vec::new();
            let mut fed = Vec::new();
            let mut seen_det: std::collections::BTreeSet<&[u32]> = std::collections::BTreeSet::new();
            let max_launch = width.min(usize::from(u16::MAX));
            for (p_idx, pref) in group.prefixes.iter().enumerate() {
                if next.len() >= max_launch || p_idx >= usize::from(u16::MAX) {
                    break;
                }
                let Some(&tok) = pref.first() else {
                    continue;
                };
                if group.gumbel_temp == 0.0 && !seen_det.insert(pref.as_slice()) {
                    continue;
                }
                if !allowed.contains(&tok) || !scores[tok as usize].is_finite() {
                    continue;
                }
                let mut m = base_mach.clone();
                let delta_psi = motif_potential_delta(vocab, &m, Some(budget), tok, group.fp_weights);
                m.apply(vocab, Some(budget), tok)?;
                if m.dead_with(vocab, budget) {
                    continue;
                }
                let step_lp = f64::from(scores[tok as usize]) - norm;
                let raw_lp = base_raw + step_lp;
                let guided_sc = base_guided + step_lp + delta_psi;
                if m.done() {
                    finished.push((vec![tok], raw_lp));
                } else {
                    let pid = ParticleId {
                        pref_idx: Some(p_idx as u16),
                        fam: next.len() as u16,
                        sub: 0,
                    };
                    next.push((m, vec![tok], raw_lp, guided_sc, pid));
                    parents.push(0u32);
                    fed.push(tok);
                }
            }
            if !next.is_empty() || !finished.is_empty() {
                return Ok((next, parents, fed));
            }
        }
    }

    let mut per_group_heaps: std::collections::BTreeMap<ParticleId, std::collections::BinaryHeap<GuidedCand>> =
        std::collections::BTreeMap::new();

    for (row, (machine, _, prev_raw, prev_guided, pid)) in live.iter().enumerate() {
        machine.allowed_tokens(vocab, Some(budget), &mut allowed);
        let scores = &logits[row * n_out..(row + 1) * n_out];
        let top = allowed
            .iter()
            .map(|&t| scores[t as usize])
            .fold(f32::NEG_INFINITY, f32::max);
        let norm = f64::from(top)
            + allowed
                .iter()
                .map(|&t| f64::from(scores[t as usize] - top).exp())
                .sum::<f64>()
                .ln();
        let unusable = |&t: &u32| {
            let logit = scores[t as usize];
            logit.is_nan() || logit == f32::INFINITY
        };
        if allowed.is_empty() || !norm.is_finite() || allowed.iter().any(unusable) {
            continue;
        }
        let forced_tok = pid
            .pref_idx
            .and_then(|pi| group.prefixes.get(usize::from(pi)))
            .and_then(|pref| pref.get(step).copied());
        let mut local_pushed = false;
        let heap = per_group_heaps.entry(*pid).or_default();
        for &token in &allowed {
            if let Some(req) = forced_tok
                && token != req
            {
                continue;
            }
            let raw_l = scores[token as usize];
            if !raw_l.is_finite() {
                continue;
            }
            let step_lp = f64::from(raw_l) - norm;
            let raw_log_prob = prev_raw + step_lp;
            let delta_psi = motif_potential_delta(vocab, machine, Some(budget), token, group.fp_weights);
            let guided_score = prev_guided + step_lp + delta_psi;
            let rank_score = if forced_tok.is_none() && group.gumbel_temp > 0.0 {
                guided_score + group.gumbel_temp * gumbel_noise(group.seed, step, row, token)
            } else {
                guided_score
            };
            heap.push(GuidedCand {
                rank_score,
                guided_score,
                raw_log_prob,
                row,
                token,
                pid: *pid,
            });
            local_pushed = true;
        }
        if !local_pushed && per_group_heaps.get(pid).is_some_and(std::collections::BinaryHeap::is_empty) {
            per_group_heaps.remove(pid);
        }
    }

    let root_pid = ParticleId {
        pref_idx: None,
        fam: 0,
        sub: 0,
    };
    let prefixes_active = per_group_heaps.keys().any(|p| p.pref_idx.is_some());

    // Step 0 without active prefixes and with `diverse_groups > 0`:
    //   - `diverse_floor == 0` (legacy): pick up to `G = diverse_groups.min(width)` distinct root motifs.
    //   - `diverse_floor > 0` (`FPGO`): pick up to `width` distinct root motifs (zero idle rows at step 1!),
    //     assigning `fam = 0..R_0-1` so `fam < G` receive the protected floor and `fam >= G` compete via overflow.
    if step == 0 && !prefixes_active && group.diverse_groups > 0 {
        let cap_roots = if group.diverse_floor > 0 {
            width.min(usize::from(u16::MAX))
        } else {
            group.diverse_groups.min(width).min(usize::from(u16::MAX))
        };
        let mut next = Vec::with_capacity(cap_roots);
        let mut parents = Vec::with_capacity(cap_roots);
        let mut fed = Vec::with_capacity(cap_roots);
        if let Some(mut root_heap) = per_group_heaps.remove(&root_pid) {
            while next.len() < cap_roots {
                let Some(cand) = root_heap.pop() else { break };
                if !cand.guided_score.is_finite() || !cand.raw_log_prob.is_finite() {
                    continue;
                }
                let (machine, tokens, _, _, _) = &live[cand.row];
                let mut m = machine.clone();
                m.apply(vocab, Some(budget), cand.token)?;
                if m.dead_with(vocab, budget) {
                    continue;
                }
                let mut toks = tokens.clone();
                toks.push(cand.token);
                if m.done() {
                    finished.push((toks, cand.raw_log_prob));
                    continue;
                }
                let new_pid = ParticleId {
                    pref_idx: None,
                    fam: next.len() as u16,
                    sub: 0,
                };
                next.push((m, toks, cand.raw_log_prob, cand.guided_score, new_pid));
                parents.push(cand.row as u32);
                fed.push(cand.token);
            }
        }
        return Ok((next, parents, fed));
    }

    let active_pids: Vec<ParticleId> = per_group_heaps.keys().copied().collect();
    if active_pids.is_empty() {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }

    let mut next = Vec::with_capacity(width);
    let mut parents = Vec::with_capacity(width);
    let mut fed = Vec::with_capacity(width);
    let mut overflow = std::collections::BinaryHeap::new();
    let mut reserved_slots = 0usize;
    let mut max_sub_by_fam: std::collections::BTreeMap<u16, u16> = std::collections::BTreeMap::new();
    for p in &active_pids {
        let e = max_sub_by_fam.entry(p.fam).or_insert(0);
        if p.sub > *e {
            *e = p.sub;
        }
    }

    if prefixes_active {
        let mut by_fam: std::collections::BTreeMap<u16, Vec<ParticleId>> = std::collections::BTreeMap::new();
        for &pid in &active_pids {
            by_fam.entry(pid.fam).or_default().push(pid);
        }
        let n_fams = by_fam.len().max(1);
        let pref_base = width / n_fams;
        let pref_rem = width % n_fams;

        for (fam_idx, (fam_p, fam_pids)) in by_fam.into_iter().enumerate() {
            let alloc_p = (pref_base + usize::from(fam_idx < pref_rem)).max(1);
            let in_forced = fam_pids[0]
                .pref_idx
                .and_then(|pi| group.prefixes.get(usize::from(pi)))
                .is_some_and(|pref| step < pref.len());

            if in_forced {
                let pid = fam_pids[0];
                let mut heap = per_group_heaps.remove(&pid).unwrap();
                let mut pushed_forced = false;
                while let Some(cand) = heap.pop() {
                    if !cand.guided_score.is_finite() || !cand.raw_log_prob.is_finite() {
                        continue;
                    }
                    let (machine, tokens, _, _, _) = &live[cand.row];
                    let mut m = machine.clone();
                    m.apply(vocab, Some(budget), cand.token)?;
                    if m.dead_with(vocab, budget) {
                        continue;
                    }
                    let mut toks = tokens.clone();
                    toks.push(cand.token);
                    if m.done() {
                        finished.push((toks, cand.raw_log_prob));
                        continue;
                    }
                    next.push((m, toks, cand.raw_log_prob, cand.guided_score, pid));
                    parents.push(cand.row as u32);
                    fed.push(cand.token);
                    pushed_forced = true;
                    break;
                }
                if pushed_forced {
                    reserved_slots += alloc_p.saturating_sub(1);
                }
            } else {
                let m_sub = fam_pids.len();
                let sub_base = alloc_p / m_sub;
                let sub_rem = alloc_p % m_sub;
                let mut fam_overflow = std::collections::BinaryHeap::new();
                let mut fam_kept = 0usize;

                for (j, pid) in fam_pids.into_iter().enumerate() {
                    let sub_q = (sub_base + usize::from(j < sub_rem)).max(1);
                    let mut heap = per_group_heaps.remove(&pid).unwrap();
                    let mut kept_here = 0usize;
                    while kept_here < sub_q && fam_kept < alloc_p && next.len() < width {
                        let Some(cand) = heap.pop() else { break };
                        if !cand.guided_score.is_finite() || !cand.raw_log_prob.is_finite() {
                            continue;
                        }
                        let (machine, tokens, _, _, _) = &live[cand.row];
                        let parent_phase = machine.phase;
                        let mut m = machine.clone();
                        m.apply(vocab, Some(budget), cand.token)?;
                        if m.dead_with(vocab, budget) {
                            continue;
                        }
                        let mut toks = tokens.clone();
                        toks.push(cand.token);
                        if m.done() {
                            finished.push((toks, cand.raw_log_prob));
                            continue;
                        }
                        // Split into independent SMC sub-particles at motif-placement transitions
                        // (`Start` / `AfterBond`), avoiding premature lock-in on `Phase::Body` atom indices.
                        let assigned_pid = if group.gumbel_temp > 0.0
                            && kept_here > 0
                            && matches!(parent_phase, Phase::Start | Phase::AfterBond(..))
                        {
                            let entry = max_sub_by_fam.entry(fam_p).or_insert(0);
                            *entry = entry.saturating_add(1);
                            ParticleId {
                                pref_idx: pid.pref_idx,
                                fam: fam_p,
                                sub: *entry,
                            }
                        } else {
                            pid
                        };
                        next.push((m, toks, cand.raw_log_prob, cand.guided_score, assigned_pid));
                        parents.push(cand.row as u32);
                        fed.push(cand.token);
                        kept_here += 1;
                        fam_kept += 1;
                    }
                    while let Some(c) = heap.pop() {
                        fam_overflow.push(c);
                    }
                }
                while fam_kept < alloc_p && next.len() < width {
                    let Some(cand) = fam_overflow.pop() else { break };
                    if !cand.guided_score.is_finite() || !cand.raw_log_prob.is_finite() {
                        continue;
                    }
                    let (machine, tokens, _, _, _) = &live[cand.row];
                    let parent_phase = machine.phase;
                    let mut m = machine.clone();
                    m.apply(vocab, Some(budget), cand.token)?;
                    if m.dead_with(vocab, budget) {
                        continue;
                    }
                    let mut toks = tokens.clone();
                    toks.push(cand.token);
                    if m.done() {
                        finished.push((toks, cand.raw_log_prob));
                        continue;
                    }
                    let assigned_pid = if group.gumbel_temp > 0.0
                        && matches!(parent_phase, Phase::Start | Phase::AfterBond(..))
                    {
                        let entry = max_sub_by_fam.entry(fam_p).or_insert(0);
                        *entry = entry.saturating_add(1);
                        ParticleId {
                            pref_idx: cand.pid.pref_idx,
                            fam: fam_p,
                            sub: *entry,
                        }
                    } else {
                        cand.pid
                    };
                    next.push((m, toks, cand.raw_log_prob, cand.guided_score, assigned_pid));
                    parents.push(cand.row as u32);
                    fed.push(cand.token);
                    fam_kept += 1;
                }
                while let Some(c) = fam_overflow.pop() {
                    overflow.push(c);
                }
            }
        }
    } else if group.diverse_floor > 0 && group.diverse_groups > 0 {
        // Floor-Protected Global-Overflow (`FPGO`, formally verified in `FloorProtectedBeam.lean` & `RootCauseRound2Models.lean`):
        // Pass 1 grants `diverse_floor` survival slot(s) to protected root families `fam < diverse_groups`
        // (and when `vocab.diverse_depth2 > 1`, splits each protected root at `motifs == 1, AfterBond` into up to
        // `diverse_depth2` distinct `(root, first_child)` core-dimer sub-lineages `sub = 0..K-1`, each protected by `diverse_floor`);
        // all remaining continuations across ALL families flow into global `overflow` (Pass 2 below).
        let k_d2 = vocab.diverse_depth2;
        for pid in active_pids {
            let mut heap = per_group_heaps.remove(&pid).unwrap();
            let is_prot = usize::from(pid.fam) < group.diverse_groups
                && (k_d2 <= 1 || usize::from(pid.sub) < k_d2);
            if !is_prot {
                while let Some(c) = heap.pop() {
                    overflow.push(c);
                }
                continue;
            }
            let can_split_d2 = k_d2 > 1
                && pid.sub == 0
                && max_sub_by_fam.get(&pid.fam).copied().unwrap_or(0) == 0;
            if can_split_d2 {
                let mut seen_d2_tokens: Vec<u32> = Vec::with_capacity(k_d2);
                let mut deferred: Vec<GuidedCand> = Vec::new();
                while seen_d2_tokens.len() < k_d2 && next.len() < width {
                    let Some(cand) = heap.pop() else { break };
                    if !cand.guided_score.is_finite() || !cand.raw_log_prob.is_finite() {
                        continue;
                    }
                    let (machine, tokens, _, _, _) = &live[cand.row];
                    let is_d2_edge = machine.motifs == 1 && matches!(machine.phase, Phase::AfterBond(..));
                    if !is_d2_edge {
                        let mut m = machine.clone();
                        m.apply(vocab, Some(budget), cand.token)?;
                        if m.dead_with(vocab, budget) {
                            continue;
                        }
                        let mut toks = tokens.clone();
                        toks.push(cand.token);
                        if m.done() {
                            finished.push((toks, cand.raw_log_prob));
                            continue;
                        }
                        next.push((m, toks, cand.raw_log_prob, cand.guided_score, pid));
                        parents.push(cand.row as u32);
                        fed.push(cand.token);
                        break;
                    }
                    if seen_d2_tokens.contains(&cand.token) {
                        deferred.push(cand);
                        continue;
                    }
                    let mut m = machine.clone();
                    m.apply(vocab, Some(budget), cand.token)?;
                    if m.dead_with(vocab, budget) {
                        continue;
                    }
                    let mut toks = tokens.clone();
                    toks.push(cand.token);
                    if m.done() {
                        finished.push((toks, cand.raw_log_prob));
                        continue;
                    }
                    let sub_id = seen_d2_tokens.len() as u16;
                    seen_d2_tokens.push(cand.token);
                    let new_pid = ParticleId {
                        pref_idx: pid.pref_idx,
                        fam: pid.fam,
                        sub: sub_id,
                    };
                    next.push((m, toks, cand.raw_log_prob, cand.guided_score, new_pid));
                    parents.push(cand.row as u32);
                    fed.push(cand.token);
                }
                for c in deferred {
                    overflow.push(c);
                }
                while let Some(c) = heap.pop() {
                    overflow.push(c);
                }
            } else {
                let quota = group.diverse_floor;
                let mut kept_here = 0usize;
                while kept_here < quota && next.len() < width {
                    let Some(cand) = heap.pop() else { break };
                    if !cand.guided_score.is_finite() || !cand.raw_log_prob.is_finite() {
                        continue;
                    }
                    let (machine, tokens, _, _, _) = &live[cand.row];
                    let mut m = machine.clone();
                    m.apply(vocab, Some(budget), cand.token)?;
                    if m.dead_with(vocab, budget) {
                        continue;
                    }
                    let mut toks = tokens.clone();
                    toks.push(cand.token);
                    if m.done() {
                        finished.push((toks, cand.raw_log_prob));
                        continue;
                    }
                    next.push((m, toks, cand.raw_log_prob, cand.guided_score, pid));
                    parents.push(cand.row as u32);
                    fed.push(cand.token);
                    kept_here += 1;
                }
                while let Some(c) = heap.pop() {
                    overflow.push(c);
                }
            }
        }
    } else {
        let n_grp = active_pids.len();
        let base_quota = width / n_grp;
        let rem_quota = width % n_grp;
        for (idx, pid) in active_pids.into_iter().enumerate() {
            let quota = if n_grp == 1 {
                width
            } else {
                (base_quota + usize::from(idx < rem_quota)).max(1)
            };
            let mut heap = per_group_heaps.remove(&pid).unwrap();
            let mut kept_here = 0usize;
            while kept_here < quota && next.len() < width {
                let Some(cand) = heap.pop() else { break };
                if !cand.guided_score.is_finite() || !cand.raw_log_prob.is_finite() {
                    continue;
                }
                let (machine, tokens, _, _, _) = &live[cand.row];
                let mut m = machine.clone();
                m.apply(vocab, Some(budget), cand.token)?;
                if m.dead_with(vocab, budget) {
                    continue;
                }
                let mut toks = tokens.clone();
                toks.push(cand.token);
                if m.done() {
                    finished.push((toks, cand.raw_log_prob));
                    continue;
                }
                next.push((m, toks, cand.raw_log_prob, cand.guided_score, pid));
                parents.push(cand.row as u32);
                fed.push(cand.token);
                kept_here += 1;
            }
            while let Some(c) = heap.pop() {
                overflow.push(c);
            }
        }
    }

    let effective_width = width.saturating_sub(reserved_slots);
    while next.len() < effective_width {
        let Some(cand) = overflow.pop() else { break };
        if !cand.guided_score.is_finite() || !cand.raw_log_prob.is_finite() {
            continue;
        }
        let (machine, tokens, _, _, _) = &live[cand.row];
        let parent_phase = machine.phase;
        let mut m = machine.clone();
        m.apply(vocab, Some(budget), cand.token)?;
        if m.dead_with(vocab, budget) {
            continue;
        }
        let mut toks = tokens.clone();
        toks.push(cand.token);
        if m.done() {
            finished.push((toks, cand.raw_log_prob));
            continue;
        }
        let assigned_pid = if prefixes_active
            && group.gumbel_temp > 0.0
            && matches!(parent_phase, Phase::Start | Phase::AfterBond(..))
        {
            let entry = max_sub_by_fam.entry(cand.pid.fam).or_insert(0);
            *entry = entry.saturating_add(1);
            ParticleId {
                pref_idx: cand.pid.pref_idx,
                fam: cand.pid.fam,
                sub: *entry,
            }
        } else {
            cand.pid
        };
        next.push((m, toks, cand.raw_log_prob, cand.guided_score, assigned_pid));
        parents.push(cand.row as u32);
        fed.push(cand.token);
    }

    Ok((next, parents, fed))
}

/// Single-query guided/diverse/prefix-resampled search matching [`beam_search_groups_guided`].
pub fn beam_search_guided<F>(
    vocab: &MotifVocab,
    group: &GuidedBeamGroup<'_>,
    n_out: usize,
    first: Vec<f32>,
    mut advance: F,
) -> Result<BeamOutput>
where
    F: FnMut(&[u32], &[u32], &[&MotifMachine]) -> Result<Vec<f32>>,
{
    let outs = beam_search_groups_guided(
        vocab,
        std::slice::from_ref(group),
        n_out,
        first,
        1,
        1,
        |_from, _per, parents, tokens, machines| {
            let m_refs: Vec<&MotifMachine> = machines
                .iter()
                .map(|m| m.expect("single-group search always supplies machines"))
                .collect();
            advance(parents, tokens, &m_refs)
        },
    )?;
    Ok(outs.into_iter().next().unwrap_or_default())
}

/// Multi-query batched guided/diverse/prefix-resampled search on GPU.
pub fn beam_search_groups_guided<F>(
    vocab: &MotifVocab,
    groups: &[GuidedBeamGroup<'_>],
    n_out: usize,
    first: Vec<f32>,
    pad_rows: usize,
    threads: usize,
    mut advance: F,
) -> Result<Vec<BeamOutput>>
where
    F: FnMut(&[u32], usize, &[u32], &[u32], &[Option<&MotifMachine>]) -> Result<Vec<f32>>,
{
    if groups.iter().any(|g| g.width == 0)
        || !first.len().is_multiple_of(n_out)
        || first.len() < groups.len() * n_out
        || n_out < vocab.n_out()
        || !pad_rows.is_power_of_two()
    {
        return Err(Error::config(format!(
            "beam_search_groups_guided: {} groups, {} first logits, {n_out} output ids for {} motifs, pad_rows {pad_rows}",
            groups.len(),
            first.len(),
            vocab.len()
        )));
    }
    let mut outs = vec![BeamOutput::default(); groups.len()];
    let mut blocks: Vec<Option<usize>> = (0..first.len() / n_out)
        .map(|b| (b < groups.len() && groups[b].max_tokens > 0).then_some(b))
        .collect();
    let init_pid = ParticleId {
        pref_idx: None,
        fam: 0,
        sub: 0,
    };
    let mut lives: Vec<Vec<LiveGuided>> = blocks
        .iter()
        .map(|block| match block {
            Some(_) => vec![(MotifMachine::new(), Vec::<u32>::new(), 0.0f64, 0.0f64, init_pid)],
            None => Vec::new(),
        })
        .collect();
    let mut per = 1usize;
    let mut logits = first;
    type SteppedGuided = (Vec<LiveGuided>, Vec<u32>, Vec<u32>, Vec<(Vec<u32>, f64)>);
    let mut step = 0usize;
    loop {
        let active: Vec<usize> = (0..blocks.len()).filter(|&b| blocks[b].is_some()).collect();
        if active.is_empty() {
            break;
        }
        let work = |b: usize| -> Result<SteppedGuided> {
            let group = &groups[blocks[b].expect("an active block has a group")];
            let mut finished = Vec::new();
            let (next, parents, fed) = beam_step_guided(
                vocab,
                group,
                step,
                n_out,
                &lives[b],
                &logits[b * per * n_out..(b + 1) * per * n_out],
                &mut finished,
            )?;
            Ok((next, parents, fed, finished))
        };
        let workers = threads.min(active.len());
        let stepped: Vec<Result<SteppedGuided>> = if workers <= 1 {
            active.iter().map(|&b| work(b)).collect()
        } else {
            let cursor = std::sync::atomic::AtomicUsize::new(0);
            let mut done: Vec<(usize, Result<SteppedGuided>)> = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..workers)
                    .map(|_| {
                        scope.spawn(|| {
                            let mut mine = Vec::new();
                            loop {
                                let i = cursor.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if i >= active.len() {
                                    break;
                                }
                                mine.push((i, work(active[i])));
                            }
                            mine
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .flat_map(|handle| handle.join().expect("a guided beam step thread panicked"))
                    .collect()
            });
            done.sort_by_key(|(i, _)| *i);
            done.into_iter().map(|(_, result)| result).collect()
        };
        let mut going: Vec<(usize, usize, Vec<LiveGuided>, Vec<u32>, Vec<u32>)> = Vec::new();
        for (&b, result) in active.iter().zip(stepped) {
            let (next, parents, fed, finished) = result?;
            let g = blocks[b].expect("an active block has a group");
            outs[g].finished.extend(finished);
            if next.is_empty() || step + 1 == groups[g].max_tokens {
                continue;
            }
            outs[g].row_steps += fed.len();
            going.push((b, g, next, parents, fed));
        }
        if going.is_empty() {
            break;
        }
        let widest = going.iter().map(|entry| entry.4.len()).max().unwrap_or(1);
        let per_next = if widest < pad_rows {
            widest.next_power_of_two()
        } else {
            widest.div_ceil(pad_rows) * pad_rows
        };
        let unit = (pad_rows / per_next).max(1);
        let blocks_next = going.len().div_ceil(unit) * unit;
        let in_place = blocks_next == blocks.len();
        let mut from: Vec<u32> = Vec::with_capacity(blocks_next);
        let mut parents_all: Vec<u32> = Vec::with_capacity(blocks_next * per_next);
        let mut tokens_all: Vec<u32> = Vec::with_capacity(blocks_next * per_next);
        let mut next_blocks: Vec<Option<usize>> = Vec::with_capacity(blocks_next);
        let mut next_lives: Vec<Vec<LiveGuided>> = Vec::with_capacity(blocks_next);
        type GoingGuided = (usize, usize, Vec<LiveGuided>, Vec<u32>, Vec<u32>);
        let fill = |from: &mut Vec<u32>,
                    parents_all: &mut Vec<u32>,
                    tokens_all: &mut Vec<u32>,
                    entry: &GoingGuided| {
            let (b, _, _, parents, fed) = entry;
            from.push(*b as u32);
            for r in 0..per_next {
                let i = r.min(fed.len() - 1);
                parents_all.push((b * per + parents[i] as usize) as u32);
                tokens_all.push(fed[i]);
            }
        };
        if in_place {
            let mut entries = going.into_iter().peekable();
            for b in 0..blocks_next {
                if entries.peek().is_some_and(|entry| entry.0 == b) {
                    let entry = entries.next().expect("peeked");
                    fill(&mut from, &mut parents_all, &mut tokens_all, &entry);
                    next_blocks.push(Some(entry.1));
                    next_lives.push(entry.2);
                } else {
                    from.push(b as u32);
                    parents_all.extend(std::iter::repeat_n((b * per) as u32, per_next));
                    tokens_all.extend(std::iter::repeat_n(0u32, per_next));
                    next_blocks.push(None);
                    next_lives.push(Vec::new());
                }
            }
        } else {
            let count = going.len();
            for i in 0..blocks_next {
                fill(&mut from, &mut parents_all, &mut tokens_all, &going[i.min(count - 1)]);
            }
            for (i, entry) in going.into_iter().enumerate() {
                debug_assert!(i < blocks_next);
                next_blocks.push(Some(entry.1));
                next_lives.push(entry.2);
            }
            next_blocks.resize(blocks_next, None);
            next_lives.resize_with(blocks_next, Vec::new);
        }
        let mut machines_all: Vec<Option<&MotifMachine>> = Vec::with_capacity(blocks_next * per_next);
        for b_idx in 0..blocks_next {
            let live_blk = &next_lives[b_idx];
            if live_blk.is_empty() {
                machines_all.extend(std::iter::repeat_n(None, per_next));
            } else {
                for r in 0..per_next {
                    let i = r.min(live_blk.len() - 1);
                    machines_all.push(Some(&live_blk[i].0));
                }
            }
        }
        logits = advance(&from, per_next, &parents_all, &tokens_all, &machines_all)?;
        if logits.len() != tokens_all.len() * n_out {
            return Err(Error::shape(format!(
                "beam_search_groups_guided: advance returned {} logits for {} rows of {n_out}",
                logits.len(),
                tokens_all.len()
            )));
        }
        blocks = next_blocks;
        lives = next_lives;
        per = per_next;
        step += 1;
    }
    for out in &mut outs {
        out.finished.sort_by(|x, y| y.1.total_cmp(&x.1).then_with(|| x.0.cmp(&y.0)));
        out.finished.dedup_by(|a, b| a.0 == b.0);
    }
    Ok(outs)
}

fn gather_leading<R: Runtime, E: FloatElem>(
    value: &Tensor<R, E>,
    parents: &IdTensor<R>,
    rows: usize,
) -> Result<Tensor<R, E>> {
    let shape = value.shape().clone();
    if shape.rank() == 0 || shape.dim(0) != rows {
        return Err(Error::shape(format!(
            "gather_lm_cache: a buffer of shape {shape} does not start with {rows} rows"
        )));
    }
    let width = shape.num_elements() / rows;
    let gathered = gather_rows(&value.reshape(vec![rows, width])?, parents)?;
    let mut dims = shape.dims().to_vec();
    dims[0] = parents.len();
    gathered.reshape(Shape::new(dims))
}

/// Reorder the rows of a sequence model's decoding cache: row `i` of the
/// result is row `parents[i]` of `cache`. This is the beam step (a kept
/// hypothesis continues from its parent's state). Every layer must be a
/// Mamba layer; the result is detached. A parent at or past `rows` is
/// [`Error::Shape`].
pub fn gather_lm_cache<R: Runtime, E: FloatElem>(
    cache: &[LayerCache<R, E>],
    parents: &IdTensor<R>,
    rows: usize,
) -> Result<Vec<LayerCache<R, E>>> {
    // One read of the parent ids, so a parent past the rows is an error
    // here instead of an out-of-bounds read inside the gather.
    check_gather_ids(parents, rows)?;
    let take = |value: &Var<R, E>| -> Result<Var<R, E>> {
        Ok(Var::constant(gather_leading(value.tensor(), parents, rows)?))
    };
    let mut out = Vec::with_capacity(cache.len());
    for (l, layer) in cache.iter().enumerate() {
        let mamba = layer.mamba.as_ref().ok_or_else(|| {
            Error::config(format!("gather_lm_cache: layer {l} is not a Mamba layer"))
        })?;
        out.push(LayerCache {
            mamba: Some(MixerCache {
                ssm: SsmState {
                    h: take(&mamba.ssm.h)?,
                    last_u: take(&mamba.ssm.last_u)?,
                    angle: match &mamba.ssm.angle {
                        Some(angle) => Some(take(angle)?),
                        None => None,
                    },
                },
                conv: match &mamba.conv {
                    Some(conv) => Some(take(conv)?),
                    None => None,
                },
            }),
            attention: AttentionCache::default(),
        });
    }
    Ok(out)
}
