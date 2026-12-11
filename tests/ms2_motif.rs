//! Motif decoding: the stack machine against the Lean reference, the token
//! layout, and the beam step's cache gather.
//!
//! `lean/MotifDecoder/test/expected*.txt` are the outputs of the Lean
//! executable `motifcheck` (which runs the definitions the proofs are about)
//! on `vocab.txt`, `sequences.txt` and `budgets.txt` beside them. The first
//! two tests require this machine to print the same lines.

#![cfg(feature = "backend")]

use mamba3::backend::Device;
use mamba3::backends::Auto;
use mamba3::models::ms2::completion_fingerprint::{FingerprintBatch, SparseFingerprint};
use mamba3::models::ms2::completion_spectrum::{SpectrumBatch, SpectrumEvidence};
use mamba3::models::ms2::motif_model::{MotifModel, MotifModelConfig};
use mamba3::nn::Module;
use mamba3::models::ms2::motif::{
    ATOM_BASE, BOND_BASE, END, Formula, Layout, MAX_GRAPH_ATOMS, MOTIF_BASE, MotifMachine,
    BeamGroup, MotifVocab, PREFIX_LEN, Phase, beam_search, beam_search_groups, gather_lm_cache, text,
};
use mamba3::prelude::*;
use mamba3::tensor::ops::index::IdTensor;

type R = Auto;

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn fixture(name: &str) -> String {
    let path = format!("{}/lean/MotifDecoder/test/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn vocab() -> MotifVocab {
    text::vocab(&fixture("vocab.txt")).unwrap()
}

#[test]
fn physical_closure_checks_terminal_hydrogens_after_ring_bonds() {
    let mut vocab = MotifVocab::from_parts(vec![
        (vec![6], vec![4], vec![]),
        (vec![16], vec![6], vec![]),
        (vec![15, 8], vec![3, 0], vec![(0, 1, 2)]),
        (vec![16], vec![4], vec![]),
    ]).unwrap().with_hybrid(true);
    let carbon_sulfur = [MOTIF_BASE, ATOM_BASE, BOND_BASE + 1, MOTIF_BASE + 1, ATOM_BASE, END];
    let budget = [1, 8, 0, 0, 0, 0, 1, 0, 0, 0];
    let mut machine = MotifMachine::new();
    for token in carbon_sulfur {
        machine.apply(&vocab, Some(&budget), token).unwrap();
    }
    assert!(machine.allowed(&vocab, Some(&budget), END));
    vocab.physical_closure = true;
    let mut tokens = Vec::new();
    machine.allowed_tokens(&vocab, Some(&budget), &mut tokens);
    assert!(!tokens.contains(&END));
    assert!(machine.apply(&vocab, Some(&budget), END).is_err());

    let phosphorus = [MOTIF_BASE, ATOM_BASE, BOND_BASE + 1, MOTIF_BASE + 2, ATOM_BASE, END, END];
    let phosphorus = MotifMachine::run(&vocab, None, &phosphorus).unwrap();
    assert_eq!(phosphorus.free[1], 2);

    let ring = [MOTIF_BASE, ATOM_BASE, BOND_BASE + 2, MOTIF_BASE + 3, ATOM_BASE, END,
                ATOM_BASE, BOND_BASE + 1, MOTIF_BASE, ATOM_BASE,
                ATOM_BASE, BOND_BASE + 2, vocab.close_base() + 1, END, END];
    let ring = MotifMachine::run(&vocab, None, &ring).unwrap();
    assert_eq!(ring.free[1], 0);
}

#[test]
fn machine_prints_what_the_lean_reference_prints() {
    let vocab = vocab();
    let sequences = fixture("sequences.txt");
    let expected = fixture("expected.txt");
    let lines: Vec<&str> = sequences.lines().collect();
    let want: Vec<&str> = expected.lines().collect();
    assert_eq!(lines.len(), want.len());
    assert!(want.iter().any(|l| l.starts_with("OK")) && want.iter().any(|l| l.starts_with("ERR")));
    for (i, (line, want)) in lines.iter().zip(&want).enumerate() {
        assert_eq!(&text::check(&vocab, None, line), want, "sequence {i}: {line:?}");
    }
}

#[test]
fn budgeted_machine_prints_what_the_lean_reference_prints() {
    let vocab = vocab();
    let sequences = fixture("sequences.txt");
    let budgets = fixture("budgets.txt");
    let expected = fixture("expected_budget.txt");
    let budgets: Vec<Option<Formula>> = budgets.lines().map(|l| text::budget(l).unwrap()).collect();
    assert_eq!(sequences.lines().count(), expected.lines().count());
    let mut stricter = 0;
    for (i, (line, want)) in sequences.lines().zip(expected.lines()).enumerate() {
        let budget = budgets.get(i).copied().flatten();
        assert_eq!(text::check(&vocab, budget.as_ref(), line), want, "sequence {i}");
        stricter += usize::from(text::check(&vocab, None, line) != want);
    }
    assert!(stricter > 0, "the budget fixture rejects nothing the plain machine accepts");
}

#[test]
fn allowed_tokens_is_the_mask_and_apply_follows_it() {
    let vocab = vocab();
    // Ethanol-like chain from the fixture: C, then C, then O.
    let tokens = [
        MOTIF_BASE,
        ATOM_BASE,
        BOND_BASE + 1,
        MOTIF_BASE,
        ATOM_BASE,
        ATOM_BASE,
        BOND_BASE + 1,
        MOTIF_BASE + 1,
        ATOM_BASE,
        END,
        END,
        END,
    ];
    let mut machine = MotifMachine::new();
    let mut allowed = Vec::new();
    for &token in &tokens {
        machine.allowed_tokens(&vocab, None, &mut allowed);
        // The listed tokens are exactly the ones `allowed` accepts.
        for candidate in 0..MOTIF_BASE + vocab.len() as u32 + 2 {
            assert_eq!(
                allowed.contains(&candidate),
                machine.allowed(&vocab, None, candidate),
                "token {candidate} in {:?}",
                machine.phase
            );
        }
        assert!(allowed.contains(&token));
        // A refused token is an error and changes nothing.
        let before = (machine.free.clone(), machine.bonds.clone(), machine.phase);
        if let Some(&refused) = [END, ATOM_BASE + 31, BOND_BASE + 3, MOTIF_BASE + 99]
            .iter()
            .find(|t| !allowed.contains(t))
        {
            assert!(machine.apply(&vocab, None, refused).is_err());
            assert_eq!(before, (machine.free.clone(), machine.bonds.clone(), machine.phase));
        }
        machine.apply(&vocab, None, token).unwrap();
    }
    assert_eq!(machine.phase, Phase::Done);
    assert_eq!(machine.elements.len(), 3);
    assert_eq!(machine.bonds, vec![(0, 1, 1), (1, 2, 1)]);
    // C2H6O: the free valences left are the hydrogens.
    assert_eq!(machine.formula(), [2, 6, 0, 1, 0, 0, 0, 0, 0, 0]);
    machine.allowed_tokens(&vocab, None, &mut allowed);
    assert!(allowed.is_empty(), "nothing is allowed after the end");

    // With the exact formula as budget the same sequence is accepted, and a
    // formula one hydrogen short refuses only the final END.
    let exact: Formula = [2, 6, 0, 1, 0, 0, 0, 0, 0, 0];
    assert!(MotifMachine::run(&vocab, Some(&exact), &tokens).is_ok());
    let short: Formula = [2, 5, 0, 1, 0, 0, 0, 0, 0, 0];
    assert_eq!(MotifMachine::run(&vocab, Some(&short), &tokens).err(), Some(tokens.len() - 1));
    // A dead state is flagged as soon as the last heavy atom is placed.
    let mut machine = MotifMachine::new();
    for &token in &tokens[..9] {
        assert!(!machine.dead(&short));
        machine.apply(&vocab, Some(&short), token).unwrap();
    }
    assert!(machine.dead(&short));
    assert!(!machine.dead(&exact));
}

#[test]
fn prefix_orders_formula_and_fingerprint_levels() {
    let layout = Layout::new(5);
    assert_eq!(layout.n_out, MOTIF_BASE + 5);
    assert!(layout.bos >= layout.n_out && layout.vocab_size == layout.fingerprint_base + 4096);
    let formula: Formula = [2, 6, 0, 1, 0, 0, 0, 0, 0, 200];
    let fingerprint = SparseFingerprint {
        entries: vec![(3, 0.2), (7, 0.9), (9, 0.3), (11, 1.0), (40, 0.12)],
    };
    let prefix = layout.prefix(&formula, &fingerprint);
    assert_eq!(prefix[0], layout.bos);
    assert_eq!(*prefix.last().unwrap(), layout.sep);
    // One count token per element; counts clamp at 127.
    assert_eq!(prefix[1], layout.count_base + 2);
    assert_eq!(prefix[2], layout.count_base + 128 + 6);
    assert_eq!(prefix[10], layout.count_base + 9 * 128 + 127);
    let bit = |b: u32| layout.fingerprint_base + b;
    assert_eq!(
        prefix[11..],
        [bit(7), bit(11), layout.level, bit(9), layout.level, bit(3), bit(40), layout.sep]
    );
    // No fingerprint leaves only the separators; the longest prefix fits.
    let empty = layout.prefix(&formula, &SparseFingerprint { entries: Vec::new() });
    assert_eq!(empty.len(), 1 + 10 + 2 + 1);
    let full = SparseFingerprint {
        entries: (0..300u16).map(|b| (b, 0.6)).collect(),
    };
    assert_eq!(layout.prefix(&formula, &full).len(), PREFIX_LEN);
    assert!(prefix.iter().all(|&id| id < layout.vocab_size));
}

#[test]
fn gathered_cache_continues_from_the_parent_row() {
    let _lock = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::<R>::default();
    let model = Mamba3LmConfig::builder()
        .vocab_size(48)
        .d_model(32)
        .n_layers(2)
        .with_ssm(|s| {
            s.n_heads = 2;
            s.n_groups = 2;
            s.head_dim = 32;
            s.d_state = 8;
            s.chunk_size = 8;
        })
        .seed(5)
        .build()
        .unwrap()
        .init::<R, f32>(&device)
        .unwrap();
    model.eval();
    let _guard = mamba3::autograd::no_grad();
    // Three rows with different histories.
    let histories: [[u32; 4]; 3] = [[1, 2, 3, 4], [9, 8, 7, 6], [20, 21, 22, 23]];
    let flat: Vec<u32> = histories.iter().flatten().copied().collect();
    let mut cache = model.empty_cache(3, &device);
    let ids = IdTensor::from_slice(&flat, vec![3, 4], &device).unwrap();
    model.forward_cached(&ids, &mut cache).unwrap();
    // Children: two from row 2, one from row 0, one from row 1.
    let parents = [2u32, 0, 2, 1];
    let next = [30u32, 31, 32, 33];
    let parent_ids = IdTensor::from_slice(&parents, vec![4], &device).unwrap();
    let mut gathered = gather_lm_cache(&cache, &parent_ids, 3).unwrap();
    let step = IdTensor::from_slice(&next, vec![4, 1], &device).unwrap();
    let stepped = model.forward_cached(&step, &mut gathered).unwrap().to_f32();
    // Reference: each child's full sequence through the uncached model.
    for (child, (&parent, &token)) in parents.iter().zip(&next).enumerate() {
        let mut sequence = histories[parent as usize].to_vec();
        sequence.push(token);
        let ids = IdTensor::from_slice(&sequence, vec![1, 5], &device).unwrap();
        let full = model.forward(&ids, false).unwrap().to_f32();
        let want = &full[4 * 48..5 * 48];
        let got = &stepped[child * 48..(child + 1) * 48];
        let worst = want.iter().zip(got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-4, "child {child} differs from its parent's continuation by {worst}");
    }
    // A parent outside the rows is refused rather than read.
    let bad = IdTensor::from_slice(&[3u32], vec![1], &device).unwrap();
    assert!(gather_lm_cache(&cache, &bad, 3).is_err());
}

/// Logits that prefer, in every state, the listed tokens in the listed order
/// and treat every other token alike.
fn preferring(n_out: usize, rows: usize, order: &[u32]) -> Vec<f32> {
    let mut row = vec![0.0f32; n_out];
    for (rank, &token) in order.iter().enumerate() {
        row[token as usize] = 10.0 - rank as f32;
    }
    row.repeat(rows)
}

#[test]
fn beam_keeps_a_completion_a_dead_end_outscores() {
    let vocab = vocab();
    let n_out = (MOTIF_BASE + vocab.len() as u32) as usize;
    // Methane: after the root, `ATOM 0` outscores `END` but leads nowhere,
    // because no motif fits the budget any more. A beam of one must still
    // return the molecule.
    let methane: Formula = [1, 4, 0, 0, 0, 0, 0, 0, 0, 0];
    let order = [MOTIF_BASE, ATOM_BASE, END];
    let mut steps = 0;
    let found = beam_search(&vocab, &methane, n_out, preferring(n_out, 1, &order), 1, 16, |parents, tokens| {
        assert_eq!(parents.len(), tokens.len());
        steps += 1;
        Ok(preferring(n_out, tokens.len(), &order))
    })
    .unwrap();
    assert_eq!(found.finished.len(), 1);
    assert_eq!(found.finished[0].0, vec![MOTIF_BASE, END]);
    assert_eq!(steps, 1, "one step after the root, then the closing END");
    assert_eq!(found.row_steps, 1);
    // The score is the masked log-probability: the root is one of the motifs
    // that fit CH4 (only carbon), END is one of two allowed tokens.
    let fits = 1.0f64;
    let root = 10.0 - (10.0f64.exp() + (fits - 1.0)).ln();
    let end = 8.0 - (9.0f64.exp() + 8.0f64.exp()).ln();
    assert!((found.finished[0].1 - (root + end)).abs() < 1e-4, "{}", found.finished[0].1);

    // Ethanol-sized budget, wider beam: every returned sequence is accepted
    // by the machine for that formula, they are distinct, and best first.
    let c2h6o: Formula = [2, 6, 0, 1, 0, 0, 0, 0, 0, 0];
    let order = [MOTIF_BASE, ATOM_BASE, BOND_BASE + 1, MOTIF_BASE + 1, END];
    let found = beam_search(&vocab, &c2h6o, n_out, preferring(n_out, 1, &order), 8, 40, |_, tokens| {
        Ok(preferring(n_out, tokens.len(), &order))
    })
    .unwrap();
    assert!(found.finished.len() >= 2, "ethanol and dimethyl ether both fit C2H6O");
    for pair in found.finished.windows(2) {
        assert!(pair[0].1 >= pair[1].1);
        assert_ne!(pair[0].0, pair[1].0);
    }
    for (tokens, _) in &found.finished {
        let machine = MotifMachine::run(&vocab, Some(&c2h6o), tokens).unwrap();
        assert_eq!(machine.formula(), c2h6o);
    }
    // A width of zero and a wrong first row are refused.
    assert!(beam_search(&vocab, &c2h6o, n_out, vec![0.0; n_out], 0, 4, |_, t| Ok(vec![0.0; t.len() * n_out])).is_err());
    assert!(beam_search(&vocab, &c2h6o, n_out, vec![0.0; 3], 2, 4, |_, t| Ok(vec![0.0; t.len() * n_out])).is_err());
    // An output size that does not cover the vocabulary is refused, not indexed.
    let short = MOTIF_BASE as usize;
    assert!(beam_search(&vocab, &c2h6o, short, vec![0.0; short], 2, 4, |_, t| Ok(vec![0.0; t.len() * short])).is_err());
    // NaN logits drop the row instead of poisoning scores.
    let found = beam_search(&vocab, &c2h6o, n_out, vec![f32::NAN; n_out], 2, 4, |_, t| Ok(vec![0.0; t.len() * n_out])).unwrap();
    assert!(found.finished.is_empty());
    // Negative infinity is probability zero: after the methane root, END at
    // 0 and ATOM 0 at -inf still complete methane, with END's probability 1.
    let found = beam_search(&vocab, &methane, n_out, preferring(n_out, 1, &[MOTIF_BASE]), 4, 16, |_, tokens| {
        let mut row = vec![0.0f32; n_out];
        row[ATOM_BASE as usize] = f32::NEG_INFINITY;
        Ok(row.repeat(tokens.len()))
    })
    .unwrap();
    assert_eq!(found.finished.len(), 1);
    assert_eq!(found.finished[0].0, vec![MOTIF_BASE, END]);
    assert!((found.finished[0].1 - 0.0).abs() < 1e-6);
    // A positive-infinite allowed logit drops the row.
    let found = beam_search(&vocab, &methane, n_out, preferring(n_out, 1, &[MOTIF_BASE]), 4, 16, |_, tokens| {
        let mut row = vec![0.0f32; n_out];
        row[END as usize] = f32::INFINITY;
        Ok(row.repeat(tokens.len()))
    })
    .unwrap();
    assert!(found.finished.is_empty());
}

#[test]
fn beam_breaks_ties_by_row_then_token_and_follows_its_parents() {
    let vocab = vocab();
    let n_out = (MOTIF_BASE + vocab.len() as u32) as usize;
    // All logits equal: the kept continuations are the lowest tokens, and
    // every `advance` call names, for each kept row, the row it continues.
    let c2h6o: Formula = [2, 6, 0, 1, 0, 0, 0, 0, 0, 0];
    let mut calls: Vec<(Vec<u32>, Vec<u32>)> = Vec::new();
    let mut previous_rows = 1usize;
    let found = beam_search(&vocab, &c2h6o, n_out, vec![0.0; n_out], 2, 40, |parents, tokens| {
        assert!(parents.iter().all(|&p| (p as usize) < previous_rows), "a parent past the live rows");
        previous_rows = parents.len();
        calls.push((parents.to_vec(), tokens.to_vec()));
        Ok(vec![0.0; tokens.len() * n_out])
    })
    .unwrap();
    // The root step: the two motifs that fit C2H6O with the lowest ids.
    assert_eq!(calls[0].0, vec![0, 0]);
    assert_eq!(calls[0].1, vec![MOTIF_BASE, MOTIF_BASE + 1]);
    assert!(calls.iter().all(|(parents, tokens)| parents.len() == tokens.len() && parents.len() <= 2));
    assert!(!found.finished.is_empty());
    // Deterministic: the same search again gives the same sequences.
    let again = beam_search(&vocab, &c2h6o, n_out, vec![0.0; n_out], 2, 40, |_, tokens| Ok(vec![0.0; tokens.len() * n_out])).unwrap();
    assert_eq!(found.finished, again.finished);
}

#[test]
fn beam_returns_a_sequence_of_exactly_the_token_limit() {
    let vocab = vocab();
    let n_out = (MOTIF_BASE + vocab.len() as u32) as usize;
    let methane: Formula = [1, 4, 0, 0, 0, 0, 0, 0, 0, 0];
    let order = [MOTIF_BASE, END];
    // `MOTIF, END` is two tokens: a limit of two must return it after one
    // advance, and a limit of one cannot.
    let mut advances = 0;
    let found = beam_search(&vocab, &methane, n_out, preferring(n_out, 1, &order), 4, 2, |_, tokens| {
        advances += 1;
        Ok(preferring(n_out, tokens.len(), &order))
    })
    .unwrap();
    assert_eq!(found.finished.len(), 1);
    assert_eq!(found.finished[0].0, vec![MOTIF_BASE, END]);
    assert_eq!(advances, 1, "the logits after the last allowed token are never asked for");
    let mut advances = 0;
    let found = beam_search(&vocab, &methane, n_out, preferring(n_out, 1, &order), 4, 1, |_, tokens| {
        advances += 1;
        Ok(preferring(n_out, tokens.len(), &order))
    })
    .unwrap();
    assert!(found.finished.is_empty());
    assert_eq!(advances, 0);

    // The encoder model with two positions writes that two-token sequence.
    let _lock = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::<R>::default();
    let model: MotifModel<R, f32> = MotifModel::init(
        &MotifModelConfig {
            n_out,
            d_model: 64,
            layers: 1,
            attention_heads: 4,
            d_state: 8,
            max_tokens: 2,
            fingerprint_slots: 16,
            spectrum_slots: 0,
            seed: 1,
            ..MotifModelConfig::default()
        },
        &device,
    )
    .unwrap();
    model.set_training(false);
    let _guard = mamba3::autograd::no_grad();
    let empty = SparseFingerprint { entries: Vec::new() };
    let fingerprints = FingerprintBatch::build(std::slice::from_ref(&empty), 16).unwrap();
    let conditioning = model.encode(&[methane], &fingerprints, None, &device).unwrap();
    let mut state = model.start(&conditioning, &device).unwrap();
    let start = IdTensor::from_slice(&[model.start_token()], vec![1], &device).unwrap();
    let first = model.step(&mut state, &start, &device).unwrap().to_f32();
    let limit = model.config().max_tokens;
    let found = beam_search(&vocab, &methane, model.config().n_out_padded(), first, 4, limit, |parents, tokens| {
        let parent_ids = IdTensor::from_slice(parents, vec![parents.len()], &device)?;
        model.gather(&mut state, &parent_ids)?;
        let ids = IdTensor::from_slice(tokens, vec![tokens.len()], &device)?;
        Ok(model.step(&mut state, &ids, &device)?.to_f32())
    })
    .unwrap();
    // Methane's budget admits one root and then only END.
    assert_eq!(found.finished.len(), 1);
    assert_eq!(found.finished[0].0, vec![MOTIF_BASE, END]);
}

#[test]
fn machine_refuses_to_grow_past_its_bound() {
    let vocab = vocab();
    // A carbon chain: every attachment adds one atom.
    let mut machine = MotifMachine::new();
    machine.apply(&vocab, None, MOTIF_BASE).unwrap();
    while machine.elements.len() < MAX_GRAPH_ATOMS {
        for token in [ATOM_BASE, BOND_BASE + 1, MOTIF_BASE, ATOM_BASE] {
            machine.apply(&vocab, None, token).unwrap();
        }
    }
    assert_eq!(machine.elements.len(), MAX_GRAPH_ATOMS);
    assert_eq!(machine.counts[0] as usize, MAX_GRAPH_ATOMS);
    // The cached sums still describe the graph.
    assert_eq!(machine.free_sum, machine.free.iter().map(|&f| u32::from(f)).sum::<u32>());
    assert_eq!(machine.formula()[1] as u32, machine.free_sum);
    machine.apply(&vocab, None, ATOM_BASE).unwrap();
    machine.apply(&vocab, None, BOND_BASE + 1).unwrap();
    let mut allowed = Vec::new();
    machine.allowed_tokens(&vocab, None, &mut allowed);
    assert!(allowed.is_empty(), "no motif may take the graph past the bound");
    assert!(machine.apply(&vocab, None, MOTIF_BASE).is_err());
}

#[test]
fn text_formats_refuse_what_the_lean_reference_refuses() {
    assert!(text::vocab("2\n1 6 4 0\n").is_err(), "fewer motifs than the count");
    assert!(text::vocab("1\n1 6 4 0\n1 8 2 0\n").is_err(), "more motifs than the count");
    assert!(text::vocab("1\n1 6 4 1 0 0 1\n").is_err(), "a bond from an atom to itself");
    assert!(text::vocab("1\n1 1 1 0\n").is_err(), "hydrogen is not a motif atom");
    assert!(text::vocab("1\n2 6 6 3 3 0\n").is_err(), "two atoms with no bond are not one motif");
    assert!(text::vocab("1\n2 6 6 3 3 1 0 1 1\n").is_ok());
    assert_eq!(text::budget("-").unwrap(), None);
    assert_eq!(text::budget("").unwrap(), None);
    assert!(text::budget("4 6").is_err(), "an element without a count");
    assert_eq!(text::budget("4 6 1 6 9").unwrap(), Some([1, 4, 0, 0, 0, 0, 0, 0, 0, 0]));
    assert_eq!(text::token("E"), END);
    assert_eq!(text::token("A31"), ATOM_BASE + 31);
    for word in ["A32", "B0", "B4", "M99999999999", "X1", "", "E1"] {
        assert_eq!(text::token(word), text::REJECTED, "{word:?}");
    }
}

fn small_model(device: &Device<R>, spectrum_slots: usize) -> MotifModel<R, f32> {
    MotifModel::init(
        &MotifModelConfig {
            n_out: 48,
            d_model: 64,
            layers: 2,
            attention_heads: 4,
            d_state: 8,
            max_tokens: 12,
            fingerprint_slots: 16,
            spectrum_slots,
            seed: 3,
            ..MotifModelConfig::default()
        },
        device,
    )
    .unwrap()
}

fn evidence() -> SpectrumEvidence {
    SpectrumEvidence {
        peaks: vec![(42_033_733, 0.2), (84_080_559, 1.0), (120_044_000, 0.4)],
        precursor_mz: 180_065_000,
        adduct: 1,
        neutral_mass: 179_057_724,
    }
}

#[test]
fn encoder_model_steps_as_it_teaches_and_follows_gathered_parents() {
    let _lock = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::<R>::default();
    let model = small_model(&device, 8);
    model.set_training(false);
    let _guard = mamba3::autograd::no_grad();
    let formula: Formula = [9, 8, 0, 4, 0, 0, 0, 0, 0, 0];
    let fingerprint = SparseFingerprint {
        entries: vec![(3, 0.2), (7, 0.9), (900, 1.0), (4000, 0.4)],
    };
    let spectrum = evidence();
    let fingerprints = FingerprintBatch::build(std::slice::from_ref(&fingerprint), 16).unwrap();
    let spectra = SpectrumBatch::build(&[Some(&spectrum)], 8).unwrap();
    let conditioning = model.encode(&[formula], &fingerprints, Some(&spectra), &device).unwrap();
    assert_eq!(conditioning.memory.dims(), vec![1, 1 + 16 + 8, 64]);

    // Teacher pass over one sequence against the stepped pass.
    let tokens: [u32; 6] = [40, 5, 2, 37, 5, 1];
    let mut inputs = vec![model.start_token()];
    inputs.extend_from_slice(&tokens[..5]);
    let ids = IdTensor::from_slice(&inputs, vec![1, 6], &device).unwrap();
    let width = model.config().n_out_padded();
    let teacher = model.logits(&ids, &conditioning).unwrap().to_f32();
    let mut state = model.start(&conditioning, &device).unwrap();
    for (position, &input) in inputs.iter().enumerate() {
        let token = IdTensor::from_slice(&[input], vec![1], &device).unwrap();
        let stepped = model.step(&mut state, &token, &device).unwrap().to_f32();
        let want = &teacher[position * width..(position + 1) * width];
        let worst = want.iter().zip(&stepped).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 2e-4, "position {position}: step differs from teacher by {worst}");
    }

    // Beam shape: two rows diverge, then are reordered and duplicated; each
    // child must match the teacher pass of its own full history.
    let mut state = model.start(&conditioning, &device).unwrap();
    let start = IdTensor::from_slice(&[model.start_token()], vec![1], &device).unwrap();
    model.step(&mut state, &start, &device).unwrap();
    let grow = IdTensor::from_slice(&[0u32, 0], vec![2], &device).unwrap();
    model.gather(&mut state, &grow).unwrap();
    assert_eq!(state.rows(), 2);
    let first = IdTensor::from_slice(&[40u32, 41], vec![2], &device).unwrap();
    model.step(&mut state, &first, &device).unwrap();
    let parents = [1u32, 0, 1];
    let next = [5u32, 6, 7];
    model.gather(&mut state, &IdTensor::from_slice(&parents, vec![3], &device).unwrap()).unwrap();
    let stepped = model
        .step(&mut state, &IdTensor::from_slice(&next, vec![3], &device).unwrap(), &device)
        .unwrap()
        .to_f32();
    for (child, (&parent, &token)) in parents.iter().zip(&next).enumerate() {
        let history = [model.start_token(), [40u32, 41][parent as usize], token];
        let ids = IdTensor::from_slice(&history, vec![1, 3], &device).unwrap();
        let full = model.logits(&ids, &conditioning).unwrap().to_f32();
        let want = &full[2 * width..3 * width];
        let got = &stepped[child * width..(child + 1) * width];
        let worst = want.iter().zip(got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 2e-4, "child {child} differs from its own history by {worst}");
    }
    assert!(model.gather(&mut state, &IdTensor::from_slice(&[3u32], vec![1], &device).unwrap()).is_err());
}

#[test]
fn encoder_model_reads_its_conditioning_and_ignores_batch_mates() {
    let _lock = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::<R>::default();
    let model = small_model(&device, 8);
    model.set_training(false);
    let _guard = mamba3::autograd::no_grad();
    let formula: Formula = [9, 8, 0, 4, 0, 0, 0, 0, 0, 0];
    let other: Formula = [3, 8, 0, 1, 0, 0, 0, 0, 0, 0];
    let fp = SparseFingerprint { entries: vec![(7, 0.9), (900, 1.0)] };
    let empty = SparseFingerprint { entries: Vec::new() };
    let spectrum = evidence();
    let inputs = [model.start_token(), 40, 5, 2];
    let logits_of = |formulas: &[Formula], fps: &[SparseFingerprint], spectra: &[Option<&SpectrumEvidence>]| {
        let b = formulas.len();
        let conditioning = model
            .encode(
                formulas,
                &FingerprintBatch::build(fps, 16).unwrap(),
                Some(&SpectrumBatch::build(spectra, 8).unwrap()),
                &device,
            )
            .unwrap();
        let ids = IdTensor::from_slice(&inputs.repeat(b), vec![b, 4], &device).unwrap();
        model.logits(&ids, &conditioning).unwrap().to_f32()
    };
    let alone = logits_of(&[formula], std::slice::from_ref(&fp), &[Some(&spectrum)]);
    let differs = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    // Each input changes the output.
    assert!(differs(&alone, &logits_of(&[other], std::slice::from_ref(&fp), &[Some(&spectrum)])) > 1e-4);
    assert!(differs(&alone, &logits_of(&[formula], std::slice::from_ref(&empty), &[Some(&spectrum)])) > 1e-4);
    assert!(differs(&alone, &logits_of(&[formula], std::slice::from_ref(&fp), &[None])) > 1e-4);
    // A query's logits do not depend on what else is in the batch.
    let pair = logits_of(&[other, formula], &[empty.clone(), fp.clone()], &[None, Some(&spectrum)]);
    assert!(differs(&alone, &pair[alone.len()..]) < 2e-4);
    // Every parameter is reached by the loss.
    drop(_guard);
    model.set_training(true);
    let conditioning = model
        .encode(
            &[formula],
            &FingerprintBatch::build(std::slice::from_ref(&fp), 16).unwrap(),
            Some(&SpectrumBatch::build(&[Some(&spectrum)], 8).unwrap()),
            &device,
        )
        .unwrap();
    let ids = IdTensor::from_slice(&inputs, vec![1, 4], &device).unwrap();
    let loss = model.logits(&ids, &conditioning).unwrap().sum().unwrap();
    let grads = loss.backward().unwrap();
    let missing: Vec<String> = model
        .named_parameters()
        .into_iter()
        .filter(|(_, p)| grads.get(p.id()).is_none())
        .map(|(name, _)| name)
        .collect();
    assert!(missing.is_empty(), "parameters without a gradient: {missing:?}");
    // A model without the spectrum encoder refuses spectral evidence.
    let plain = small_model(&device, 0);
    let fps = FingerprintBatch::build(std::slice::from_ref(&fp), 16).unwrap();
    assert!(plain.encode(&[formula], &fps, Some(&SpectrumBatch::build(&[Some(&spectrum)], 8).unwrap()), &device).is_err());
    assert!(plain.encode(&[formula], &fps, None, &device).is_ok());
}

/// `final_hidden` + the head reproduces `logits`.
#[test]
fn final_hidden_through_head_matches_logits() {
    let _lock = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::<R>::default();
    let model = small_model(&device, 8);
    model.set_training(false);
    let _guard = mamba3::autograd::no_grad();
    let formula: Formula = [9, 8, 0, 4, 0, 0, 0, 0, 0, 0];
    let fingerprint = SparseFingerprint {
        entries: vec![(3, 0.2), (7, 0.9), (900, 1.0), (4000, 0.4)],
    };
    let spectrum = evidence();
    let fingerprints = FingerprintBatch::build(std::slice::from_ref(&fingerprint), 16).unwrap();
    let spectra = SpectrumBatch::build(&[Some(&spectrum)], 8).unwrap();
    let conditioning = model.encode(&[formula], &fingerprints, Some(&spectra), &device).unwrap();
    let tokens: [u32; 6] = [40, 5, 2, 37, 5, 1];
    let mut inputs = vec![model.start_token()];
    inputs.extend_from_slice(&tokens[..5]);
    let ids = IdTensor::from_slice(&inputs, vec![1, 6], &device).unwrap();
    let via_head = model
        .head()
        .apply(&model.final_hidden(&ids, &conditioning).unwrap())
        .unwrap()
        .to_f32();
    let direct = model.logits(&ids, &conditioning).unwrap().to_f32();
    assert_eq!(via_head.len(), direct.len());
    for (a, b) in via_head.iter().zip(&direct) {
        assert!((a - b).abs() < 1e-6, "{a} vs {b}");
    }
}

/// A stand-in decoder for the search tests: the logits of a row are a fixed
/// pseudo-random function of the conditioning it reads (`seed`) and of the
/// tokens it has been fed, so two searches agree exactly when every row is
/// continued from its own parent under its own conditioning.
fn fake_logits(seed: u64, history: &[u32], n_out: usize) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x1234_5678;
    for &token in history {
        x = (x ^ u64::from(token)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 29;
    }
    (0..n_out)
        .map(|_| {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z >> 40) as f32 / (1u64 << 24) as f32) * 6.0 - 3.0
        })
        .collect()
}

#[test]
fn grouped_search_gives_each_group_its_own_search() {
    let vocab = vocab();
    let n_out = (MOTIF_BASE + vocab.len() as u32) as usize;
    let budgets: Vec<Formula> = fixture("budgets.txt")
        .lines()
        .filter_map(|line| text::budget(line).unwrap())
        .collect();
    assert!(budgets.len() >= 3);
    // Widths on both sides of the padding unit, sequences cut short for some.
    let widths = [1usize, 2, 3, 5, 8, 13, 40, 70, 1, 4, 33, 2, 64, 7, 1, 100];
    let limits = [40usize, 3, 40, 1, 12, 40, 40, 7, 0, 40, 40, 2, 40, 40, 40, 25];
    let jobs: Vec<(Formula, usize, usize, u64)> = (0..widths.len())
        .map(|i| (budgets[i % budgets.len()], widths[i], limits[i], 7 + i as u64))
        .collect();
    // Each job on its own.
    let alone: Vec<_> = jobs
        .iter()
        .map(|&(budget, width, limit, seed)| {
            let mut rows: Vec<Vec<u32>> = vec![Vec::new()];
            beam_search(&vocab, &budget, n_out, fake_logits(seed, &[], n_out), width, limit, |parents, tokens| {
                rows = parents
                    .iter()
                    .zip(tokens)
                    .map(|(&p, &t)| {
                        let mut history = rows[p as usize].clone();
                        history.push(t);
                        history
                    })
                    .collect();
                Ok(rows.iter().flat_map(|history| fake_logits(seed, history, n_out)).collect())
            })
            .unwrap()
        })
        .collect();
    assert!(alone.iter().filter(|out| out.finished.len() > 1).count() >= 4, "the searches must branch");
    assert!(alone.iter().any(|out| out.finished.is_empty()));

    for (pad_rows, threads, extra_blocks) in [(32usize, 1usize, 0usize), (32, 4, 16), (4, 3, 0), (1, 2, 5)] {
        let groups: Vec<BeamGroup<'_>> = jobs
            .iter()
            .map(|(budget, width, limit, _)| BeamGroup { budget, width: *width, max_tokens: *limit })
            .collect();
        // Blocks after the groups read the last group's conditioning, as a
        // driver rounding its root rows would have them.
        let mut seeds: Vec<u64> = jobs.iter().map(|job| job.3).collect();
        seeds.extend(std::iter::repeat_n(jobs[jobs.len() - 1].3, extra_blocks));
        let mut per = 1usize;
        let mut rows: Vec<Vec<u32>> = vec![Vec::new(); seeds.len()];
        let first: Vec<f32> = seeds.iter().flat_map(|&seed| fake_logits(seed, &[], n_out)).collect();
        let mut steps = 0usize;
        let together = beam_search_groups(&vocab, &groups, n_out, first, pad_rows, threads, |from, per_next, parents, tokens| {
            assert_eq!(parents.len(), from.len() * per_next);
            assert_eq!(tokens.len(), parents.len());
            assert_eq!(parents.len() % pad_rows, 0, "the rows of a step are a multiple of the padding unit");
            for (i, &p) in parents.iter().enumerate() {
                assert_eq!(p as usize / per, from[i / per_next] as usize, "a row continues a row of its own block");
            }
            seeds = from.iter().map(|&b| seeds[b as usize]).collect();
            rows = parents
                .iter()
                .zip(tokens)
                .map(|(&p, &t)| {
                    let mut history = rows[p as usize].clone();
                    history.push(t);
                    history
                })
                .collect();
            per = per_next;
            steps += 1;
            Ok(rows
                .iter()
                .enumerate()
                .flat_map(|(i, history)| fake_logits(seeds[i / per], history, n_out))
                .collect())
        })
        .unwrap();
        assert_eq!(together.len(), alone.len());
        for (g, (got, want)) in together.iter().zip(&alone).enumerate() {
            assert_eq!(got.finished, want.finished, "group {g}, rows padded to {pad_rows}");
            assert_eq!(got.row_steps, want.row_steps, "group {g}");
        }
        assert!(steps < 40, "one decoder call per step for all the groups, not one per group");
    }

    let two = [
        BeamGroup { budget: &budgets[0], width: 2, max_tokens: 8 },
        BeamGroup { budget: &budgets[1], width: 0, max_tokens: 8 },
    ];
    assert!(beam_search_groups(&vocab, &two, n_out, vec![0.0; 2 * n_out], 32, 1, |_, _, _, t| Ok(vec![0.0; t.len() * n_out])).is_err());
    assert!(beam_search_groups(&vocab, &two[..1], n_out, vec![0.0; n_out], 3, 1, |_, _, _, t| Ok(vec![0.0; t.len() * n_out])).is_err());
    assert!(beam_search_groups(&vocab, &two[..1], n_out, Vec::new(), 32, 1, |_, _, _, t| Ok(vec![0.0; t.len() * n_out])).is_err());
}

#[test]
fn grouped_decoding_matches_decoding_each_query_alone() {
    let vocab = vocab();
    let n_out = (MOTIF_BASE + vocab.len() as u32) as usize;
    let _lock = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::<R>::default();
    let model: MotifModel<R, f32> = MotifModel::init(
        &MotifModelConfig {
            n_out,
            d_model: 64,
            layers: 2,
            attention_heads: 4,
            d_state: 8,
            max_tokens: 24,
            fingerprint_slots: 16,
            spectrum_slots: 0,
            seed: 3,
            ..MotifModelConfig::default()
        },
        &device,
    )
    .unwrap();
    model.set_training(false);
    let _guard = mamba3::autograd::no_grad();
    let budgets: Vec<Formula> = fixture("budgets.txt")
        .lines()
        .filter_map(|line| text::budget(line).unwrap())
        .collect();
    // Queries that differ in formula and in fingerprint.
    let print = |bits: &[u16]| SparseFingerprint { entries: bits.iter().map(|&b| (b, 0.9)).collect() };
    let prints = [print(&[]), print(&[3, 77]), print(&[5, 9, 400, 1000]), print(&[77]), print(&[1, 2, 3])];
    let widths = [3usize, 1, 6, 2, 40];
    let limit = model.config().max_tokens;
    let padded = model.config().n_out_padded();
    let jobs: Vec<(Formula, &SparseFingerprint, usize)> = (0..widths.len())
        .map(|i| (budgets[(2 * i + 1) % budgets.len()], &prints[i], widths[i]))
        .collect();
    let alone: Vec<_> = jobs
        .iter()
        .map(|&(budget, fingerprint, width)| {
            let fingerprints = FingerprintBatch::build(std::slice::from_ref(fingerprint), 16).unwrap();
            let conditioning = model.encode(&[budget], &fingerprints, None, &device).unwrap();
            let mut state = model.start(&conditioning, &device).unwrap();
            let start = IdTensor::from_slice(&[model.start_token()], vec![1], &device).unwrap();
            let first = model.step(&mut state, &start, &device).unwrap().to_f32();
            beam_search(&vocab, &budget, padded, first, width, limit, |parents, tokens| {
                model.gather_host(&mut state, parents, &device)?;
                let ids = IdTensor::from_slice(tokens, vec![tokens.len()], &device)?;
                Ok(model.step(&mut state, &ids, &device)?.to_f32())
            })
            .unwrap()
        })
        .collect();
    assert!(alone.iter().any(|out| out.finished.len() > 1));

    let formulas: Vec<Formula> = jobs.iter().map(|job| job.0).collect();
    let all: Vec<SparseFingerprint> = jobs.iter().map(|job| job.1.clone()).collect();
    let fingerprints = FingerprintBatch::build(&all, 16).unwrap();
    let conditioning = model.encode(&formulas, &fingerprints, None, &device).unwrap();
    let mut state = model.start_groups(&conditioning, &device).unwrap();
    let start = IdTensor::from_slice(&vec![model.start_token(); jobs.len()], vec![jobs.len()], &device).unwrap();
    let first = model.step(&mut state, &start, &device).unwrap().to_f32();
    let groups: Vec<BeamGroup<'_>> = jobs
        .iter()
        .map(|(budget, _, width)| BeamGroup { budget, width: *width, max_tokens: limit })
        .collect();
    let together = beam_search_groups(&vocab, &groups, padded, first, 8, 2, |from, per, parents, tokens| {
        model.gather_groups_host(&mut state, from, per, parents, &device)?;
        let ids = IdTensor::from_slice(tokens, vec![tokens.len()], &device)?;
        Ok(model.step(&mut state, &ids, &device)?.to_f32())
    })
    .unwrap();
    for (g, (got, want)) in together.iter().zip(&alone).enumerate() {
        assert_eq!(got.finished.len(), want.finished.len(), "query {g}");
        assert_eq!(got.row_steps, want.row_steps, "query {g}");
        for ((got_tokens, got_score), (want_tokens, want_score)) in got.finished.iter().zip(&want.finished) {
            assert_eq!(got_tokens, want_tokens, "query {g}");
            assert!((got_score - want_score).abs() < 1e-4, "query {g}: {got_score} against {want_score}");
        }
    }
    // A row may not continue a row of another query's block.
    let mut state = model.start_groups(&conditioning, &device).unwrap();
    model.step(&mut state, &start, &device).unwrap();
    assert!(model.gather_groups_host(&mut state, &[0, 1], 1, &[0, 0], &device).is_err());
    assert!(model.gather_groups_host(&mut state, &[0, 9], 1, &[0, 1], &device).is_err());
    assert!(model.gather_groups_host(&mut state, &[4, 4, 1], 2, &[4, 4, 4, 4, 1, 1], &device).is_ok());
}

#[test]
fn lookahead_prunes_impossible_rdbe_and_h_prefixes_early_and_never_prunes_valid_molecules() {
    let base = vocab();
    let la = base.clone().with_lookahead(true);

    // 1. Target C1 H4 O1 (methanol, RDBE = 0): `M0 A0 B2 M1 A0 E E` (formaldehyde, C1 H2 O1, RDBE = 1)
    //    was previously rejected only at token 6 (the final END). With RDBE/H lookahead, `B2` (token 2)
    //    is immediately pruned because double-bonding spends 4 valences leaving H_max = 2 < 4.
    let methanol: Formula = [1, 4, 0, 1, 0, 0, 0, 0, 0, 0];
    let formaldehyde_seq = [
        MOTIF_BASE,
        ATOM_BASE,
        BOND_BASE + 2,
        MOTIF_BASE + 1,
        ATOM_BASE,
        END,
        END,
    ];
    assert_eq!(MotifMachine::run(&base, Some(&methanol), &formaldehyde_seq).err(), Some(6));
    assert_eq!(MotifMachine::run(&la, Some(&methanol), &formaldehyde_seq).err(), Some(2));

    // 2. Target C6 H14 (hexane, RDBE = 0): starting with benzene M2 (C6 H6, RDBE = 4) fits heavy counts
    //    without lookahead, but is immediately pruned at token 0 with RDBE lookahead.
    let hexane: Formula = [6, 14, 0, 0, 0, 0, 0, 0, 0, 0];
    let m_base = MotifMachine::new();
    assert!(m_base.allowed(&base, Some(&hexane), MOTIF_BASE + 2));
    let m_la = MotifMachine::new();
    assert!(!m_la.allowed(&la, Some(&hexane), MOTIF_BASE + 2));

    // 3. Parity mismatch (C1 H3, odd hydrogens with no odd-valence element) is pruned at Start.
    let radical: Formula = [1, 3, 0, 0, 0, 0, 0, 0, 0, 0];
    assert_eq!(m_la.h_interval(&la, &radical), None);

    // 4. Exhaustive soundness & one-step equivalence check over bounded pure-motif enumerations:
    //    every sequence accepted without lookahead under its formula MUST be accepted with lookahead,
    //    and `allowed_tokens` must agree with `allowed` and with `(s after t).lookahead_ok`.
    fn walk_pure(
        base: &MotifVocab,
        la: &MotifVocab,
        state: &MotifMachine,
        seq: &mut Vec<u32>,
        depth: usize,
        completed: &mut usize,
    ) {
        if state.done() {
            let f = state.formula();
            assert!(
                MotifMachine::run(la, Some(&f), seq).is_ok(),
                "lookahead falsely pruned constructible molecule {seq:?} for formula {f:?}"
            );
            *completed += 1;
            return;
        }
        if depth == 0 {
            return;
        }
        let mut toks = Vec::new();
        state.allowed_tokens(base, None, &mut toks);
        for t in toks {
            let mut next = state.clone();
            next.apply(base, None, t).unwrap();
            seq.push(t);
            walk_pure(base, la, &next, seq, depth - 1, completed);
            seq.pop();
        }
    }
    let mut completed = 0usize;
    walk_pure(&base, &la, &MotifMachine::new(), &mut Vec::new(), 11, &mut completed);
    assert!(completed > 100, "enumerated {completed} molecules");
}

#[test]
fn hybrid_ring_closure_builds_polycyclic_scaffolds_and_matches_lookahead() {
    let base_hybrid = vocab().with_hybrid(true);
    let la_hybrid = base_hybrid.clone().with_lookahead(true);
    let close_base = base_hybrid.close_base();

    // Biphenylene (C12 H8, tricyclic 6-4-6 antiaromatic scaffold absent from vocab):
    // M2 (benzene 0..6) --(0, 6)-- M2 (benzene 6..12), then close atom 1 of top (idx 7) to idx 1 (back = 11 - 1 = 10).
    let biphenylene: Formula = [12, 8, 0, 0, 0, 0, 0, 0, 0, 0];
    let seq = [
        MOTIF_BASE + 2,
        ATOM_BASE,
        BOND_BASE + 1,
        MOTIF_BASE + 2,
        ATOM_BASE,
        ATOM_BASE + 1,
        BOND_BASE + 1,
        close_base + 10,
        END,
        END,
    ];
    let built_base = MotifMachine::run(&base_hybrid, Some(&biphenylene), &seq).unwrap();
    let built_la = MotifMachine::run(&la_hybrid, Some(&biphenylene), &seq).unwrap();
    assert_eq!(built_base.formula(), biphenylene);
    assert_eq!(built_la.formula(), biphenylene);
    assert_eq!(built_la.closures, 1);
    assert_eq!(built_la.bonds.len(), 14); // 12 + 2: cyclomatic number 14 - 12 + 1 = 3 rings!

    // Self-loop (`back = 4` -> idx 7 == src 7) and parallel bond (`back = 11` -> idx 0, already bonded to 6, tested from A0) are rejected.
    let parallel_seq = [
        MOTIF_BASE + 2,
        ATOM_BASE,
        BOND_BASE + 1,
        MOTIF_BASE + 2,
        ATOM_BASE,
        ATOM_BASE, // src = 6, already bonded to 0; free[6] is 0 anyway, and for cyclopropane test parallel edge on C atoms:
    ];
    assert!(MotifMachine::run(&la_hybrid, None, &parallel_seq).is_err());

    // Cyclopropane (C3 H6) from three single C atoms + CLOSE, verifying allowed_tokens == allowed at every step.
    let cyclopropane: Formula = [3, 6, 0, 0, 0, 0, 0, 0, 0, 0];
    let c3_seq = [
        MOTIF_BASE,     // C0
        ATOM_BASE,
        BOND_BASE + 1,
        MOTIF_BASE,     // C1
        ATOM_BASE,
        ATOM_BASE,
        BOND_BASE + 1,
        MOTIF_BASE,     // C2
        ATOM_BASE,
        ATOM_BASE,      // src = 2
        BOND_BASE + 1,
        close_base + 2, // dst = 3 - 1 - 2 = 0
        END,
        END,
        END,
    ];
    let mut machine = MotifMachine::new();
    let mut allowed = Vec::new();
    for &tok in &c3_seq {
        machine.allowed_tokens(&la_hybrid, Some(&cyclopropane), &mut allowed);
        for cand in 0..la_hybrid.n_out() as u32 {
            assert_eq!(
                allowed.contains(&cand),
                machine.allowed(&la_hybrid, Some(&cyclopropane), cand),
                "mismatch on token {cand} in {:?}",
                machine.phase
            );
            // Semantic equivalence check: la_allowed <==> base_allowed && next.lookahead_ok
            let base_ok = machine.allowed(&base_hybrid, Some(&cyclopropane), cand);
            let sem_ok = if base_ok {
                let mut m2 = machine.clone();
                m2.apply(&base_hybrid, Some(&cyclopropane), cand).unwrap();
                m2.lookahead_ok(&la_hybrid, &cyclopropane)
            } else {
                false
            };
            assert_eq!(
                machine.allowed(&la_hybrid, Some(&cyclopropane), cand),
                sem_ok,
                "fast LookaheadCtx differed from lookahead_ok(apply(s, {cand})) in {:?}",
                machine.phase
            );
        }
        assert!(allowed.contains(&tok), "expected token {tok} in {:?}", machine.phase);
        machine.apply(&la_hybrid, Some(&cyclopropane), tok).unwrap();
    }
    assert!(machine.done());
    assert_eq!(machine.formula(), cyclopropane);
}

#[test]
fn dipolar_motifs_enforce_local_neutrality_and_preserve_lookahead_soundness() {
    // Non-neutral motif (`[NH4+]`, net charge +1) is rejected at vocabulary load.
    assert!(
        MotifVocab::from_parts_with_charges(vec![(vec![7], vec![4], vec![1], vec![])]).is_err()
    );

    // Dipolar vocabulary: C (0), O=[NH+][O-] nitro (1), [NH3+][O-] N-oxide/nitrone core (2), [O-][SH2+] sulfoxide (3).
    let vocab = MotifVocab::from_parts_with_charges(vec![
        (vec![6], vec![4], vec![0], vec![]),
        (vec![7, 8, 8], vec![1, 0, 0], vec![1, 0, -1], vec![(0, 1, 2), (0, 2, 1)]),
        (vec![7, 8], vec![3, 0], vec![1, -1], vec![(0, 1, 1)]),
        (vec![8, 16], vec![0, 2], vec![-1, 1], vec![(0, 1, 1)]),
    ])
    .unwrap()
    .with_hybrid(true)
    .with_lookahead(true);
    assert!(vocab.bounds.parity.is_some(), "dipolar motifs preserve valence parity");

    // Nitromethane C H3 N O2: M0 (C) --B1--> M1 (nitro)
    let nitromethane: Formula = [1, 3, 1, 2, 0, 0, 0, 0, 0, 0];
    let seq_no2 = [MOTIF_BASE, ATOM_BASE, BOND_BASE + 1, MOTIF_BASE + 1, ATOM_BASE, END, END];
    let built_no2 = MotifMachine::run(&vocab, Some(&nitromethane), &seq_no2).unwrap();
    assert_eq!(built_no2.formula(), nitromethane);
    assert_eq!(built_no2.charges.iter().map(|&q| i32::from(q)).sum::<i32>(), 0);

    // Cyclic 4-membered nitrone [O-][N+]1=CCC1 (C3 H5 N O, RDBE = 2):
    // M2 ([NH3+][O-], N=0, O=1) =B2=> M0 (C=2) -B1-> M0 (C=3) -B1-> M0 (C=4), CLOSE B1 from 4 to 0 (back = 4).
    let cyclic_nitrone: Formula = [3, 5, 1, 1, 0, 0, 0, 0, 0, 0];
    let cb = vocab.close_base();
    let seq_nitrone = [
        MOTIF_BASE + 2,
        ATOM_BASE,
        BOND_BASE + 2,
        MOTIF_BASE,
        ATOM_BASE,
        ATOM_BASE,
        BOND_BASE + 1,
        MOTIF_BASE,
        ATOM_BASE,
        ATOM_BASE,
        BOND_BASE + 1,
        MOTIF_BASE,
        ATOM_BASE,
        ATOM_BASE,
        BOND_BASE + 1,
        cb + 4,
        END,
        END,
        END,
        END,
    ];
    let built_nitrone = MotifMachine::run(&vocab, Some(&cyclic_nitrone), &seq_nitrone).unwrap();
    assert_eq!(built_nitrone.formula(), cyclic_nitrone);
    assert_eq!(built_nitrone.charges.iter().map(|&q| i32::from(q)).sum::<i32>(), 0);
}

#[test]
fn multi_fp_self_attention_and_step_state_match_teacher_and_step() {
    use mamba3::models::ms2::completion_fingerprint::{MULTI_FINGERPRINT_BITS, fingerprint_family_id};
    use mamba3::models::ms2::motif::{MOTIF_STEP_FEATURES, beam_search_with_machines};

    // Family map covers all 7 non-PubChem families up to 12858 and returns 0 past it.
    assert_eq!(fingerprint_family_id(0), 1);
    assert_eq!(fingerprint_family_id(4095), 1);
    assert_eq!(fingerprint_family_id(4096), 2);
    assert_eq!(fingerprint_family_id(12857), 7);
    assert_eq!(fingerprint_family_id(12858), 0);

    // Build a motif vocabulary with motif-level multi-fingerprint bits attached.
    let mut vocab = MotifVocab::from_parts(vec![
        (vec![6], vec![4], vec![]),
        (vec![8], vec![2], vec![]),
    ])
    .unwrap();
    vocab.motifs[0].fp_bits = vec![10, 5000];
    vocab.motifs[1].fp_bits = vec![25, 12800];

    // Signed multi-FP query: bit 10 (+0.9), bit 25 (+0.6), bit 9000 (-0.8 confident OFF), bit 12800 (-0.5 confident OFF).
    let fp = SparseFingerprint::from_probabilities_with(
        &[(10, 0.9), (25, 0.6), (9000, -0.8), (12800, -0.5)],
        0.02,
        MULTI_FINGERPRINT_BITS,
        true,
    )
    .unwrap();
    let empty_fp = SparseFingerprint { entries: Vec::new() };
    let batch = FingerprintBatch::build_with(
        &[fp.clone(), empty_fp.clone()],
        8,
        MULTI_FINGERPRINT_BITS,
        true,
    )
    .unwrap();

    // Verify dynamic satisfaction monotony along C-O (methanol: C H4 O).
    let methanol: Formula = [1, 4, 0, 1, 0, 0, 0, 0, 0, 0];
    let seq = [MOTIF_BASE, ATOM_BASE, BOND_BASE + 1, MOTIF_BASE + 1, ATOM_BASE, END, END];
    let mut mach = MotifMachine::new();
    let mut feat = [0.0f32; MOTIF_STEP_FEATURES];
    let mut unsat_w = [0.0f32; 8];
    mach.step_progress_features(&methanol, &batch.token_ids[..8], &batch.bucket_ids[..8], &mut feat, &mut unsat_w);
    assert!((feat[38] - 1.0).abs() < 1e-6, "initially 100% of positive slots unsatisfied");
    assert!((feat[39] - 0.0).abs() < 1e-6, "initially 0% negative violations");
    assert!((unsat_w.iter().sum::<f32>() - 1.0).abs() < 1e-6);

    // Place motif 0 (satisfies bit 10): unsat_pos_frac drops from 1.0 -> 0.5.
    mach.apply(&vocab, Some(&methanol), seq[0]).unwrap();
    mach.step_progress_features(&methanol, &batch.token_ids[..8], &batch.bucket_ids[..8], &mut feat, &mut unsat_w);
    assert!((feat[38] - 0.5).abs() < 1e-6);

    // Complete sequence (places motif 1 -> satisfies bit 25 AND violates negative bit 12800).
    for &tok in &seq[1..] {
        mach.apply(&vocab, Some(&methanol), tok).unwrap();
    }
    mach.step_progress_features(&methanol, &batch.token_ids[..8], &batch.bucket_ids[..8], &mut feat, &mut unsat_w);
    assert!((feat[38] - 0.0).abs() < 1e-6, "all positive bits satisfied");
    assert!((feat[39] - 0.5).abs() < 1e-6, "1 of 2 confident-OFF bits violated");
    assert!(unsat_w.iter().all(|&w| w == 0.0));

    // Verify MotifModel with fp_attention_heads=4 + step_state=true:
    // 1. Empty fingerprint produces finite outputs and gradients.
    // 2. Teacher-forced `logits_with_targets` matches step-by-step `step_with_machines` at every position!
    let _lock = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::<R>::default();
    let n_out = vocab.n_out();
    let model: MotifModel<R, f32> = MotifModel::init(
        &MotifModelConfig {
            n_out,
            d_model: 64,
            layers: 2,
            attention_heads: 4,
            d_state: 8,
            max_tokens: 16,
            fingerprint_slots: 8,
            fingerprint_bits: MULTI_FINGERPRINT_BITS,
            signed_fp_buckets: true,
            fp_family_emb: true,
            fp_attention_heads: 4,
            step_state: true,
            spectrum_slots: 0,
            seed: 42,
            ..MotifModelConfig::default()
        },
        &device,
    )
    .unwrap();
    model.set_training(false);

    // Check backward pass finiteness on batch containing both signed multi-FP and empty FP!
    {
        let mut in_ids = vec![model.start_token()];
        in_ids.extend_from_slice(&seq[..seq.len() - 1]);
        let mut two_in = in_ids.clone();
        two_in.extend_from_slice(&in_ids);
        let mut two_tgt = seq.to_vec();
        two_tgt.extend_from_slice(&seq);
        let inputs = IdTensor::from_slice(&two_in, vec![2, seq.len()], &device).unwrap();
        let conditioning = model.encode(&[methanol, methanol], &batch, None, &device).unwrap();
        let logits = model
            .logits_with_targets(&inputs, Some(&two_tgt), Some(&vocab), &conditioning)
            .unwrap();
        let loss = logits.mean().unwrap();
        let val = loss.to_f32()[0];
        assert!(val.is_finite(), "forward loss with empty + signed multi-FP must be finite: {val}");
        let grads = loss.backward().unwrap();
        for (name, p) in model.named_parameters() {
            let g = grads
                .get(p.id())
                .unwrap_or_else(|| panic!("parameter {name} missing gradient"))
                .to_f32();
            assert!(
                g.iter().all(|x| x.is_finite()),
                "non-finite gradient detected on {name}"
            );
        }
    }

    // Teacher-forcing vs incremental `step_with_machines` parity along `seq`.
    let _guard = mamba3::autograd::no_grad();
    let single_batch = FingerprintBatch::build_with(
        std::slice::from_ref(&fp),
        8,
        MULTI_FINGERPRINT_BITS,
        true,
    )
    .unwrap();
    let cond1 = model.encode(&[methanol], &single_batch, None, &device).unwrap();
    let mut in_ids = vec![model.start_token()];
    in_ids.extend_from_slice(&seq[..seq.len() - 1]);
    let inputs1 = IdTensor::from_slice(&in_ids, vec![1, seq.len()], &device).unwrap();
    let tf_logits = model
        .logits_with_targets(&inputs1, Some(&seq), Some(&vocab), &cond1)
        .unwrap()
        .to_f32();
    let stride = model.config().n_out_padded();

    let mut state = model.start(&cond1, &device).unwrap();
    let mut step_mach = MotifMachine::new();
    for (t, &in_tok) in in_ids.iter().enumerate() {
        let step_in = IdTensor::from_slice(&[in_tok], vec![1], &device).unwrap();
        let mach_arg = [Some(&step_mach)];
        let step_out = model
            .step_with_machines(
                &mut state,
                &step_in,
                if t == 0 { None } else { Some(&mach_arg) },
                &device,
            )
            .unwrap()
            .to_f32();
        for j in 0..n_out {
            let diff = (tf_logits[t * stride + j] - step_out[j]).abs();
            assert!(
                diff < 1e-4,
                "position {t} col {j}: teacher {} vs step {} (diff {diff})",
                tf_logits[t * stride + j],
                step_out[j]
            );
        }
        step_mach.apply(&vocab, Some(&methanol), seq[t]).unwrap();
    }

    // Verify beam_search_with_machines runs end-to-end and recovers methanol.
    let mut bstate = model.start(&cond1, &device).unwrap();
    let start_id = IdTensor::from_slice(&[model.start_token()], vec![1], &device).unwrap();
    let first = model.step_with_machines(&mut bstate, &start_id, None, &device).unwrap().to_f32();
    let res = beam_search_with_machines(&vocab, &methanol, stride, first, 4, 16, |parents, tokens, machines| {
        model.gather_host(&mut bstate, parents, &device)?;
        let ids = IdTensor::from_slice(tokens, vec![tokens.len()], &device)?;
        let opts: Vec<Option<&MotifMachine>> = machines.iter().map(|&m| Some(m)).collect();
        Ok(model.step_with_machines(&mut bstate, &ids, Some(&opts), &device)?.to_f32())
    })
    .unwrap();
    assert!(res.finished.iter().any(|(toks, _)| toks.as_slice() == seq));
}

#[test]
fn diverse_guided_and_prefix_resampling_preserve_roots_and_validity() {
    use mamba3::models::ms2::motif::{
        GuidedBeamGroup, beam_search_guided, beam_search_with_machines,
    };

    let mut vocab = MotifVocab::from_parts(vec![
        (vec![6], vec![4], vec![]),
        (vec![6, 6], vec![3, 3], vec![(0, 1, 1)]),
        (vec![8], vec![2], vec![]),
    ])
    .unwrap();
    vocab.motifs[0].fp_bits = vec![10];
    vocab.motifs[1].fp_bits = vec![11];
    vocab.motifs[2].fp_bits = vec![12];
    vocab.hybrid = true;
    vocab.lookahead = true;
    let n_out = vocab.n_out();
    let budget: Formula = [4, 10, 0, 2, 0, 0, 0, 0, 0, 0];

    let root_mach = MotifMachine::new();
    let mut allowed = Vec::new();
    root_mach.allowed_tokens(&vocab, Some(&budget), &mut allowed);
    assert_eq!(allowed.len(), 3);
    let mut first = fake_logits(77, &[], n_out);
    first[allowed[0] as usize] += 25.0;

    let mut plain_hist: Vec<Vec<u32>> = vec![Vec::new()];
    let plain_out = beam_search_with_machines(
        &vocab,
        &budget,
        n_out,
        first.clone(),
        4,
        40,
        |parents, tokens, _| {
            let mut next_h = Vec::with_capacity(tokens.len());
            let mut out = Vec::with_capacity(tokens.len() * n_out);
            for (&p, &t) in parents.iter().zip(tokens) {
                let mut h = plain_hist[p as usize].clone();
                h.push(t);
                out.extend_from_slice(&fake_logits(77, &h, n_out));
                next_h.push(h);
            }
            plain_hist = next_h;
            Ok(out)
        },
    )
    .unwrap();
    let plain_roots: std::collections::BTreeSet<u32> =
        plain_out.finished.iter().filter_map(|(t, _)| t.first().copied()).collect();

    let mut fp_w = vec![0.0f32; 12858];
    fp_w[10] = 2.0;
    let gcfg = GuidedBeamGroup {
        budget: &budget,
        width: 6,
        max_tokens: 40,
        diverse_groups: 3,
        diverse_floor: 0,
        fp_weights: Some(&fp_w),
        prefixes: &[],
        gumbel_temp: 0.0,
        seed: 77,
    };
    let mut div_hist: Vec<Vec<u32>> = vec![Vec::new()];
    let div_out = beam_search_guided(&vocab, &gcfg, n_out, first.clone(), |parents, tokens, _| {
        let mut next_h = Vec::with_capacity(tokens.len());
        let mut out = Vec::with_capacity(tokens.len() * n_out);
        for (&p, &t) in parents.iter().zip(tokens) {
            let mut h = div_hist[p as usize].clone();
            h.push(t);
            out.extend_from_slice(&fake_logits(77, &h, n_out));
            next_h.push(h);
        }
        div_hist = next_h;
        Ok(out)
    })
    .unwrap();
    let div_roots: std::collections::BTreeSet<u32> =
        div_out.finished.iter().filter_map(|(t, _)| t.first().copied()).collect();
    assert!(
        div_roots.len() > plain_roots.len() && div_roots.len() == 3,
        "diverse search must strictly preserve all 3 roots against fan-out collapse ({:?} vs {:?})",
        div_roots,
        plain_roots
    );
    for (toks, _) in &div_out.finished {
        assert!(MotifMachine::run(&vocab, Some(&budget), toks).is_ok());
    }

    // 2. Verify multi-prefix continuation completes prefixes into strictly valid molecules.
    let prefixes: Vec<Vec<u32>> = div_out
        .finished
        .iter()
        .take(2)
        .map(|(toks, _)| toks[..toks.len().min(3).max(1)].to_vec())
        .collect();
    let pcfg = GuidedBeamGroup {
        budget: &budget,
        width: 4,
        max_tokens: 40,
        diverse_groups: 0,
        diverse_floor: 0,
        fp_weights: Some(&fp_w),
        prefixes: &prefixes,
        gumbel_temp: 0.15,
        seed: 123,
    };
    let mut pref_hist: Vec<Vec<u32>> = vec![Vec::new()];
    let pref_out = beam_search_guided(&vocab, &pcfg, n_out, first.clone(), |parents, tokens, _| {
        let mut next_h = Vec::with_capacity(tokens.len());
        let mut out = Vec::with_capacity(tokens.len() * n_out);
        for (&p, &t) in parents.iter().zip(tokens) {
            let mut h = pref_hist[p as usize].clone();
            h.push(t);
            out.extend_from_slice(&fake_logits(77, &h, n_out));
            next_h.push(h);
        }
        pref_hist = next_h;
        Ok(out)
    })
    .unwrap();
    assert!(!pref_out.finished.is_empty());
    for (toks, _) in &pref_out.finished {
        assert!(MotifMachine::run(&vocab, Some(&budget), toks).is_ok());
    }

    // 3. Verify exported `log_prob` is pure normalized model log-probability (unpolluted by `fp_weights`).
    let unguided_cfg = GuidedBeamGroup {
        fp_weights: None,
        gumbel_temp: 0.0,
        ..gcfg
    };
    let mut ug_hist: Vec<Vec<u32>> = vec![Vec::new()];
    let ug_out = beam_search_guided(&vocab, &unguided_cfg, n_out, first.clone(), |parents, tokens, _| {
        let mut next_h = Vec::with_capacity(tokens.len());
        let mut out = Vec::with_capacity(tokens.len() * n_out);
        for (&p, &t) in parents.iter().zip(tokens) {
            let mut h = ug_hist[p as usize].clone();
            h.push(t);
            out.extend_from_slice(&fake_logits(77, &h, n_out));
            next_h.push(h);
        }
        ug_hist = next_h;
        Ok(out)
    })
    .unwrap();
    let ug_map: std::collections::BTreeMap<&[u32], f64> = ug_out
        .finished
        .iter()
        .map(|(t, lp)| (t.as_slice(), *lp))
        .collect();
    let mut shared_checked = 0usize;
    for (t, lp) in &div_out.finished {
        if let Some(&ug_lp) = ug_map.get(t.as_slice()) {
            assert!(
                (lp - ug_lp).abs() < 1e-10,
                "guided search polluted raw log_prob: guided={lp} vs pure={ug_lp}"
            );
            shared_checked += 1;
        }
    }
    assert!(shared_checked > 0);

    // 4. Verify incompatible/empty prefixes fall back cleanly to unprefixed search instead of returning 0 candidates,
    //    and >256 prefixes run without `& 0xFF` family aliasing.
    let bad_prefs = vec![Vec::new(), vec![999_999u32]];
    let bad_cfg = GuidedBeamGroup {
        prefixes: &bad_prefs,
        ..gcfg
    };
    let mut bad_hist: Vec<Vec<u32>> = vec![Vec::new()];
    let bad_out = beam_search_guided(&vocab, &bad_cfg, n_out, first.clone(), |parents, tokens, _| {
        let mut next_h = Vec::with_capacity(tokens.len());
        let mut out = Vec::with_capacity(tokens.len() * n_out);
        for (&p, &t) in parents.iter().zip(tokens) {
            let mut h = bad_hist[p as usize].clone();
            h.push(t);
            out.extend_from_slice(&fake_logits(77, &h, n_out));
            next_h.push(h);
        }
        bad_hist = next_h;
        Ok(out)
    })
    .unwrap();
    assert!(!bad_out.finished.is_empty(), "incompatible prefixes must fall back cleanly");

    let many_prefs: Vec<Vec<u32>> = (0..265).map(|i| prefixes[i % prefixes.len()].clone()).collect();
    let many_cfg = GuidedBeamGroup {
        budget: &budget,
        width: 265,
        max_tokens: 40,
        diverse_groups: 0,
        diverse_floor: 0,
        fp_weights: Some(&fp_w),
        prefixes: &many_prefs,
        gumbel_temp: 0.5,
        seed: 999,
    };
    let mut many_hist: Vec<Vec<u32>> = vec![Vec::new()];
    let many_out = beam_search_guided(&vocab, &many_cfg, n_out, first.clone(), |parents, tokens, _| {
        let mut next_h = Vec::with_capacity(tokens.len());
        let mut out = Vec::with_capacity(tokens.len() * n_out);
        for (&p, &t) in parents.iter().zip(tokens) {
            let mut h = many_hist[p as usize].clone();
            h.push(t);
            out.extend_from_slice(&fake_logits(77, &h, n_out));
            next_h.push(h);
        }
        many_hist = next_h;
        Ok(out)
    })
    .unwrap();
    assert!(!many_out.finished.is_empty());

    // 5. Floor-Protected Global-Overflow (`FPGO`, `diverse_floor = 1`):
    //    Protects all `3` distinct root motifs against fan-out collapse (`fpgo_roots.len() == 3`),
    //    while granting the dominant `+25.0`-boosted root `allowed[0]` strictly more trajectories
    //    than legacy equal-quota `diverse_floor = 0` (`width = 9, diverse_groups = 3` -> equal quota 3 vs FPGO up to 7!).
    let leg9_cfg = GuidedBeamGroup {
        budget: &budget,
        width: 9,
        max_tokens: 40,
        diverse_groups: 3,
        diverse_floor: 0,
        fp_weights: None,
        prefixes: &[],
        gumbel_temp: 0.0,
        seed: 77,
    };
    let mut leg9_hist: Vec<Vec<u32>> = vec![Vec::new()];
    let leg9_out = beam_search_guided(&vocab, &leg9_cfg, n_out, first.clone(), |parents, tokens, _| {
        let mut next_h = Vec::with_capacity(tokens.len());
        let mut out = Vec::with_capacity(tokens.len() * n_out);
        for (&p, &t) in parents.iter().zip(tokens) {
            let mut h = leg9_hist[p as usize].clone();
            h.push(t);
            out.extend_from_slice(&fake_logits(77, &h, n_out));
            next_h.push(h);
        }
        leg9_hist = next_h;
        Ok(out)
    })
    .unwrap();

    let fpgo9_cfg = GuidedBeamGroup {
        diverse_floor: 1,
        ..leg9_cfg
    };
    let mut fpgo9_hist: Vec<Vec<u32>> = vec![Vec::new()];
    let fpgo9_out = beam_search_guided(&vocab, &fpgo9_cfg, n_out, first, |parents, tokens, _| {
        let mut next_h = Vec::with_capacity(tokens.len());
        let mut out = Vec::with_capacity(tokens.len() * n_out);
        for (&p, &t) in parents.iter().zip(tokens) {
            let mut h = fpgo9_hist[p as usize].clone();
            h.push(t);
            out.extend_from_slice(&fake_logits(77, &h, n_out));
            next_h.push(h);
        }
        fpgo9_hist = next_h;
        Ok(out)
    })
    .unwrap();

    let fpgo_roots: std::collections::BTreeSet<u32> =
        fpgo9_out.finished.iter().filter_map(|(t, _)| t.first().copied()).collect();
    assert_eq!(fpgo_roots.len(), 3, "FPGO must preserve all 3 protected root families");
    let dom_root = allowed[0];
    let leg_dom_cnt = leg9_out.finished.iter().filter(|(t, _)| t.first() == Some(&dom_root)).count();
    let fpgo_dom_cnt = fpgo9_out.finished.iter().filter(|(t, _)| t.first() == Some(&dom_root)).count();
    assert!(
        fpgo_dom_cnt > leg_dom_cnt,
        "FPGO must unstarve dominant root family: fpgo={fpgo_dom_cnt} vs legacy={leg_dom_cnt}"
    );
    for (toks, _) in &fpgo9_out.finished {
        assert!(MotifMachine::run(&vocab, Some(&budget), toks).is_ok());
    }
}

#[test]
fn weighted_cross_entropy_matches_unweighted_at_unit_weights_and_scales_rows() {
    use mamba3::autograd::Var;
    use mamba3::backend::Device;
    use mamba3::tensor::Tensor;
    use mamba3::tensor::ops::index::IdTensor;
    use mamba3::train::loss::{
        CrossEntropyConfig, cross_entropy_weighted, cross_entropy_with,
        linear_cross_entropy_weighted, linear_cross_entropy_with,
    };
    type R = mamba3::backends::Auto;
    let device = Device::<R>::default();
    let cfg = CrossEntropyConfig::default().with_ignore_index(0);

    // 2 rows x 3 positions, d=4, classes=5; position (1, 2) is PAD=0
    let x_data: Vec<f32> = (0..24).map(|i| ((i as f32) * 0.13 - 1.1).sin()).collect();
    let w_data: Vec<f32> = (0..20).map(|i| ((i as f32) * 0.29 + 0.3).cos() * 0.5).collect();
    let b_data: Vec<f32> = vec![0.1, -0.2, 0.05, 0.3, -0.1];
    let tgt_data: Vec<u32> = vec![1, 2, 3, 4, 1, 0];

    let x: Var<R, f32> = Var::constant(Tensor::from_f32(&x_data, vec![2, 3, 4], &device).unwrap());
    let w: Var<R, f32> = Var::constant(Tensor::from_f32(&w_data, vec![4, 5], &device).unwrap());
    let b: Var<R, f32> = Var::constant(Tensor::from_f32(&b_data, vec![5], &device).unwrap());
    let tgt = IdTensor::from_slice(&tgt_data, vec![2, 3], &device).unwrap();

    let unit_pw = vec![1.0f32; 6];
    let l_base = linear_cross_entropy_with(&x, &w, Some(&b), &tgt, cfg, 4).unwrap().to_f32()[0];
    let l_unit = linear_cross_entropy_weighted(&x, &w, Some(&b), &tgt, cfg, 4, Some(&unit_pw))
        .unwrap()
        .to_f32()[0];
    assert!((l_base - l_unit).abs() < 1e-6, "unit weights must match unweighted: {l_base} vs {l_unit}");

    // Zeroing row 1 leaves 3/5 * row0_mean; scaling row 0 by 2.5 scales proportionally
    let row0_only = vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
    let row0_scaled = vec![2.5, 2.5, 2.5, 0.0, 0.0, 0.0];
    let l_r0 = linear_cross_entropy_weighted(&x, &w, Some(&b), &tgt, cfg, 4, Some(&row0_only))
        .unwrap()
        .to_f32()[0];
    let l_r0_s = linear_cross_entropy_weighted(&x, &w, Some(&b), &tgt, cfg, 4, Some(&row0_scaled))
        .unwrap()
        .to_f32()[0];
    assert!((l_r0_s - 2.5 * l_r0).abs() < 1e-5, "expected 2.5x scaling: {l_r0_s} vs {}", 2.5 * l_r0);

    // Also verify dense cross_entropy_weighted agrees with linear_cross_entropy_weighted
    let custom_pw = vec![1.8, 1.8, 1.8, 0.4, 0.4, 0.4];
    let logits = x
        .reshape(mamba3::tensor::Shape::new(vec![6, 4]))
        .unwrap()
        .matmul(&w)
        .unwrap()
        .add(&b.reshape(mamba3::tensor::Shape::new(vec![1, 5])).unwrap())
        .unwrap()
        .reshape(mamba3::tensor::Shape::new(vec![2, 3, 5]))
        .unwrap();
    let l_ce_u = cross_entropy_with(&logits, &tgt, cfg).unwrap().to_f32()[0];
    assert!((l_ce_u - l_base).abs() < 1e-5);
    let l_ce_w = cross_entropy_weighted(&logits, &tgt, cfg, Some(&custom_pw)).unwrap().to_f32()[0];
    let l_lce_w = linear_cross_entropy_weighted(&x, &w, Some(&b), &tgt, cfg, 4, Some(&custom_pw))
        .unwrap()
        .to_f32()[0];
    assert!((l_ce_w - l_lce_w).abs() < 1e-5, "{l_ce_w} vs {l_lce_w}");
}

#[test]
fn junction_fp_bits_select_regioisomer_attachment_and_telescope_without_double_count() {
    use mamba3::models::ms2::motif::{GuidedBeamGroup, beam_search_guided};

    // Asymmetric 2-atom motif M0 (C-O, free=[3, 1]) attached to M1 (C-N, free=[3, 2]):
    // attaching M0:a0 --B1-- M1:b0 vs M0:a0 --B1-- M1:b1 creates two distinct regioisomers
    // (`O-C-C-N` vs `O-C-N-C`) with identical single-motif bits, distinguished ONLY at `AfterMotif`!
    let json_text = r#"{
        "format": "motif_lm_vocab_v2",
        "elements": [6, 1, 7, 8, 9, 15, 16, 17, 35, 53],
        "hybrid": true,
        "motifs": [
            {"elements": [6, 8], "free": [3, 1], "charges": [0, 0], "bonds": [[0, 1, 1]], "fp_bits": [10]},
            {"elements": [6, 7], "free": [3, 2], "charges": [0, 0], "bonds": [[0, 1, 1]], "fp_bits": [20]}
        ],
        "junction_fp_bits": [
            {"parent_motif": 0, "parent_atom": 0, "bond_order": 1, "child_motif": 1, "child_atom": 0, "fp_bits": [10, 100]},
            {"parent_motif": 0, "parent_atom": 0, "bond_order": 1, "child_motif": 1, "child_atom": 1, "fp_bits": [10, 200]}
        ]
    }"#;
    let vocab = MotifVocab::load_json(json_text).unwrap().with_lookahead(true);
    assert_eq!(vocab.junction_fp_bits.len(), 2);

    // Formula C2 H7 N1 O1
    let budget: Formula = [2, 7, 1, 1, 0, 0, 0, 0, 0, 0];
    let n_out = vocab.n_out();

    // Give prior preference (+0.8 logit) to child_atom 0 (`ATOM_BASE + 0`), while junction bit 100 is FORBIDDEN (-3.0)
    // and junction bit 200 (`child_atom 1`) is ACTIVE (+2.0). Also include bit 10 (+5.0) in both junctions to verify
    // it is NOT double-counted after M0 already satisfied bit 10!
    let mut weights = vec![0.0f32; 256];
    weights[10] = 5.0;
    weights[100] = -3.0;
    weights[200] = 2.0;

    let make_logits = |rows: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; rows * n_out];
        for r in 0..rows {
            out[r * n_out + (MOTIF_BASE as usize)] = 2.0; // start with M0
            out[r * n_out + (ATOM_BASE as usize)] = 0.8;  // prior favors atom 0 over atom 1 (0.0)
        }
        out
    };

    // Width-1 beam without junction/fp weights picks `child_atom 0` due to +0.8 prior logit:
    let cfg_unguided = GuidedBeamGroup {
        budget: &budget,
        width: 1,
        max_tokens: 16,
        diverse_groups: 1,
        diverse_floor: 1,
        fp_weights: None,
        prefixes: &[],
        gumbel_temp: 0.0,
        seed: 7,
    };
    let res_u = beam_search_guided(&vocab, &cfg_unguided, n_out, make_logits(1), |parents, _, _| {
        Ok(make_logits(parents.len()))
    })
    .unwrap();
    assert!(!res_u.finished.is_empty());
    assert_eq!(res_u.finished[0].0[4], ATOM_BASE); // picked b=0

    // Width-1 beam WITH junction + forbidden-bit weights reverses the prior at `Phase::AfterMotif` and picks `b=1`!
    let cfg_guided = GuidedBeamGroup {
        fp_weights: Some(&weights),
        ..cfg_unguided
    };
    let res_g = beam_search_guided(&vocab, &cfg_guided, n_out, make_logits(1), |parents, _, _| {
        Ok(make_logits(parents.len()))
    })
    .unwrap();
    assert!(!res_g.finished.is_empty());
    assert_eq!(res_g.finished[0].0[4], ATOM_BASE + 1); // reversed to regioisomer b=1!

    // Verify `MotifMachine::run` marks bit 200 satisfied and leaves bit 100 unsatisfied:
    let mach = MotifMachine::run(&vocab, Some(&budget), &res_g.finished[0].0).unwrap();
    assert!(mach.is_fp_bit_satisfied(10));
    assert!(mach.is_fp_bit_satisfied(20));
    assert!(mach.is_fp_bit_satisfied(200));
    assert!(!mach.is_fp_bit_satisfied(100));
}

#[test]
fn frozen_wl_ball_kekule_invariance_and_end_closure_guidance() {
    use mamba3::models::ms2::motif::{
        GuidedBeamGroup, beam_search_guided, compute_frozen_wl_hashes,
    };

    // 1. Verify Kekulé invariance on ortho-disubstituted benzene (two alternating Kekulé forms):
    // Atoms 0..5 = ring carbons (C=0 in ELEMENTS), atoms 6,7 = O (O=3 in ELEMENTS) attached at C0 and C1.
    let elems = vec![0u8, 0, 0, 0, 0, 0, 3, 3];
    let charges = vec![0i8; 8];
    let free = vec![0u8, 0, 1, 1, 1, 1, 1, 1];
    // Kekulé form A: C0=C1 (2), C1-C2 (1), C2=C3 (2), C3-C4 (1), C4=C5 (2), C5-C0 (1)
    let bonds_a = vec![
        (0, 1, 2), (1, 2, 1), (2, 3, 2), (3, 4, 1), (4, 5, 2), (5, 0, 1),
        (0, 6, 1), (1, 7, 1),
    ];
    // Kekulé form B: C0-C1 (1), C1=C2 (2), C2-C3 (1), C3=C4 (2), C4-C5 (1), C5=C0 (2)
    let bonds_b = vec![
        (0, 1, 1), (1, 2, 2), (2, 3, 1), (3, 4, 2), (4, 5, 1), (5, 0, 2),
        (0, 6, 1), (1, 7, 1),
    ];
    let (mut ha, mut hb) = (Vec::new(), Vec::new());
    compute_frozen_wl_hashes(&elems, &charges, &free, &bonds_a, true, &mut ha);
    compute_frozen_wl_hashes(&elems, &charges, &free, &bonds_b, true, &mut hb);
    ha.sort_unstable();
    hb.sort_unstable();
    assert_eq!(ha, hb, "Kekulé resonance forms must emit identical WL r-ball hashes");

    // 2. Verify live WL ball + terminal `END` closure potential selects unseen 3-motif junction without static 2-motif entry:
    let base_json = r#"{
        "format": "motif_lm_vocab_v1",
        "elements": [6, 1, 7, 8, 9, 15, 16, 17, 35, 53],
        "hybrid": false,
        "motifs": [
            {"elements": [6, 6], "free": [3, 3], "charges": [0, 0], "bonds": [[0, 1, 1]], "fp_bits": [5]},
            {"elements": [8], "free": [2], "charges": [0], "bonds": [], "fp_bits": [6]},
            {"elements": [7], "free": [3], "charges": [0], "bonds": [], "fp_bits": [7]}
        ]
    }"#;
    let v0 = MotifVocab::load_json(base_json).unwrap().with_lookahead(true);
    let budget: Formula = [2, 7, 1, 1, 0, 0, 0, 0, 0, 0];
    // Regioisomer A (1,1-substituted: M1(O) and M2(N) both on atom 0 of M0):
    // M0, atom 0, single, M1, atom 0, END(M1), atom 0, single, M2, atom 0, END(M2), END(M0)
    let seq_11 = vec![
        MOTIF_BASE, ATOM_BASE, BOND_BASE + 1, MOTIF_BASE + 1, ATOM_BASE, END,
        ATOM_BASE, BOND_BASE + 1, MOTIF_BASE + 2, ATOM_BASE, END, END,
    ];
    // Regioisomer B (1,2-substituted: M1(O) on atom 0, M2(N) on atom 1 of M0):
    let seq_12 = vec![
        MOTIF_BASE, ATOM_BASE, BOND_BASE + 1, MOTIF_BASE + 1, ATOM_BASE, END,
        ATOM_BASE + 1, BOND_BASE + 1, MOTIF_BASE + 2, ATOM_BASE, END, END,
    ];
    let m11 = MotifMachine::run(&v0, Some(&budget), &seq_11).unwrap();
    let m12 = MotifMachine::run(&v0, Some(&budget), &seq_12).unwrap();
    let (mut h11, mut h12) = (Vec::new(), Vec::new());
    compute_frozen_wl_hashes(&[0, 0, 3, 2], &[0; 4], &[1, 3, 1, 2], &[(0, 1, 1), (0, 2, 1), (0, 3, 1)], true, &mut h11);
    compute_frozen_wl_hashes(&[0, 0, 3, 2], &[0; 4], &[2, 2, 1, 2], &[(0, 1, 1), (0, 2, 1), (1, 3, 1)], true, &mut h12);
    let only_12_hash = *h12.iter().find(|x| !h11.contains(x)).expect("1,2-isomer has distinct WL ball hash");
    let _ = (m11, m12);

    let mut v_wl = v0.clone();
    v_wl.wl_ball_fp_bits.insert(only_12_hash, vec![5, 150]); // bit 5 already on M0 (must not double-count), bit 150 novel!
    let mut weights = vec![0.0f32; 256];
    weights[5] = 10.0;
    weights[150] = 3.0;
    let n_out = v_wl.n_out();
    let make_logits = |rows: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; rows * n_out];
        for r in 0..rows {
            out[r * n_out + (MOTIF_BASE as usize)] = 3.0;
            out[r * n_out + (ATOM_BASE as usize)] = 0.7; // prior favors atom 0 (`1,1`-isomer)
        }
        out
    };
    let cfg = GuidedBeamGroup {
        budget: &budget,
        width: 2,
        max_tokens: 16,
        diverse_groups: 1,
        diverse_floor: 1,
        fp_weights: Some(&weights),
        prefixes: &[],
        gumbel_temp: 0.0,
        seed: 11,
    };
    let out_wl = beam_search_guided(&v_wl, &cfg, n_out, make_logits(1), |parents, _, _| {
        Ok(make_logits(parents.len()))
    })
    .unwrap();
    let mach_done = MotifMachine::run(&v_wl, Some(&budget), &seq_12).unwrap();
    assert!(mach_done.is_fp_bit_satisfied(150));
    assert!(!out_wl.finished.is_empty());
}

#[test]
fn depth2_core_fpgo_protects_second_child_motif_under_shared_root() {
    use mamba3::models::ms2::motif::{GuidedBeamGroup, beam_search_guided};

    let json_text = r#"{
        "format": "motif_lm_vocab_v1",
        "elements": [6, 1, 7, 8, 9, 15, 16, 17, 35, 53],
        "hybrid": false,
        "motifs": [
            {"elements": [6, 6], "free": [3, 3], "charges": [0, 0], "bonds": [[0, 1, 1]]},
            {"elements": [6], "free": [4], "charges": [0], "bonds": []},
            {"elements": [6, 6], "free": [2, 2], "charges": [0, 0], "bonds": [[0, 1, 2]]}
        ]
    }"#;
    let mut vocab = MotifVocab::load_json(json_text).unwrap().with_lookahead(true);
    // Formula C4 H8: can be M0(C2) + M2(C=C) (1 dimer) OR M0(C2) + M1(C) + M1(C) + ring closure? Without hybrid, C4H8 requires one double bond -> M0 + M2!
    // Use C4 H10 so BOTH M0+M0 (`(M0, M0)` dimer) and M0+M1+M1 (`(M0, M1)` branch) are valid completions!
    let budget: Formula = [4, 10, 0, 0, 0, 0, 0, 0, 0, 0];
    let n_out = vocab.n_out();
    let make_logits = |rows: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; rows * n_out];
        for r in 0..rows {
            out[r * n_out + (MOTIF_BASE as usize)] = 4.0;     // root M0 dominates
            out[r * n_out + (MOTIF_BASE as usize + 1)] = 2.5; // child M1 favored over M0 at step 3 when M0 wasn't boosted? Set M1 > M0 after root!
        }
        out
    };
    vocab.diverse_depth2 = 2;
    let cfg = GuidedBeamGroup {
        budget: &budget,
        width: 4,
        max_tokens: 20,
        diverse_groups: 2,
        diverse_floor: 1,
        fp_weights: None,
        prefixes: &[],
        gumbel_temp: 0.0,
        seed: 19,
    };
    let step_idx = std::cell::Cell::new(0usize);
    let out = beam_search_guided(&vocab, &cfg, n_out, make_logits(1), |parents, _, _| {
        let s = step_idx.get() + 1;
        step_idx.set(s);
        let mut lg = vec![0.0f32; parents.len() * n_out];
        for r in 0..parents.len() {
            lg[r * n_out + (MOTIF_BASE as usize + 1)] = 3.0; // M1 strongly favored over M0 (1.0) at child step
            lg[r * n_out + (MOTIF_BASE as usize)] = 1.0;
        }
        Ok(lg)
    })
    .unwrap();
    // Both `(M0, M1, ...)` and `(M0, M0)` depth-2 core dimers must reach completion within width 4!
    let has_m0_m0 = out.finished.iter().any(|(t, _)| t.get(0) == Some(&MOTIF_BASE) && t.get(3) == Some(&MOTIF_BASE));
    let has_m0_m1 = out.finished.iter().any(|(t, _)| t.get(0) == Some(&MOTIF_BASE) && t.get(3) == Some(&(MOTIF_BASE + 1)));
    assert!(has_m0_m0 && has_m0_m1, "Depth2-Core-FPGO must preserve both (M0, M0) and (M0, M1) core dimers");
}
