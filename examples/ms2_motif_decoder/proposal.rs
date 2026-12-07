use super::{BeamOutput, Error, Formula, Mix, MotifMachine, MotifVocab, Result};

#[derive(Clone, Copy)]
pub(super) struct Sampling<'a> {
    pub temperature: f64,
    pub top_p: f64,
    pub prefix: &'a [u32],
    pub seed: u64,
}

fn log_norm(tokens: &[u32], scores: &[f32]) -> Option<(f64, f64)> {
    let mut top = f64::NEG_INFINITY;
    for &token in tokens {
        let score = f64::from(scores[token as usize]);
        if score.is_nan() || score == f64::INFINITY {
            return None;
        }
        top = top.max(score);
    }
    if !top.is_finite() {
        return None;
    }
    let log_z = tokens
        .iter()
        .map(|&token| (f64::from(scores[token as usize]) - top).exp())
        .sum::<f64>()
        .ln();
    Some((top, log_z))
}

fn nucleus(
    tokens: &mut Vec<u32>,
    cumulative: &mut Vec<f64>,
    scores: &[f32],
    top: f64,
    config: Sampling<'_>,
) {
    tokens.retain(|&token| scores[token as usize].is_finite());
    tokens.sort_unstable_by(|&a, &b| {
        scores[b as usize]
            .total_cmp(&scores[a as usize])
            .then(a.cmp(&b))
    });
    cumulative.clear();
    let mut sum = 0.0;
    for &token in tokens.iter() {
        sum += ((f64::from(scores[token as usize]) - top) / config.temperature).exp();
        cumulative.push(sum);
    }
    if config.top_p < 1.0 {
        let keep = cumulative.partition_point(|&p| p < sum * config.top_p) + 1;
        tokens.truncate(keep);
        cumulative.truncate(keep);
    }
}

fn draw(tokens: &[u32], cumulative: &[f64], rng: &mut Mix) -> u32 {
    let target = rng.unit()
        * cumulative
            .last()
            .expect("finite logits give a nonempty nucleus");
    let index = cumulative
        .partition_point(|&p| p <= target)
        .min(tokens.len() - 1);
    tokens[index]
}

/// Sample independent legal paths from the cached decoder, retaining the original
/// masked-model log likelihood for comparisons across temperatures and prefixes.
#[allow(clippy::too_many_arguments)]
pub(super) fn sample<F>(
    vocab: &MotifVocab,
    formula: &Formula,
    mut logits: Vec<f32>,
    width: usize,
    max_tokens: usize,
    config: Sampling<'_>,
    mut advance: F,
) -> Result<BeamOutput>
where
    F: FnMut(&[u32], &[u32], &[&MotifMachine]) -> Result<Vec<f32>>,
{
    let n_out = logits.len();
    let mut rng = Mix(config.seed);
    let mut out = BeamOutput::default();
    let mut live = vec![(MotifMachine::new(), Vec::new(), 0.0)];
    let mut allowed = Vec::new();
    let mut nucleus_tokens = Vec::new();
    let mut cumulative = Vec::new();
    if config.prefix.len() >= max_tokens {
        return Err(Error::config("proposal prefix leaves no room to complete"));
    }
    for step in 0..max_tokens {
        let mut next = Vec::with_capacity(width);
        let mut parents = Vec::with_capacity(width);
        let mut fed = Vec::with_capacity(width);
        let forced = config.prefix.get(step).copied();
        for (row, (machine, path, prior)) in live.iter().enumerate() {
            let scores = &logits[row * n_out..(row + 1) * n_out];
            machine.allowed_tokens(vocab, Some(formula), &mut allowed);
            let Some((top, log_z)) = log_norm(&allowed, scores) else {
                continue;
            };
            if let Some(token) = forced {
                if !allowed.contains(&token) || !scores[token as usize].is_finite() {
                    return Err(Error::config("proposal prefix contains a forbidden token"));
                }
            } else {
                nucleus_tokens.clone_from(&allowed);
                nucleus(&mut nucleus_tokens, &mut cumulative, scores, top, config);
            }
            let draws = if step == config.prefix.len() {
                width
            } else {
                1
            };
            for _ in 0..draws {
                let token = forced.unwrap_or_else(|| draw(&nucleus_tokens, &cumulative, &mut rng));
                let mut state = machine.clone();
                state.apply(vocab, Some(formula), token)?;
                if state.dead_with(vocab, formula) {
                    if forced.is_some() {
                        return Err(Error::config(
                            "proposal prefix cannot reach the requested formula",
                        ));
                    }
                    continue;
                }
                let mut tokens = path.clone();
                tokens.push(token);
                let score = prior + (f64::from(scores[token as usize]) - top) - log_z;
                if state.done() {
                    if forced.is_some() {
                        return Err(Error::config("proposal prefix completes the molecule"));
                    }
                    out.finished.push((tokens, score));
                } else {
                    next.push((state, tokens, score));
                    parents.push(row as u32);
                    fed.push(token);
                }
            }
        }
        if next.is_empty() || step + 1 == max_tokens {
            break;
        }
        let machines: Vec<&MotifMachine> = next.iter().map(|(m, _, _)| m).collect();
        logits = advance(&parents, &fed, &machines)?;
        if logits.len() != fed.len() * n_out {
            return Err(Error::shape(
                "proposal decoder returned the wrong row shape",
            ));
        }
        out.row_steps += fed.len();
        live = next;
    }
    out.finished
        .sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    out.finished.dedup_by(|a, b| a.0 == b.0);
    Ok(out)
}
