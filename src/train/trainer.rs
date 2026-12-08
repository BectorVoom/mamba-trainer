//! The training loop.
//!
//! The loop knows nothing about models. It drives a [`TrainStep`], which is the
//! one thing a task must supply: the parameters to update and a scalar loss for a
//! batch. Language modelling, image classification, LoRA fine-tuning and QAT are
//! all the same loop with a different `TrainStep`.

use cubecl_runtime::runtime::Runtime;

use crate::autograd::Var;
use crate::backend::FloatElem;
use crate::error::{Error, Result};
use crate::nn::param::Param;
use crate::tensor::Tensor;
use crate::train::ema::Ema;
use crate::train::optim::Optimizer;
use crate::train::sched::LrSchedule;

/// A task the trainer can optimise.
pub trait TrainStep<R: Runtime, E: FloatElem> {
    /// One unit of work.
    type Batch;

    /// The parameters this task updates. Frozen parameters may be included; the
    /// optimizer skips them.
    fn parameters(&self) -> Vec<Param<R, E>>;

    /// Scalar loss for a batch, recorded on the tape.
    fn loss(&self, batch: &Self::Batch) -> Result<Var<R, E>>;

    /// Switch dropout and observers between train and eval behaviour.
    fn set_training(&self, _training: bool) {}
}

/// What happened during one optimizer step.
#[derive(Debug, Clone, Copy)]
pub struct StepInfo {
    /// 1-based optimizer step.
    pub step: u64,
    /// Mean loss across the accumulated micro-batches.
    pub loss: f32,
    /// Learning rate actually applied.
    pub learning_rate: f32,
    /// Global gradient norm before clipping.
    pub grad_norm: f32,
}

/// Summary of a run.
#[derive(Debug, Clone, Default)]
pub struct TrainReport {
    /// Optimizer steps taken.
    pub steps: u64,
    /// Loss at each step.
    pub losses: Vec<f32>,
    /// Loss of the final step.
    pub final_loss: f32,
}

/// Configuration for [`Trainer`].
#[derive(Debug, Clone)]
pub struct TrainerConfig {
    /// Stop after this many optimizer steps. `None` runs until the data ends.
    pub max_steps: Option<u64>,
    /// Micro-batches accumulated into one optimizer step.
    pub grad_accumulation: u32,
    /// Global gradient-norm clip. `0` disables clipping.
    pub max_grad_norm: f32,
    /// Base learning rate handed to the schedule.
    pub learning_rate: f32,
    /// Schedule applied per optimizer step.
    pub schedule: LrSchedule,
    /// Emit a step callback every `log_every` steps.
    pub log_every: u64,
    /// The backward pass starts from `loss_scale * L`; every gradient is
    /// multiplied by `1 / loss_scale` inside the norm reduction and the update
    /// factor, so the clip and the update are those of the unscaled loss and
    /// the reported loss and norm are unscaled. For the narrow matmul modes
    /// (`MAMBA3_MATMUL_PRECISION=f16`), whose gradient operands otherwise fall
    /// below what a 16-bit float holds. A power of two in `[1, 65536]`; `1`
    /// is the step as it was, bit for bit.
    pub loss_scale: f32,
}

impl Default for TrainerConfig {
    fn default() -> Self {
        Self {
            max_steps: None,
            grad_accumulation: 1,
            max_grad_norm: 1.0,
            learning_rate: 1e-3,
            schedule: LrSchedule::Constant,
            log_every: 1,
            loss_scale: 1.0,
        }
    }
}

impl TrainerConfig {
    /// Start a builder.
    pub fn builder() -> TrainerConfigBuilder {
        TrainerConfigBuilder::default()
    }
}

/// Builder for [`TrainerConfig`].
#[derive(Debug, Clone, Default)]
pub struct TrainerConfigBuilder {
    config: Option<TrainerConfig>,
}

impl TrainerConfigBuilder {
    fn edit(mut self, f: impl FnOnce(&mut TrainerConfig)) -> Self {
        let mut config = self.config.take().unwrap_or_default();
        f(&mut config);
        self.config = Some(config);
        self
    }

    /// Stop after this many optimizer steps.
    pub fn max_steps(self, steps: u64) -> Self {
        self.edit(|c| c.max_steps = Some(steps))
    }

    /// Micro-batches per optimizer step.
    pub fn grad_accumulation(self, n: u32) -> Self {
        self.edit(|c| c.grad_accumulation = n.max(1))
    }

    /// Global gradient-norm clip.
    pub fn max_grad_norm(self, norm: f32) -> Self {
        self.edit(|c| c.max_grad_norm = norm)
    }

    /// Base learning rate.
    pub fn learning_rate(self, lr: f32) -> Self {
        self.edit(|c| c.learning_rate = lr)
    }

    /// Learning-rate schedule.
    pub fn schedule(self, schedule: LrSchedule) -> Self {
        self.edit(|c| c.schedule = schedule)
    }

    /// Callback frequency.
    pub fn log_every(self, n: u64) -> Self {
        self.edit(|c| c.log_every = n.max(1))
    }

    /// Loss scale of the backward pass (see [`TrainerConfig::loss_scale`]).
    pub fn loss_scale(self, scale: f32) -> Self {
        self.edit(|c| c.loss_scale = scale)
    }

    /// Validate and build.
    pub fn build(self) -> Result<TrainerConfig> {
        let config = self.config.unwrap_or_default();
        if config.learning_rate <= 0.0 {
            return Err(Error::config("learning rate must be positive"));
        }
        let scale = config.loss_scale;
        if !((1.0..=65536.0).contains(&scale)
            && scale.fract() == 0.0
            && (scale as u32).is_power_of_two())
        {
            return Err(Error::config(format!(
                "loss scale {scale} is not a power of two in [1, 65536]"
            )));
        }
        config.schedule.validate()?;
        Ok(config)
    }
}

/// What [`Trainer::on_step`] calls.
type StepCallback = Box<dyn FnMut(&StepInfo)>;

/// Narrow bytes of matmul operand copies the cast cache may retain over one
/// optimizer step's forward and backward passes (see
/// [`crate::tensor::ops::matmul::with_cast_cache`]). A few weights and
/// activations at 2 bytes an element; far above what a step retains, far
/// below device memory.
const CAST_CACHE_BYTES: usize = 512 << 20;

/// An optimizer step on the device queue whose report has not been read yet —
/// see [`Trainer::queue_step`].
pub struct QueuedStep<R: Runtime, E: FloatElem> {
    step: u64,
    learning_rate: f32,
    average: f32,
    /// What the square root of `sum_squares` is multiplied by for the report:
    /// `average` when the reduction squared the gradients as they were, `1`
    /// when it unscaled them first (loss-scaled steps).
    norm_scale: f32,
    losses: Vec<Tensor<R, E>>,
    sum_squares: Option<Tensor<R, E>>,
}

/// A step's forward and backward passes and its clip factor on the device
/// queue, before the update: what [`Trainer::queue_step`] applies at once and
/// [`Trainer::step_guarded`] looks at first.
struct Prepared<R: Runtime, E: FloatElem> {
    average: f32,
    norm_scale: f32,
    losses: Vec<Tensor<R, E>>,
    grads: crate::autograd::Grads<R, E>,
    scaling: Option<crate::train::optim::GradScale<R, E>>,
}

/// Accumulated gradients and each micro-batch's loss: what [`backward_passes`]
/// queues.
pub(crate) type Passes<R, E> = (crate::autograd::Grads<R, E>, Vec<Tensor<R, E>>);

/// A step's clip factor (none without gradients) and the multiplier of its
/// reported norm: what [`clip_scale`] queues.
pub(crate) type ClipScale<R, E> = (Option<crate::train::optim::GradScale<R, E>>, f32);

/// The forward and backward passes of every micro-batch, queued and summed:
/// the accumulated gradients (scaled by `loss_scale`, not averaged) and each
/// micro-batch's loss. Reads nothing from the device. `micro_batches` must not
/// be empty.
pub(crate) fn backward_passes<R: Runtime, E: FloatElem, T: TrainStep<R, E>>(
    task: &T,
    micro_batches: &[T::Batch],
    loss_scale: f32,
) -> Result<Passes<R, E>> {
    task.set_training(true);

    // Nothing in this function reads a device value until the whole step is on the
    // queue. That is deliberate and it is worth more than it looks: reading the
    // loss between the forward pass and the backward pass, as this used to, drains
    // the pipeline in the middle of every step, and reading the gradient norm to
    // decide a clip factor drains it again before the update. On a busy machine
    // those two stalls were the difference between the median step and the best
    // one. Both values are still reported — they are just read at the end, by
    // which point the work that produces them is already running.

    // The forward and backward passes run inside the matmul cast cache, so
    // a tensor that is a matmul operand several times in one step is cast
    // to the narrow type once per step instead of once per product.
    //
    // Rule: inside the scope, a tensor that has been a matmul operand must
    // not be written in place afterwards — a cached narrow copy would go
    // stale silently. Forward and backward satisfy this (activations are
    // never written in place, and gradients are accumulated before they
    // are consumed). The optimizer update stays OUTSIDE the scope: it
    // writes the weights in place, and a cached narrow copy of a weight
    // must never survive that.
    let (accumulated, losses) = crate::tensor::ops::matmul::with_cast_cache(
        CAST_CACHE_BYTES,
        || -> Result<(Option<crate::autograd::Grads<R, E>>, Vec<Tensor<R, E>>)> {
            let mut accumulated: Option<crate::autograd::Grads<R, E>> = None;
            let mut losses: Vec<Tensor<R, E>> = Vec::with_capacity(micro_batches.len());
            for batch in micro_batches {
                let _backward = crate::backend::tally_scope("backward");
                let loss = task.loss(batch)?;
                losses.push(loss.tensor().clone());
                let grads = if loss_scale == 1.0 {
                    loss.backward()?
                } else {
                    loss.mul_scalar(loss_scale).backward()?
                };
                accumulated = Some(match accumulated {
                    Some(mut acc) => {
                        acc.merge(grads)?;
                        acc
                    }
                    None => grads,
                });
            }
            Ok((accumulated, losses))
        },
    )?;
    let grads =
        accumulated.ok_or_else(|| Error::config("an optimizer step needs at least one batch"))?;
    Ok((grads, losses))
}

/// The clip factor of accumulated gradients and the multiplier of the reported
/// norm (see [`QueuedStep`]), queued. `average` is the micro-batch averaging
/// factor, one over the number of micro-batches the gradients sum.
pub(crate) fn clip_scale<R: Runtime, E: FloatElem>(
    config: &TrainerConfig,
    grads: &crate::autograd::Grads<R, E>,
    average: f32,
) -> Result<ClipScale<R, E>> {
    // Micro-batch averaging is folded into the same factor as the clip, so the
    // per-gradient rescale that used to apply it disappears too. The norm
    // reduction and the update are both charged to the optimizer region.
    let _opt_scope = crate::backend::tally_scope("optimizer");
    let loss_scale = config.loss_scale;
    // Under a loss scale the reduction unscales each gradient before
    // squaring it, so the clip is that of the unscaled loss.
    Ok(if loss_scale == 1.0 {
        (
            crate::train::optim::grad_scale(grads, config.max_grad_norm, average)?,
            average,
        )
    } else {
        (
            crate::train::optim::grad_scale_unscaled(
                grads,
                config.max_grad_norm,
                average / loss_scale,
            )?,
            1.0,
        )
    })
}

impl<R: Runtime, E: FloatElem> QueuedStep<R, E> {
    /// The 1-based optimizer step this is.
    pub fn step(&self) -> u64 {
        self.step
    }

    /// The `[1]` device scalars this step's [`StepInfo`] is computed from: each
    /// micro-batch's loss, then the gradients' sum of squares if there were any.
    pub fn scalars(&self) -> impl Iterator<Item = &Tensor<R, E>> {
        self.losses.iter().chain(self.sum_squares.as_ref())
    }

    fn scalar_count(&self) -> usize {
        self.losses.len() + usize::from(self.sum_squares.is_some())
    }

    /// The report, from the first value of each of [`QueuedStep::scalars`].
    fn info(&self, values: &[f32]) -> StepInfo {
        let (losses, sum_squares) = values.split_at(self.losses.len());
        StepInfo {
            step: self.step,
            loss: losses.iter().map(|loss| loss * self.average).sum(),
            learning_rate: self.learning_rate,
            // The reported norm is the one *before* clipping, as it always was: the
            // sum of squares this came from was reduced before the factor was applied.
            grad_norm: sum_squares
                .first()
                .map_or(0.0, |s| (s * self.norm_scale * self.norm_scale).sqrt()),
        }
    }
}

/// Drives optimization.
pub struct Trainer<R: Runtime, E: FloatElem, O: Optimizer<R, E>> {
    config: TrainerConfig,
    optimizer: O,
    step: u64,
    on_step: Option<StepCallback>,
    ema: Option<Ema<R, E>>,
    _marker: core::marker::PhantomData<(R, E)>,
}

impl<R: Runtime, E: FloatElem, O: Optimizer<R, E>> Trainer<R, E, O> {
    /// Build a trainer around an optimizer.
    pub fn new(config: TrainerConfig, optimizer: O) -> Self {
        Self {
            config,
            optimizer,
            step: 0,
            on_step: None,
            ema: None,
            _marker: core::marker::PhantomData,
        }
    }

    /// Register a callback invoked every `log_every` steps.
    pub fn on_step(mut self, callback: impl FnMut(&StepInfo) + 'static) -> Self {
        self.on_step = Some(Box::new(callback));
        self
    }

    /// Keep an exponential moving average of the weights, updated after every
    /// optimizer step — see [`Ema`]. Replaces any average already attached.
    ///
    /// Attaching one changes nothing about training: the losses, learning
    /// rates, gradient norms, weights and optimizer state are those of the same
    /// run without it, to the bit.
    pub fn with_ema(mut self, ema: Ema<R, E>) -> Self {
        self.ema = Some(ema);
        self
    }

    /// The moving average, if one is attached.
    pub fn ema(&self) -> Option<&Ema<R, E>> {
        self.ema.as_ref()
    }

    /// Mutable access to the moving average, to reset or restore it.
    pub fn ema_mut(&mut self) -> Option<&mut Ema<R, E>> {
        self.ema.as_mut()
    }

    /// Detach the moving average, e.g. to move it onto a trainer rebuilt from a
    /// checkpoint.
    pub fn take_ema(&mut self) -> Option<Ema<R, E>> {
        self.ema.take()
    }

    /// The optimizer.
    pub fn optimizer(&self) -> &O {
        &self.optimizer
    }

    /// Mutable access to the optimizer.
    pub fn optimizer_mut(&mut self) -> &mut O {
        &mut self.optimizer
    }

    /// Optimizer steps taken so far.
    pub fn step_count(&self) -> u64 {
        self.step
    }

    /// Set the step counter directly, e.g. after restoring a checkpoint so the
    /// schedule ([`TrainerConfig::schedule`]) resumes at the position it left
    /// off at rather than restarting at zero. Does not touch the optimizer's
    /// own counter — restore that separately through
    /// [`Optimizer::load_state_dict`], normally with the same value.
    pub fn set_step_count(&mut self, step: u64) {
        self.step = step;
    }

    /// Run one optimizer step over `micro_batches` accumulated micro-batches.
    ///
    /// With an [`Ema`] attached, its update is queued right after the
    /// optimizer's, before the step's reads. A step that fails before the
    /// optimizer runs (no batches, a refused loss) leaves the weights and the
    /// average untouched; one that fails after it leaves both unspecified.
    pub fn step<T: TrainStep<R, E>>(
        &mut self,
        task: &T,
        micro_batches: &[T::Batch],
    ) -> Result<StepInfo> {
        let queued = self.queue_step(task, micro_batches)?;
        Ok(self.read_steps(std::slice::from_ref(&queued))?[0])
    }

    /// [`Trainer::step`] up to the point where it reads: the whole step is on the
    /// device queue — the optimizer update and any [`Ema`] update included — and
    /// the step counter has advanced, but the loss and gradient norm are still
    /// device scalars.
    ///
    /// Each read is a fixed wait for the device (~1.4 ms on wgpu, whatever its
    /// size), so a loop taking several steps between looks at the numbers — PPO's
    /// epochs and minibatches — queues them all and hands them to
    /// [`Trainer::read_steps`] together, or reads [`QueuedStep::scalars`] with its
    /// own values and calls [`Trainer::report_steps`]. The `on_step` callback runs
    /// then, not here.
    pub fn queue_step<T: TrainStep<R, E>>(
        &mut self,
        task: &T,
        micro_batches: &[T::Batch],
    ) -> Result<QueuedStep<R, E>> {
        let prepared = self.gradients(task, micro_batches)?;
        self.apply(task, prepared)
    }

    /// [`Trainer::step`] that updates only when the step is usable: the losses
    /// and the gradients' sum of squares are read first, and if any of them is
    /// not finite nothing is updated, the step counter stays and `None` is
    /// returned. The caller decides what to do with the batch (compute it again
    /// in single precision, drop it).
    ///
    /// This is for the narrow matmul modes, where an operand beyond a 16-bit
    /// float's range turns a product into infinities; one such step applied
    /// makes every weight NaN for good. The price is one read between the
    /// backward pass and the update, which [`Trainer::queue_step`] avoids.
    pub fn step_guarded<T: TrainStep<R, E>>(
        &mut self,
        task: &T,
        micro_batches: &[T::Batch],
    ) -> Result<Option<StepInfo>> {
        let prepared = self.gradients(task, micro_batches)?;
        let scalars: Vec<&Tensor<R, E>> = prepared
            .losses
            .iter()
            .chain(prepared.scaling.as_ref().map(|s| &s.sum_squares))
            .collect();
        let (_, values) = crate::tensor::ops::index::read_all(&[], &scalars)?;
        let values: Vec<f32> = values.iter().map(|v| v[0]).collect();
        if values.iter().any(|v| !v.is_finite()) {
            return Ok(None);
        }
        let queued = self.apply(task, prepared)?;
        // The report is of values read before the update: the update's own
        // launches are checked here, as the read after it does in `step`.
        if let Some(loss) = queued.losses.first() {
            let updated: Vec<_> = task
                .parameters()
                .iter()
                .map(|param| param.value())
                .collect();
            crate::backend::check_buffers(
                loss.device(),
                updated.iter().map(|tensor| &tensor.handle),
            )?;
        }
        Ok(Some(
            self.report_steps(std::slice::from_ref(&queued), &values)[0],
        ))
    }

    /// The forward and backward passes of a step and its clip factor, queued.
    fn gradients<T: TrainStep<R, E>>(
        &self,
        task: &T,
        micro_batches: &[T::Batch],
    ) -> Result<Prepared<R, E>> {
        if micro_batches.is_empty() {
            return Err(Error::config("an optimizer step needs at least one batch"));
        }
        let average = 1.0 / micro_batches.len() as f32;
        let (grads, losses) = backward_passes(task, micro_batches, self.config.loss_scale)?;
        let (scaling, norm_scale) = clip_scale(&self.config, &grads, average)?;

        // Before the update, not after: an optimizer step applied to gradients
        // whose kernels never ran would overwrite the weights with garbage that a
        // later error could no longer undo.
        if let Some(loss) = losses.first() {
            let buffers = losses
                .iter()
                .chain(grads.iter().map(|(_, gradient)| gradient))
                .chain(scaling.as_ref().map(|s| &s.factor));
            crate::backend::check_buffers(loss.device(), buffers.map(|tensor| &tensor.handle))?;
        }
        Ok(Prepared {
            average,
            norm_scale,
            losses,
            grads,
            scaling,
        })
    }

    /// The optimizer update (and any [`Ema`] update) of a prepared step, queued.
    fn apply<T: TrainStep<R, E>>(
        &mut self,
        task: &T,
        prepared: Prepared<R, E>,
    ) -> Result<QueuedStep<R, E>> {
        let _opt_scope = crate::backend::tally_scope("optimizer");
        self.step += 1;
        let lr = self
            .config
            .schedule
            .at(self.config.learning_rate, self.step);
        self.optimizer.set_learning_rate(lr);
        self.optimizer.step_scaled(
            &task.parameters(),
            &prepared.grads,
            prepared.scaling.as_ref().map(|s| &s.factor),
        )?;
        drop(_opt_scope);
        if let Some(ema) = &mut self.ema {
            ema.update(self.step)?;
        }

        Ok(QueuedStep {
            step: self.step,
            learning_rate: lr,
            average: prepared.average,
            norm_scale: prepared.norm_scale,
            losses: prepared.losses,
            sum_squares: prepared.scaling.map(|s| s.sum_squares),
        })
    }

    /// Read the reports of steps [`Trainer::queue_step`] queued, oldest first,
    /// under one synchronisation, running the `on_step` callback for each.
    ///
    /// Returns a backend error if any loss or gradient norm buffer could not
    /// be produced.
    pub fn read_steps(&mut self, queued: &[QueuedStep<R, E>]) -> Result<Vec<StepInfo>> {
        let scalars: Vec<&Tensor<R, E>> = queued.iter().flat_map(QueuedStep::scalars).collect();
        let (_, values) = crate::tensor::ops::index::read_all(&[], &scalars)?;
        let values: Vec<f32> = values.iter().map(|v| v[0]).collect();
        Ok(self.report_steps(queued, &values))
    }

    /// The reports of `queued` from values the caller read itself: the first
    /// element of every tensor of each step's [`QueuedStep::scalars`], all steps
    /// concatenated in order. Runs the `on_step` callback for each step.
    ///
    /// # Panics
    ///
    /// If `values` is not exactly that many numbers.
    pub fn report_steps(&mut self, queued: &[QueuedStep<R, E>], values: &[f32]) -> Vec<StepInfo> {
        let wanted: usize = queued.iter().map(QueuedStep::scalar_count).sum();
        assert_eq!(
            values.len(),
            wanted,
            "report_steps needs one value per queued step scalar"
        );
        let mut rest = values;
        queued
            .iter()
            .map(|q| {
                let (mine, others) = rest.split_at(q.scalar_count());
                rest = others;
                let info = q.info(mine);
                if info.step.is_multiple_of(self.config.log_every)
                    && let Some(cb) = &mut self.on_step
                {
                    cb(&info);
                }
                info
            })
            .collect()
    }

    /// Consume batches until they run out or `max_steps` is reached.
    pub fn fit<T: TrainStep<R, E>>(
        &mut self,
        task: &T,
        batches: impl IntoIterator<Item = T::Batch>,
    ) -> Result<TrainReport> {
        let accumulation = self.config.grad_accumulation as usize;
        let mut report = TrainReport::default();
        let mut pending: Vec<T::Batch> = Vec::with_capacity(accumulation);

        for batch in batches {
            pending.push(batch);
            if pending.len() < accumulation {
                continue;
            }
            let info = self.step(task, &pending)?;
            pending.clear();
            report.steps = info.step;
            report.final_loss = info.loss;
            report.losses.push(info.loss);
            if let Some(max) = self.config.max_steps
                && self.step >= max
            {
                return Ok(report);
            }
        }
        // A trailing partial accumulation window still deserves a step.
        if !pending.is_empty() {
            let info = self.step(task, &pending)?;
            report.steps = info.step;
            report.final_loss = info.loss;
            report.losses.push(info.loss);
        }
        Ok(report)
    }

    /// Mean loss over batches, with no gradient tracking.
    pub fn evaluate<T: TrainStep<R, E>>(
        &self,
        task: &T,
        batches: impl IntoIterator<Item = T::Batch>,
    ) -> Result<f32> {
        // Leave the task in eval mode; `step` turns training back on when it runs.
        task.set_training(false);
        let mut total = 0.0f32;
        let mut count = 0usize;
        for batch in batches {
            total += task.loss(&batch)?.try_to_f32()?[0];
            count += 1;
        }
        Ok(if count == 0 {
            0.0
        } else {
            total / count as f32
        })
    }
}
