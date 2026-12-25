use anyhow::{Result, ensure};
use rand::rngs::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use super::AdaptStrategy;
use crate::{
    DiagNutsChain, DiagNutsSettings, Math, StepSizeAdaptMethod, WarmupPhase,
    dynamics::{Hamiltonian, PointCheckpoint},
    transform::DiagMassMatrixCheckpoint,
};

const CHECKPOINT_VERSION: u32 = 1;

/// Serializable continuation for a diagonal NUTS chain after warmup.
///
/// Restore with the same deterministic target, math backend and compatible
/// sampler build. The caller is responsible for identifying the model and
/// persisting any model-owned state. A checkpoint contains the sampler RNG
/// state and cached model evaluations, so treat it like the associated trace.
///
/// See the [checkpoint guide](crate#checkpointing-a-diagonal-nuts-chain) for
/// a file round trip and the requirements for exact continuation.
#[derive(Serialize, Deserialize)]
pub struct DiagNutsCheckpoint {
    version: u32,
    settings: DiagNutsSettings,
    chain: u64,
    next_draw: u64,
    rng: Vec<u8>,
    step_size: f64,
    last_reported_transform: i64,
    transform: DiagMassMatrixCheckpoint,
    point: PointCheckpoint,
}

impl<M: Math> DiagNutsChain<M> {
    /// Capture continuation from a completed draw at or after the end of warmup.
    ///
    /// Supported for plain diagonal NUTS with finite settings. Call after
    /// a successful `draw` or `expanded_draw` so that any RNG consumed by
    /// point expansion is included.
    pub fn checkpoint(&self) -> Result<DiagNutsCheckpoint> {
        ensure!(
            self.options.walnuts.is_none(),
            "WALNUTS checkpoints are unsupported"
        );
        ensure!(
            self.at_draw_boundary && self.strategy.phase(self.draw_count) == WarmupPhase::Sampling,
            "checkpoint requires a completed draw at or after the end of warmup"
        );
        let settings = DiagNutsSettings {
            num_tune: 0,
            maxdepth: self.options.maxdepth,
            mindepth: self.options.mindepth,
            check_turning: self.options.check_turning,
            target_integration_time: self.options.target_integration_time,
            extra_doublings: self.options.extra_doublings,
            max_energy_error: self.options.max_energy_error,
            max_leapfrog_steps: self.options.max_leapfrog_steps,
            store_gradient: self.stats_options.point.store_gradient,
            store_unconstrained: self.stats_options.point.store_unconstrained,
            store_transformed: self.stats_options.point.store_transformed,
            store_divergences: self.stats_options.divergence.store_divergences,
            adapt_options: self.strategy.frozen_options(),
            ..Default::default()
        };
        let mut math = self.math.try_borrow_mut()?;
        let checkpoint = DiagNutsCheckpoint {
            version: CHECKPOINT_VERSION,
            settings,
            chain: self.chain,
            next_draw: self.draw_count,
            rng: self.rng.serialize_state().to_vec(),
            step_size: self.hamiltonian.step_size(),
            last_reported_transform: self.stats_options.hamiltonian,
            transform: self.hamiltonian.transformation().checkpoint(&mut *math),
            point: self.state.point().checkpoint(&mut *math),
        };
        checkpoint.validate(math.dim())?;
        Ok(checkpoint)
    }
}

impl DiagNutsCheckpoint {
    /// Restore the next draw of the same chain. The supplied target must
    /// match the one that produced the checkpoint. Begin with `draw` or
    /// `expanded_draw` to continue sampling and obtain fresh statistics.
    pub fn restore<M: Math>(&self, math: M) -> Result<DiagNutsChain<M>> {
        self.validate(math.dim())?;
        let rng = self.rng.as_slice().try_into()?;
        let mut chain = self
            .settings
            .new_chain_with_rng(self.chain, math, || ChaCha8Rng::deserialize_state(rng))?;
        let math = chain.math.get_mut();
        chain
            .hamiltonian
            .transformation_mut()
            .restore(math, &self.transform);
        chain
            .state
            .try_point_mut()
            .expect("fresh state has a single owner")
            .restore(math, &self.point);
        *chain.hamiltonian.step_size_mut() = self.step_size;
        chain.stats_options.hamiltonian = self.last_reported_transform;
        chain.draw_count = self.next_draw;
        chain.at_draw_boundary = true;
        Ok(chain)
    }

    fn validate(&self, dim: usize) -> Result<()> {
        ensure!(
            self.version == CHECKPOINT_VERSION,
            "unsupported NUTS checkpoint version"
        );
        ensure!(
            self.next_draw > 0
                && self.next_draw < u64::MAX
                && self.settings.num_tune == 0
                && self.settings.adapt_options.walnuts.is_none()
                && matches!(
                    self.settings
                        .adapt_options
                        .step_size_settings
                        .adapt_options
                        .method,
                    StepSizeAdaptMethod::Fixed(_)
                ),
            "checkpoint must describe a frozen diagonal NUTS chain"
        );
        ensure!(
            self.step_size.is_finite()
                && self.step_size > 0.0
                && self.settings.max_energy_error.is_finite()
                && self
                    .settings
                    .target_integration_time
                    .is_none_or(|t| t.is_finite() && t > 0.0)
                && self
                    .settings
                    .adapt_options
                    .gradient_clipping
                    .is_none_or(|c| c.is_finite() && c > 0.0),
            "invalid step size, energy threshold, integration time or gradient clipping"
        );
        self.transform.validate(dim)?;
        self.point.validate(dim)?;
        Ok(())
    }
}
