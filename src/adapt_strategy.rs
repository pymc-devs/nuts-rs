//! Orchestrate the tuning schedule that jointly adapts step size and mass matrix during warmup.

use std::{fmt::Debug, marker::PhantomData};

use nuts_derive::Storable;
use nuts_storable::{HasDims, Storable};
use rand::Rng;
use serde::{Deserialize, Serialize};

use super::stepsize::AcceptanceRateCollector;
use super::stepsize::{StepSizeSettings, Strategy as StepSizeStrategy};
use crate::dynamics::{
    DivergenceInfo, Hamiltonian, KineticEnergyKind, Point, State, TransformedHamiltonian,
    TransformedPoint,
};
use crate::transform::MassMatrixAdaptStrategy;
use crate::{
    NutsError,
    chain::AdaptStrategy,
    math::Math,
    nuts::{Collector, NutsOptions, StepInfo},
    sampler_stats::{SamplerStats, StatsDims},
    walnuts::WalnutsOptions,
    warmup::{DynamicsOptions, WarmupPhase, WarmupSchedule, set_phase_settings},
};

pub struct GlobalStrategy<M: Math, A: MassMatrixAdaptStrategy<M>> {
    step_size: StepSizeStrategy,
    mass_matrix_adapt: A,
    options: EuclideanAdaptOptions<A::Options>,
    schedule: WarmupSchedule,
    tuning: bool,
    has_initial_mass_matrix: bool,
    last_update: u64,
    // Current target window size for the main (non-early) phase; grows after each switch.
    current_window_size: u64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(default)]
pub struct EuclideanAdaptOptions<S: Debug + Default> {
    pub step_size_settings: StepSizeSettings,
    pub mass_matrix_options: S,
    pub early_window: f64,
    pub step_size_window: f64,
    /// Initial window size for the main (non-early) mass-matrix adaptation phase.
    pub mass_matrix_switch_freq: u64,
    pub early_mass_matrix_switch_freq: u64,
    pub mass_matrix_update_freq: u64,
    /// Multiplicative growth factor applied to the window size after each switch in the
    /// main phase. 1.0 means constant windows (old behaviour). Must be >= 1.0.
    pub mass_matrix_window_growth: f64,
    /// Selects the kinetic-energy form and the corresponding integrator.
    ///
    /// - [`KineticEnergyKind::Euclidean`]: standard leapfrog (default for most settings).
    /// - [`KineticEnergyKind::ExactNormal`]: geodesic leapfrog exact for a standard-normal
    ///   potential.
    /// - [`KineticEnergyKind::Microcanonical`]: isokinetic ESH-dynamics leapfrog (microcanonical
    ///   HMC); momentum is constrained to the unit sphere.
    ///
    /// MCLMC uses its own `trajectory_kind`, and requires the default here.
    pub trajectory_kind: KineticEnergyKind,
    /// If set, used instead of `trajectory_kind` in the early warmup phase
    /// (see [`WarmupPhase::Early`]). For instance, ExactNormal dynamics
    /// assume that the transformed posterior is close to a standard normal,
    /// which is not the case before the first mass matrix updates. Not
    /// supported with MCLMC.
    pub early_trajectory_kind: Option<KineticEnergyKind>,
    /// Soft clipping for gradients. None by default.
    pub gradient_clipping: Option<f64>,
    /// If set, used instead of `gradient_clipping` in the early warmup phase.
    /// Far from the typical set, gradients can be huge, and clipping keeps
    /// the first steps from shooting off. `1e6` by default.
    pub early_gradient_clipping: Option<f64>,
    /// Use WALNUTS (within-orbit adaptive step sizes) instead of plain NUTS.
    ///
    /// Each leapfrog step of the NUTS trajectory is split into smaller steps if
    /// needed to keep the energy error below `max_energy_error`. The step size
    /// is then adapted to the energy error of the unsplit steps. Not supported
    /// with [`KineticEnergyKind::Microcanonical`] or MCLMC.
    pub walnuts: Option<WalnutsOptions>,
}

impl<S: Debug + Default> EuclideanAdaptOptions<S> {
    pub(crate) fn validate(&self) -> anyhow::Result<()> {
        self.step_size_settings.validate()?;
        if !(0.0..1.0).contains(&self.early_window) {
            anyhow::bail!(
                "early_window must be at least 0 and smaller than 1, got {}",
                self.early_window
            );
        }
        if !(0.0..=1.0).contains(&self.step_size_window) {
            anyhow::bail!(
                "step_size_window must be between 0 and 1, got {}",
                self.step_size_window
            );
        }
        self.validate_dynamics()?;
        if !(self.mass_matrix_window_growth.is_finite() && self.mass_matrix_window_growth >= 1.0) {
            anyhow::bail!(
                "mass_matrix_window_growth must be at least 1, got {}",
                self.mass_matrix_window_growth
            );
        }
        Ok(())
    }
}

impl<S: Debug + Default> Default for EuclideanAdaptOptions<S> {
    fn default() -> Self {
        Self {
            step_size_settings: StepSizeSettings::default(),
            mass_matrix_options: S::default(),
            early_window: 0.3,
            step_size_window: 0.15,
            mass_matrix_switch_freq: 80,
            early_mass_matrix_switch_freq: 10,
            mass_matrix_update_freq: 1,
            mass_matrix_window_growth: 1.5,
            trajectory_kind: KineticEnergyKind::default(),
            early_trajectory_kind: None,
            gradient_clipping: None,
            early_gradient_clipping: Some(1e6),
            walnuts: None,
        }
    }
}

impl<S: Debug + Default> DynamicsOptions for EuclideanAdaptOptions<S> {
    fn trajectory_kind(&self) -> KineticEnergyKind {
        self.trajectory_kind
    }

    fn early_trajectory_kind(&self) -> Option<KineticEnergyKind> {
        self.early_trajectory_kind
    }

    fn gradient_clipping(&self) -> Option<f64> {
        self.gradient_clipping
    }

    fn early_gradient_clipping(&self) -> Option<f64> {
        self.early_gradient_clipping
    }

    fn walnuts(&self) -> Option<WalnutsOptions> {
        self.walnuts
    }
}

impl<M: Math, A: MassMatrixAdaptStrategy<M>> GlobalStrategy<M, A> {
    pub(crate) fn frozen_options(&self) -> EuclideanAdaptOptions<A::Options> {
        EuclideanAdaptOptions {
            step_size_settings: self.step_size.frozen_settings(),
            mass_matrix_options: self.options.mass_matrix_options,
            trajectory_kind: self.options.trajectory_kind,
            gradient_clipping: self.options.gradient_clipping,
            ..Default::default()
        }
    }

    /// Adaptation in the early and main phases.
    #[allow(clippy::too_many_arguments)]
    fn adapt_mass_matrix<R: Rng + ?Sized>(
        &mut self,
        math: &mut M,
        options: &mut NutsOptions,
        hamiltonian: &mut TransformedHamiltonian<M, A::Transformation>,
        draw: u64,
        collector: &<Self as AdaptStrategy<M>>::Collector,
        state: &State<M, TransformedPoint<M>>,
        rng: &mut R,
    ) -> Result<(), NutsError> {
        let phase = self.schedule.phase(draw);
        let is_early = phase == WarmupPhase::Early;

        self.step_size
            .update_min_micro_steps(self.options.walnuts.as_ref(), options);

        // At the transition from early to main phase, seed current_window_size as the
        // maximum of the configured initial size and the background count already
        // accumulated, so we never shrink the window.
        if phase == WarmupPhase::Main && self.schedule.is_phase_start(draw) {
            self.current_window_size = self
                .current_window_size
                .max(self.mass_matrix_adapt.background_count());
        }

        let switch_freq = if is_early {
            self.options.early_mass_matrix_switch_freq
        } else {
            self.current_window_size
        };

        self.mass_matrix_adapt
            .update_estimators(math, &collector.collector2);
        // We only switch if we have switch_freq draws in the background estimate,
        // and if the number of remaining mass matrix steps is larger than
        // the switch frequency.
        let could_switch = self.mass_matrix_adapt.background_count() >= switch_freq;
        // For the main phase: after switching, the *next* window will be larger, so
        // we must look ahead using that next size to decide whether there is
        // still room for another full window before the step-size window.
        let next_window_size = if is_early {
            self.options.early_mass_matrix_switch_freq
        } else {
            (self.current_window_size + 1).max(
                (self.current_window_size as f64 * self.options.mass_matrix_window_growth).round()
                    as u64,
            )
        };
        let no_room_for_window = next_window_size + draw > self.schedule.final_start;

        let mut force_update = false;
        if could_switch && !no_room_for_window {
            self.mass_matrix_adapt.switch(math);
            force_update = true;
            // Grow the window for the next main-phase switch.
            if !is_early {
                self.current_window_size = next_window_size;
            }
        }

        let did_change =
            if force_update | (draw - self.last_update >= self.options.mass_matrix_update_freq) {
                self.mass_matrix_adapt
                    .adapt(math, hamiltonian.transformation_mut())
            } else {
                false
            };

        if did_change {
            self.last_update = draw;
        }

        if no_room_for_window {
            self.step_size.update_estimator_late();
        } else {
            self.step_size.update_estimator_early();
        }

        // First time we change the mass matrix
        if did_change & self.has_initial_mass_matrix {
            self.has_initial_mass_matrix = false;
            let position = math.box_array(state.point().position());
            self.step_size
                .init(math, options, hamiltonian, &position, rng)?;
        } else {
            // Only the last tuning draw if there is no final step size window.
            let is_last = self.schedule.is_last_tuning_draw(draw);
            self.step_size.update_stepsize(rng, hamiltonian, is_last)
        }
        Ok(())
    }
}

impl<M: Math, A: MassMatrixAdaptStrategy<M>> AdaptStrategy<M> for GlobalStrategy<M, A> {
    type Hamiltonian = TransformedHamiltonian<M, A::Transformation>;
    type Collector =
        CombinedCollector<M, TransformedPoint<M>, AcceptanceRateCollector, A::Collector>;
    type Options = EuclideanAdaptOptions<A::Options>;

    fn new(math: &mut M, options: Self::Options, num_tune: u64, chain: u64) -> Self {
        let num_tune_f = num_tune as f64;
        let step_size_window = (options.step_size_window * num_tune_f) as u64;
        let early_end = (options.early_window * num_tune_f) as u64;
        let final_second_step_size = num_tune.saturating_sub(step_size_window);

        // Guaranteed by `EuclideanAdaptOptions::validate`. Without tuning the windows are
        // never used, because `adapt` stops adapting from the first draw.
        debug_assert!(num_tune == 0 || early_end < num_tune);
        debug_assert!(options.mass_matrix_window_growth >= 1.0);

        Self {
            step_size: StepSizeStrategy::new(options.step_size_settings, options.walnuts.is_none()),
            mass_matrix_adapt: A::new(math, options.mass_matrix_options, num_tune, chain),
            options,
            schedule: WarmupSchedule {
                early_end,
                final_start: final_second_step_size,
                num_tune,
            },
            tuning: true,
            has_initial_mass_matrix: true,
            last_update: 0,
            current_window_size: options.mass_matrix_switch_freq,
        }
    }

    fn init<R: Rng + ?Sized>(
        &mut self,
        math: &mut M,
        options: &mut NutsOptions,
        hamiltonian: &mut Self::Hamiltonian,
        position: &[f64],
        rng: &mut R,
    ) -> Result<(), NutsError> {
        // The initial step size search should already use the settings of
        // the first draw.
        set_phase_settings(self.schedule.phase(0), &self.options, options, hamiltonian);
        let state = hamiltonian.init_state_untransformed(math, position)?;
        self.mass_matrix_adapt.init(
            math,
            options,
            hamiltonian.transformation_mut(),
            state.point(),
            rng,
        )?;
        self.step_size
            .init(math, options, hamiltonian, position, rng)?;
        Ok(())
    }

    fn adapt<R: Rng + ?Sized>(
        &mut self,
        math: &mut M,
        options: &mut NutsOptions,
        hamiltonian: &mut Self::Hamiltonian,
        draw: u64,
        collector: &Self::Collector,
        state: &State<M, TransformedPoint<M>>,
        rng: &mut R,
    ) -> Result<(), NutsError> {
        self.step_size.update(&collector.collector1);

        match self.schedule.phase(draw) {
            WarmupPhase::Early | WarmupPhase::Main => {
                self.adapt_mass_matrix(math, options, hamiltonian, draw, collector, state, rng)?;
            }
            WarmupPhase::FinalStepSize => {
                self.step_size.update_estimator_late();
                let is_last = self.schedule.is_last_tuning_draw(draw);
                self.step_size.update_stepsize(rng, hamiltonian, is_last);
            }
            WarmupPhase::Sampling => {
                // Needed for step size jitter
                self.step_size.update_stepsize(rng, hamiltonian, true);
                self.tuning = false;
            }
        }
        if self.schedule.is_phase_end(draw) {
            set_phase_settings(
                self.schedule.phase(draw + 1),
                &self.options,
                options,
                hamiltonian,
            );
        }
        Ok(())
    }

    fn new_collector(&self, math: &mut M) -> Self::Collector {
        Self::Collector::new(
            self.step_size.new_collector(),
            self.mass_matrix_adapt.new_collector(math),
        )
    }

    fn is_tuning(&self) -> bool {
        self.tuning
    }

    fn phase(&self, draw: u64) -> WarmupPhase {
        self.schedule.phase(draw)
    }

    fn last_num_steps(&self) -> u64 {
        self.step_size.last_n_steps
    }

    fn last_num_gradients(&self) -> u64 {
        self.step_size.last_n_gradients
    }
}

#[derive(Debug, Storable)]
pub struct GlobalStrategyStats<P: HasDims, S: Storable<P>, M: Storable<P>> {
    #[storable(flatten)]
    pub step_size: S,
    #[storable(flatten)]
    pub mass_matrix: M,
    pub tuning: bool,
    #[storable(ignore)]
    _phantom: std::marker::PhantomData<fn() -> P>,
}

#[derive(Debug)]
pub struct GlobalStrategyStatsOptions<M: Math, A: MassMatrixAdaptStrategy<M>> {
    pub step_size: (),
    pub mass_matrix: A::StatsOptions,
}

impl<M: Math, A: MassMatrixAdaptStrategy<M>> Clone for GlobalStrategyStatsOptions<M, A> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<M: Math, A: MassMatrixAdaptStrategy<M>> Copy for GlobalStrategyStatsOptions<M, A> {}

impl<M: Math, A> SamplerStats<M> for GlobalStrategy<M, A>
where
    A: MassMatrixAdaptStrategy<M>,
{
    type Stats =
        GlobalStrategyStats<StatsDims, <StepSizeStrategy as SamplerStats<M>>::Stats, A::Stats>;
    type StatsOptions = GlobalStrategyStatsOptions<M, A>;

    fn extract_stats(&self, math: &mut M, opt: Self::StatsOptions) -> Self::Stats {
        GlobalStrategyStats {
            step_size: {
                let _: () = opt.step_size;
                self.step_size.extract_stats(math, ())
            },
            mass_matrix: self.mass_matrix_adapt.extract_stats(math, opt.mass_matrix),
            tuning: self.tuning,
            _phantom: PhantomData,
        }
    }
}

pub struct CombinedCollector<M, P, C1, C2>
where
    M: Math,
    P: Point<M>,
    C1: Collector<M, P>,
    C2: Collector<M, P>,
{
    pub collector1: C1,
    pub collector2: C2,
    _phantom: PhantomData<M>,
    _phantom2: PhantomData<P>,
}

impl<M, P, C1, C2> CombinedCollector<M, P, C1, C2>
where
    M: Math,
    P: Point<M>,
    C1: Collector<M, P>,
    C2: Collector<M, P>,
{
    pub fn new(collector1: C1, collector2: C2) -> Self {
        CombinedCollector {
            collector1,
            collector2,
            _phantom: PhantomData,
            _phantom2: PhantomData,
        }
    }
}

impl<M, P, C1, C2> Collector<M, P> for CombinedCollector<M, P, C1, C2>
where
    M: Math,
    P: Point<M>,
    C1: Collector<M, P>,
    C2: Collector<M, P>,
{
    fn register_leapfrog(
        &mut self,
        math: &mut M,
        start: &State<M, P>,
        end: &State<M, P>,
        divergence_info: Option<&DivergenceInfo>,
        step: &StepInfo,
    ) {
        self.collector1
            .register_leapfrog(math, start, end, divergence_info, step);
        self.collector2
            .register_leapfrog(math, start, end, divergence_info, step);
    }

    fn register_draw(&mut self, math: &mut M, state: &State<M, P>, info: &crate::nuts::SampleInfo) {
        self.collector1.register_draw(math, state, info);
        self.collector2.register_draw(math, state, info);
    }

    fn register_init(
        &mut self,
        math: &mut M,
        state: &State<M, P>,
        options: &crate::nuts::NutsOptions,
    ) {
        self.collector1.register_init(math, state, options);
        self.collector2.register_init(math, state, options);
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::math::test_logps::NormalLogp;
    use crate::{
        Chain, DiagAdaptExpSettings,
        chain::{NutsChain, StatOptions},
        dynamics::{
            DivergenceStatsOptions, KineticEnergyKind, TransformedHamiltonian,
            TransformedPointStatsOptions,
        },
        math::CpuMath,
        transform::{DiagAdaptStrategy, DiagMassMatrix},
    };

    #[test]
    fn instanciate_adaptive_sampler() {
        let ndim = 10;
        let func = NormalLogp::new(ndim, 30.);
        let mut math = CpuMath::new(func);
        let num_tune = 100;
        let options = EuclideanAdaptOptions::<DiagAdaptExpSettings>::default();
        let strategy =
            GlobalStrategy::<_, DiagAdaptStrategy<_>>::new(&mut math, options, num_tune, 0u64);

        let mass_matrix = DiagMassMatrix::new(&mut math, true);

        let hamiltonian: TransformedHamiltonian<_, DiagMassMatrix<CpuMath<NormalLogp>>> =
            TransformedHamiltonian::new(&mut math, mass_matrix, KineticEnergyKind::Euclidean, None);

        let options = NutsOptions {
            maxdepth: 10u64,
            mindepth: 0,
            check_turning: true,
            target_integration_time: None,
            extra_doublings: 0,
            max_energy_error: 1000.0,
            max_leapfrog_steps: None,
            walnuts: None,
        };

        let rng = {
            use rand::SeedableRng;
            rand::rngs::StdRng::seed_from_u64(42)
        };
        let chain = 0u64;

        let stats_options = StatOptions {
            adapt: GlobalStrategyStatsOptions {
                step_size: (),
                mass_matrix: (),
            },
            hamiltonian: -1i64,
            point: TransformedPointStatsOptions {
                store_gradient: true,
                store_unconstrained: true,
                store_transformed: false,
            },
            divergence: DivergenceStatsOptions {
                store_divergences: true,
            },
        };

        let mut sampler = NutsChain::new(
            math,
            hamiltonian,
            strategy,
            options,
            rng,
            chain,
            stats_options,
        );
        sampler.set_position(&vec![1.5f64; ndim]).unwrap();
        for _ in 0..200 {
            sampler.draw().unwrap();
        }

        // Check that we arrive at 3
        let (last_position, _, _, prog) = sampler.expanded_draw().unwrap();
        dbg!(&last_position);
        for p in last_position {
            assert!((p - 30.).abs() < 5.0);
        }
        assert!(!prog.diverging);
    }
}
