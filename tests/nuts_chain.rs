use std::{cell::Cell, collections::HashMap};

use anyhow::Result;
use nuts_rs::{
    Chain, CpuLogpFunc, CpuMath, CpuMathError, DiagNutsCheckpoint, DiagNutsSettings,
    DivergenceKind, HasDims, LogpError, NutsError, Settings, StepSizeAdaptMethod, Storable,
    WalnutsOptions,
};
use rand::{Rng, RngExt, SeedableRng, rngs::StdRng};

#[derive(Default)]
struct Normal {
    failure: Cell<Option<EvaluationError>>,
}

#[derive(Debug, Clone, Copy, thiserror::Error)]
enum EvaluationError {
    #[error("solver failed")]
    Recoverable,
    #[error("target failed")]
    Fatal,
}

impl LogpError for EvaluationError {
    fn is_recoverable(&self) -> bool {
        matches!(self, Self::Recoverable)
    }
}

impl HasDims for &Normal {
    fn dim_sizes(&self) -> HashMap<String, u64> {
        HashMap::from([("unconstrained_parameter".into(), 2)])
    }
}

impl CpuLogpFunc for &Normal {
    type LogpError = EvaluationError;
    type FlowParameters = ();
    type ExpandedVector = Vec<f64>;

    fn dim(&self) -> usize {
        2
    }

    fn logp(&mut self, position: &[f64], gradient: &mut [f64]) -> Result<f64, EvaluationError> {
        if let Some(failure) = self.failure.get() {
            return Err(failure);
        }
        gradient[0] = -position[0];
        gradient[1] = -3.0 * position[1];
        Ok(0.5 * (gradient[0] * position[0] + gradient[1] * position[1]))
    }

    fn expand_vector<R: Rng + ?Sized>(
        &mut self,
        rng: &mut R,
        position: &[f64],
    ) -> Result<Vec<f64>, CpuMathError> {
        let mut value = position.to_vec();
        value[0] += rng.random::<f64>();
        Ok(value)
    }
}

#[test]
fn stationary_starts_use_valid_geometry() -> Result<()> {
    let model = Normal::default();
    let settings = DiagNutsSettings::default();
    let mut rng = StdRng::seed_from_u64(20);
    for start in [[0.0, 0.0], [0.0, 1.0]] {
        let mut chain = settings.new_chain(0, CpuMath::new(&model), &mut rng)?;
        chain.set_position(&start)?;
        let (sample, _, stats, _) = chain.expanded_draw()?;
        assert!(sample.iter().all(|x| x.is_finite()));
        assert!(stats.hamiltonian.step_size.is_finite());
        assert!(stats.hamiltonian.step_size > 1e-4);
    }
    let mut chain = settings.new_chain(0, CpuMath::new(&model), &mut rng)?;
    let error = chain.set_position(&[f64::NAN, 0.0]).unwrap_err();
    assert!(matches!(
        error.downcast_ref::<NutsError>(),
        Some(NutsError::BadInitGrad(_))
    ));
    Ok(())
}

#[test]
fn callback_failures_are_distinct_from_energy_divergences() -> Result<()> {
    let model = Normal::default();
    let mut settings = DiagNutsSettings {
        max_energy_error: 1e-12,
        num_tune: 0,
        ..Default::default()
    };
    let step = &mut settings.adapt_options.step_size_settings;
    step.adapt_options.method = StepSizeAdaptMethod::Fixed(0.5);
    step.jitter = None;
    let mut rng = StdRng::seed_from_u64(8);
    let mut chain = settings.new_chain(7, CpuMath::new(&model), &mut rng)?;
    let start = [0.0, 0.0];
    chain.set_position(&start)?;
    model.failure.set(Some(EvaluationError::Recoverable));
    let (sample, _, stats, progress) = chain.expanded_draw()?;
    assert_eq!(&*sample, &start);
    assert!(progress.diverging);
    assert_eq!(
        progress.divergence_kind,
        Some(DivergenceKind::RecoverableLogpError)
    );
    assert_eq!(
        stats.divergence.divergence_kind.as_deref(),
        Some("recoverable_logp_error")
    );
    assert!(stats.divergence.divergence_energy_error.is_none());

    model.failure.set(None);
    let (_, _, stats, progress) = chain.expanded_draw()?;
    assert_eq!(progress.divergence_kind, Some(DivergenceKind::EnergyError));
    assert_eq!(
        stats.divergence.divergence_kind.as_deref(),
        Some("energy_error")
    );
    assert!(stats.divergence.divergence_energy_error.is_some());

    model.failure.set(Some(EvaluationError::Fatal));
    let error = chain.draw().unwrap_err();
    assert!(matches!(
        error.downcast_ref::<NutsError>(),
        Some(NutsError::LogpFailure(cause))
            if matches!(cause.downcast_ref::<EvaluationError>(), Some(EvaluationError::Fatal))
    ));
    assert!(chain.checkpoint().is_err());
    Ok(())
}

#[test]
fn json_checkpoint_continues_the_same_draws_and_statistics() -> Result<()> {
    let model = Normal::default();
    let settings = DiagNutsSettings {
        num_tune: 100,
        store_gradient: true,
        store_transformed: true,
        ..Default::default()
    };
    let mut rng = StdRng::seed_from_u64(42);
    let mut chain = settings.new_chain(3, CpuMath::new(&model), &mut rng)?;
    assert!(chain.checkpoint().is_err());
    chain.set_position(&[0.2, 0.4])?;
    chain.expanded_draw()?;
    assert!(chain.checkpoint().is_err());
    for _ in 1..settings.num_tune {
        chain.expanded_draw()?;
    }
    // Exercise both the warmup boundary and a later retained boundary.
    for next_draw in [settings.num_tune, settings.num_tune + 20] {
        let bytes = serde_json::to_vec(&chain.checkpoint()?)?;
        let checkpoint: DiagNutsCheckpoint = serde_json::from_slice(&bytes)?;
        let mut resumed = checkpoint.restore(CpuMath::new(&model))?;
        for draw in next_draw..next_draw + 20 {
            let (a, mut expanded_a, stats_a, progress_a) = chain.expanded_draw()?;
            let (b, mut expanded_b, stats_b, progress_b) = resumed.expanded_draw()?;
            assert!(a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()));
            assert_eq!(
                expanded_a.get_all(&*chain.math()),
                expanded_b.get_all(&*resumed.math())
            );
            assert_eq!(progress_b.chain, 3);
            assert_eq!(progress_b.draw, draw);
            assert_eq!(
                progress_a.step_size.to_bits(),
                progress_b.step_size.to_bits()
            );
            assert_eq!(stats_a.warmup_phase, stats_b.warmup_phase);
            assert_eq!(stats_a.depth, stats_b.depth);
            assert_eq!(
                stats_a.divergence.divergence_kind,
                stats_b.divergence.divergence_kind
            );
            assert_eq!(
                stats_a.point.energy.to_bits(),
                stats_b.point.energy.to_bits()
            );
            assert_eq!(
                stats_a.point.transformed_gradient,
                stats_b.point.transformed_gradient
            );
            assert_eq!(
                stats_a.adapt.step_size.step_size_bar.to_bits(),
                stats_b.adapt.step_size.step_size_bar.to_bits()
            );
            assert_eq!(
                stats_a.hamiltonian.transformation.transformation_update_id,
                stats_b.hamiltonian.transformation.transformation_update_id
            );
        }
    }
    Ok(())
}

#[test]
fn unsupported_and_corrupt_checkpoints_fail() -> Result<()> {
    let model = Normal::default();
    let mut rng = StdRng::seed_from_u64(29);
    let mut settings = DiagNutsSettings {
        num_tune: 0,
        ..Default::default()
    };
    let mut chain = settings.new_chain(0, CpuMath::new(&model), &mut rng)?;
    chain.set_position(&[0.2, 0.4])?;
    chain.draw()?;
    let json = serde_json::to_value(chain.checkpoint()?)?;
    for (field, value) in [
        ("version", serde_json::json!(99)),
        ("rng", serde_json::json!([])),
        ("step_size", serde_json::json!(-1.0)),
        ("point", {
            let mut point = json["point"].clone();
            point["transformed_gradient"] = serde_json::json!([0.5]);
            point
        }),
    ] {
        let mut invalid = json.clone();
        invalid[field] = value;
        let checkpoint: DiagNutsCheckpoint = serde_json::from_value(invalid)?;
        assert!(checkpoint.restore(CpuMath::new(&model)).is_err(), "{field}");
    }

    settings.adapt_options.walnuts = Some(WalnutsOptions::default());
    let mut chain = settings.new_chain(0, CpuMath::new(&model), &mut rng)?;
    chain.set_position(&[0.2, 0.4])?;
    chain.draw()?;
    assert!(chain.checkpoint().is_err());
    Ok(())
}
