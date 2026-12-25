use std::{cell::Cell, collections::HashMap, rc::Rc, sync::Arc, time::Duration};

use anyhow::Result;
use nuts_rs::{
    Chain, CpuLogpFunc, CpuMath, CpuMathError, DiagNutsCheckpoint, DiagNutsSettings,
    DivergenceKind, HasDims, HashMapConfig, HashMapValue, InitPositionError, LogpError, Model,
    NutsError, Sampler, SamplerWaitResult, Settings, StepSizeAdaptMethod, Storable, WalnutsOptions,
};
use rand::{Rng, RngExt, SeedableRng, rngs::StdRng};

#[derive(Clone, Default)]
struct Normal {
    failure: Rc<Cell<Option<EvaluationError>>>,
    reject_positive: bool,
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

impl HasDims for Normal {
    fn dim_sizes(&self) -> HashMap<String, u64> {
        HashMap::from([("unconstrained_parameter".into(), 2), ("dim".into(), 2)])
    }
}

impl CpuLogpFunc for Normal {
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
        if self.reject_positive && position[0] > 0.0 {
            return Err(EvaluationError::Recoverable);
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
        let mut chain = settings.new_chain(0, CpuMath::new(model.clone()), &mut rng)?;
        chain.set_position(&start)?;
        let (sample, _, stats, _) = chain.expanded_draw()?;
        assert!(sample.iter().all(|x| x.is_finite()));
        assert!(stats.hamiltonian.step_size.is_finite());
        assert!(stats.hamiltonian.step_size > 1e-4);
    }
    let mut chain = settings.new_chain(0, CpuMath::new(model), &mut rng)?;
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
    let mut chain = settings.new_chain(7, CpuMath::new(model.clone()), &mut rng)?;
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
    let mut chain = settings.new_chain(3, CpuMath::new(model.clone()), &mut rng)?;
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
        let mut resumed = checkpoint.restore(CpuMath::new(model.clone()))?;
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
    let mut chain = settings.new_chain(0, CpuMath::new(model.clone()), &mut rng)?;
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
        assert!(
            checkpoint.restore(CpuMath::new(model.clone())).is_err(),
            "{field}"
        );
    }

    settings.adapt_options.walnuts = Some(WalnutsOptions::default());
    let mut chain = settings.new_chain(0, CpuMath::new(model), &mut rng)?;
    chain.set_position(&[0.2, 0.4])?;
    chain.draw()?;
    assert!(chain.checkpoint().is_err());
    Ok(())
}

#[test]
fn checkpoint_file_reopens_with_a_fresh_target_and_zero_warmup() -> Result<()> {
    let mut settings = DiagNutsSettings {
        num_tune: 0,
        ..Default::default()
    };
    let step = &mut settings.adapt_options.step_size_settings;
    step.adapt_options.method = StepSizeAdaptMethod::Fixed(0.25);
    step.jitter = None;
    let mut rng = StdRng::seed_from_u64(19);
    let mut chain = settings.new_chain(12, CpuMath::new(Normal::default()), &mut rng)?;
    chain.set_position(&[0.0; 2])?;
    assert!(chain.checkpoint().is_err());
    chain.draw()?;

    let directory = tempfile::tempdir()?;
    let path = directory.path().join("chain.json");
    serde_json::to_writer(std::fs::File::create_new(&path)?, &chain.checkpoint()?)?;
    let expected_draws = (0..10).map(|_| chain.draw()).collect::<Result<Vec<_>>>()?;
    drop(chain);

    let checkpoint: DiagNutsCheckpoint = serde_json::from_reader(std::fs::File::open(&path)?)?;
    let mut resumed = checkpoint.restore(CpuMath::new(Normal::default()))?;
    assert_eq!(
        serde_json::to_vec(&resumed.checkpoint()?)?,
        std::fs::read(path)?
    );
    for (expected, previous) in expected_draws {
        let (actual, progress) = resumed.draw()?;
        assert!(
            actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert_eq!(progress.chain, previous.chain);
        assert_eq!(progress.draw, previous.draw);
        assert_eq!(progress.step_size.to_bits(), previous.step_size.to_bits());
        assert_eq!(progress.divergence_kind, previous.divergence_kind);
        assert!(!progress.tuning);
    }
    Ok(())
}

struct OneSidedNormal;

impl Model for OneSidedNormal {
    type Math = CpuMath<Normal>;

    fn math<R: Rng + ?Sized>(self: Arc<Self>, _rng: &mut R) -> Result<Self::Math> {
        Ok(CpuMath::new(Normal {
            reject_positive: true,
            ..Default::default()
        }))
    }

    fn init_position<R: Rng + ?Sized>(
        &self,
        _rng: &mut R,
        _chain_id: u64,
        position: &mut [f64],
    ) -> Result<(), InitPositionError> {
        position.fill(0.0);
        Ok(())
    }
}

#[test]
fn trace_stores_divergence_kinds_aligned_with_events() -> Result<()> {
    let mut settings = DiagNutsSettings {
        num_tune: 0,
        num_draws: 128,
        num_chains: 1,
        max_energy_error: 0.1,
        store_divergences: false,
        seed: 17,
        ..Default::default()
    };
    let step = &mut settings.adapt_options.step_size_settings;
    step.adapt_options.method = StepSizeAdaptMethod::Fixed(0.5);
    step.jitter = None;

    let sampler = Sampler::new(
        Arc::new(OneSidedNormal),
        settings,
        HashMapConfig::new(),
        1,
        None,
    )?;
    let traces = match sampler.wait_timeout(Duration::from_secs(10)) {
        SamplerWaitResult::Trace(traces) => traces,
        SamplerWaitResult::Err(error, _) => return Err(error),
        SamplerWaitResult::Timeout(_) => {
            anyhow::bail!("timed out waiting for the divergence trace")
        }
    };
    let [trace] = traces.as_slice() else {
        panic!("expected one stored chain");
    };
    let HashMapValue::Bool(diverging) = &trace.stats["diverging"] else {
        panic!("expected a boolean per draw");
    };
    let HashMapValue::U64(event_draws) = &trace.stats["divergence_draw"] else {
        panic!("expected draw indices for the divergence events");
    };
    let HashMapValue::String(kinds) = &trace.stats["divergence_kind"] else {
        panic!("expected a reason per divergence event");
    };
    let expected_event_draws: Vec<_> = diverging
        .iter()
        .enumerate()
        .filter_map(|(draw, &value)| value.then_some(draw as u64))
        .collect();
    assert_eq!(diverging.len(), settings.num_draws as usize);
    assert!(expected_event_draws.len() < diverging.len());
    assert_eq!(event_draws, &expected_event_draws);
    assert_eq!(kinds.len(), event_draws.len());
    assert!(kinds.iter().any(|kind| kind == "recoverable_logp_error"));
    assert!(kinds.iter().any(|kind| kind == "energy_error"));
    assert!(
        kinds
            .iter()
            .all(|kind| matches!(kind.as_str(), "recoverable_logp_error" | "energy_error"))
    );
    Ok(())
}
