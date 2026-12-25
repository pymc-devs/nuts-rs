## Checkpointing a diagonal NUTS chain

Plain diagonal NUTS supports checkpoints at completed draw boundaries after
warmup. With warmup enabled, the earliest checkpoint is immediately after the
final warmup draw. With zero warmup, save after the first successful draw.

`DiagNutsCheckpoint` stores the chain and next draw indices, the adapted
diagonal transformation and step size, the current position and cached
target evaluation, and the sampler's random stream. Save the accumulated
trace and any model-owned state separately. Keep checkpoints with your trace
data because they contain cached target evaluations and RNG state.

### Write and restore a checkpoint

These helpers work with any compatible `Math` backend. The save helper
creates a new file so it cannot overwrite an existing checkpoint.

```rust
use std::{
    fs::File,
    io::{BufReader, BufWriter, Write},
    path::Path,
};

use nuts_rs::{Chain, DiagNutsChain, DiagNutsCheckpoint, DiagNutsSettings, Math, Settings};
use nuts_rs::rand::{SeedableRng, rngs::StdRng};

fn warm_up_and_save<M: Math>(math: M, start: &[f64], path: &Path) -> anyhow::Result<()> {
    let settings = DiagNutsSettings {
        num_tune: 200,
        ..Default::default()
    };
    let mut rng = StdRng::seed_from_u64(42);
    let mut chain = settings.new_chain(0, math, &mut rng)?;
    chain.set_position(start)?;
    for _ in 0..settings.num_tune {
        chain.draw()?;
    }

    let checkpoint = chain.checkpoint()?;
    let mut writer = BufWriter::new(File::create_new(path)?);
    serde_json::to_writer(&mut writer, &checkpoint)?;
    writer.flush()?;
    Ok(())
}

fn restore<M: Math>(math: M, path: &Path) -> anyhow::Result<DiagNutsChain<M>> {
    let reader = BufReader::new(File::open(path)?);
    let checkpoint: DiagNutsCheckpoint = serde_json::from_reader(reader)?;
    checkpoint.restore(math)
}
```

Pass a fresh backend for the same target, including the same data, parameter
order, and model-owned state. Restore checks the checkpoint version and vector
dimensions. The application must verify the model's identity. After restoring,
continue directly with `chain.draw()?` or `chain.expanded_draw()?`.

Exact continuation requires a compatible sampler build, the same numerical
backend, and a deterministic target. Use the same draw API in any runs you
compare. A model's `expand_vector` may consume random numbers during
`expanded_draw`, and the checkpoint captures those effects after the call
succeeds.

Checkpointing applies to individual plain diagonal NUTS chains with finite
settings. Warmup in progress, WALNUTS, low-rank and flow NUTS, and MCLMC fall
outside this API. `Sampler::resume` controls a paused sampler in the same
process.

## Stationary starts and divergences

The CPU backend accepts starting positions with finite zero gradients. For
diagonal initialization, coordinates with a zero gradient use the fallback
initial scale.

`Progress::divergence_kind` describes why a draw diverged. A draw that
completed without a divergence has `None`.

| Kind | Stored label | Meaning |
| --- | --- | --- |
| `RecoverableLogpError` | `recoverable_logp_error` | The log-density callback returned an error whose `LogpError::is_recoverable()` was true. |
| `EnergyError` | `energy_error` | The energy error crossed the divergence threshold or was NaN. |
| `Other` | `other` | The sampler recorded a divergence without a log-density or energy error. |

Stored traces pair the `divergence_kind` event field with
`divergence_draw`. Use those draw indices to align the reasons with the
per-draw `diverging` flag. `store_divergences` enables additional location
and momentum details. A nonrecoverable log-density error stops the chain and
is returned to the caller.
