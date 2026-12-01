# Exact runtime restart state

`ExactRestartSnapshot` is the portable checkpoint boundary for runtime state that ASE trajectory
files do not contain. A snapshot contains three required parts:

- calculator-free ASE atoms, including positions, momenta, cell, periodicity, arrays, and metadata;
- one versioned dynamics component; and
- one versioned calculator component.

Both components must explicitly declare that their state is exact. ReactionFlow rejects an
inexact component rather than silently describing a structural restart as exact.

```python
from reactionflow import ComponentState, ExactRestartSnapshot
from reactionflow.ase_npt import snapshot_langevin_baoab

snapshot = ExactRestartSnapshot(
    atoms=atoms,
    dynamics=snapshot_langevin_baoab(dynamics),
    calculator=calculator_adapter.snapshot(calculator),
)
snapshot.write("restart-000001")
```

The directory contains a versioned JSON manifest, calculator-free `atoms.traj`, and a compressed
NumPy array archive. Every ASE atom array is stored explicitly because ASE trajectory files do not
retain arbitrary custom arrays. SHA-256 digests detect partial or damaged artifacts, and object
arrays and pickle loading are forbidden. Existing checkpoints are never overwritten; `ReactionRun`
publishes each complete checkpoint directory with one atomic rename.

## Langevin BAOAB NPT

`snapshot_langevin_baoab()` records the dedicated NumPy generator state, integration counter,
acceleration, cell momentum, cell force, barostat drag, and every constructor value required to
recreate ASE's `LangevinBAOAB`. `restore_langevin_baoab()` reconstructs the integrator around a
caller-restored calculator and resumes at the next numerical step.

Bitwise continuation requires the same ASE and NumPy versions, so the codec records both, and
`ReactionRun` reports a resume under other versions (below). Observer callbacks and output handles are intentionally recreated by the runner because they
do not influence the propagated state.

Calculator state is not guessed. An MLIP adapter must either serialize all mutable state or
declare that deterministic reconstruction from pinned model/configuration data is exact.

The generic ASE calculator adapter is for deterministic, stateless inference. It binds the
calculator factory and kwargs, model-file SHA-256 values, calculator source, and selected installed
package versions to the checkpoint. Calculators with mutable inference state or their own RNG must
use a custom adapter that snapshots that state explicitly. Nothing tests this at run time: the
adapter labels every calculator exact and gives no warning when one is not. tblite reuses its
previous wavefunction, so each pause or kill of the xTB example changes its path: 6e-8 Å by step 100,
growing to 6.3 Å within 20 ps, with 7 events uninterrupted, 8 with `refine_after_md`, and 10 after
three kills, on one machine. Each is still a valid sample, but not the same trajectory. ASE's EMT and
LJ differ at rounding level, at most 7e-15 Å over 3 ps. ANI-1xnr, AIMNet2-RXN, MACE and UMA on a CPU
stayed bitwise exact in the cases tried; no GPU has been tested.

The built-in Torch adapters, ANI-1xnr included, use deterministic PyTorch execution, disable TF32,
and fix the cuBLAS workspace configuration. They record the model-file SHA-256 values, options,
package versions, the Torch, CUDA, GPU, and platform environment, and hashes of the adapter,
runtime, and integrator source.

Restore refuses a change to anything that defines the potential: the model-file SHA-256 digests,
the options or calculator kwargs (including `device`), the extra model metadata an adapter records,
or the component kind. A refused restore names each changed field with its checkpoint and installed
values. A change to the environment alone (package, Python, ASE, NumPy, and Torch versions, adapter,
runtime, and integrator source hashes, thread counts, platform, CUDA version, GPU model, or
relocated paths to identical model-file digests) does not stop the run. The trajectory continues
from the same state, but its next steps are no longer guaranteed to match an uninterrupted run bit
for bit. `ReactionRun` then warns and appends one line to `restart-environment.jsonl` in the run
directory, with the generation, the step, and each changed field as `[checkpoint value, new value]`.
That file is the run's record that it crossed an environment change.

## Exact ReactionRun execution

`ReactionRun.run()` accepts an `ExactRuntimeProvider`. The provider has two context-managed
operations: `start(atoms)` creates a fresh runtime and `restore(snapshot)` reconstructs one. The
acquired runtime exposes its live atoms, exact step counter, `run(steps)`, and `snapshot()`.

At every observation boundary, `ReactionRun` atomically publishes the dynamics/calculator
snapshot together with the detector and reaction-tracker state. Reopening a run therefore retains
an in-progress persistence window instead of forgetting a provisional bond event. When a stable
reaction candidate is emitted, the MD provider is released before endpoint and pathway calculators
are acquired, and MD then resumes from that same checkpoint in a new trajectory generation, exactly
as a resubmitted job does. Other disconnected regions may still be changing at this boundary: their
tracker windows and detector persistence are restored along with the same runtime state after
refinement. The checkpoint files and their directory entries are flushed before publication. The
rename of `state.json` is then synchronized in its parent directory before
the previous runtime checkpoint is removed. A synchronization failure stops publication without
pruning the previous checkpoint. This ordering requires a POSIX filesystem that honors file and
directory `fsync`; shared HPC filesystems still need validation on the target system. A successful
run keeps a single runtime checkpoint.

`state.json` records the phase, generation, global counters, pending pathway occurrence IDs,
detector state, configuration, any durable-state failure, and the active checkpoint. Each
generation writes one frame per observation to `segments/<generation>/trajectory.traj`; a frame is
written before its checkpoint, so an interrupted attempt never leaves a gap. A segment lost later,
to a node crash or a cut copy, cannot change the state in the checkpoint, so MD continues, and every
`run`, `status` and `scan` then names the missing frames. `run` and `status` read each segment's
ends, so damage inside a segment shows only in `scan`, which reads every frame. The one refusal is a
current segment that cannot be appended to: restore it, or move it aside to continue in a new file.
An MD state with a
non-finite position, momentum, cell, or integrator array gets neither: the job stops with a non-zero
exit, and the next job repeats from the last checkpoint, or starts over if there is none. A frame or
checkpoint an earlier version wrote from such a state is not repaired.

```python
run = ReactionRun.create("trajectory-000", config=config)
summary = run.run(
    atoms,
    runtime_provider=runtime_provider,
    pathway_calculator_provider=pathway_calculators,
    total_steps=1_000_000,
)

# The same call resumes from the last complete observation checkpoint.
run = ReactionRun.open("trajectory-000")
summary = run.run(
    runtime_provider=runtime_provider,
    pathway_calculator_provider=pathway_calculators,
    total_steps=1_000_000,
)
```

A run interrupted before its first checkpoint reopens in phase `new`; pass the initial atoms to
`run()` again, as the CLI does. After `run()` raises, reopen the run before calling it again, because
the object that raised can hold state ahead of its checkpoint.

The runner refuses a provider whose step counter or atomic state disagrees with the durable
boundary; there is no inexact fallback. The built-in model providers are optional and
lazy-loaded so their model identity and calculator-state contract can be tested without making
Torch part of the core installation. The generic ASE calculator provider likewise imports a
user-selected MLIP only when a worker starts.
