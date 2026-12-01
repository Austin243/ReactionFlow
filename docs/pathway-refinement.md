# Pathway refinement

`refine_pathway()` relaxes one resolved candidate, runs NEB and climbing-image NEB (SSNEB for NPT),
then tests whether the highest-energy or highest-enthalpy interior image is a saddle between the
band's two ends. Only a band that passes that test records a barrier. It is an in-memory scientific
primitive; `ReactionRun` publishes its outcome while direct callers retain ownership of artifacts
and retry policy.

```python
from contextlib import contextmanager

from reactionflow import PathwayConfig, refine_pathway


@contextmanager
def calculators(stage):
    calculator = make_calculator(stage)
    try:
        yield calculator
    finally:
        release_calculator(calculator)


outcome = refine_pathway(
    candidate,
    calculator_provider=calculators,
    detector_config=detector_config,
    config=PathwayConfig(images=7),
    pressure_GPa=20.0,  # SSNEB at this pressure; omit or use None for fixed-cell NEB
)
```

For a stored occurrence, load both inputs that were published together:

```python
candidate = store.load(occurrence_id)
detector_config = store.load_detector_config(occurrence_id)
```

`frames` optionally passes the saved observations around the event, as a mapping from frame number
to atoms. With them, refinement can relax the reactant from an earlier frame and refine the event
in steps ([reactant frame and steps](#reactant-frame-and-steps)); without them it uses the
candidate's two snapshots. `ReactionRun` passes the frames saved in its segments.

The provider is entered sequentially: `relax_reactant`, then `relax_frame` for each saved frame
relaxed in search of intermediates, then `relax_product` and `neb` for each step. Only one
calculator lease is live at a time. The NEB images share one calculator in serial execution, and
the saddle check reuses that lease before it is released. The fixed endpoints are evaluated
once with that lease, so each NEB, CI-NEB, or SSNEB step evaluates only the moving images.

## Scientific workflow

- Product atoms are aligned to reactant order by stable ID, not array position.
- NVT retains the fixed reactant cell and configured cell-drift mapping limits. NPT relaxes each
  endpoint cell at the target pressure, with no fixed-cell mapping limit. SSNEB requires fully
  periodic, nonsingular, right-handed cells and removes rigid cell rotation.
- Every atom relaxes, in the endpoints, the NEB or SSNEB band, and the connectivity check; for NPT
  the cell relaxes too. The reactant relaxes first. The product then starts from the relaxed
  reactant, cell included, with only the atoms in changed bonds and the atoms bonded to them placed
  where they sat in the product frame. Every other atom starts at the same minimum in both
  endpoints, so the band spends its images on the reaction rather than on hot-frame motion around
  it, and a hot frame cannot relax the surroundings differently in each.
- Both endpoints are relaxed and checked against the exact bond thresholds used for detection.
  Collapsed, ambiguous, and unexpectedly changed endpoints do not proceed to NEB. Neither does a
  pair of endpoints whose bonds differ anywhere else in the cell: relaxation that forms or breaks
  a bond away from the reaction would otherwise enter the path and the barrier.
- NVT uses ASE IDPP interpolation; NPT interpolates reference-cell atomic and deformation coordinates
  after periodic alignment. Improved-tangent NEB converges before climbing is enabled. SSNEB includes
  both atomic and cell forces in its tangent and climbing projection, using enthalpy E + PV.

`PathwayOutcome.status` is `unresolved`, `collapsed`, `relaxation_failed`, `neb_failed`,
`ci_neb_failed`, or `failed` when refinement stops before the band converges. A converged band ends
with the saddle check's verdict below. `time_limit` can come at any stage, the saddle check
included, and keeps the images so far but no energies or verdict; a later step that it closes before
the step starts has no images. Outcomes retain calculator-free endpoint or NEB snapshots as far as
the attempt progressed. Every band with a verdict keeps its image energies, and only
`saddle_validated` adds a forward barrier in eV: potential energy for NVT, enthalpy for NPT. No
status stops MD from resuming.

## Reactant frame and steps

The tracker's reactant is the observation just before the crossings that persisted, and by then a
changed bond can already be inside its hysteresis gap. Relaxing that frame can carry the change on,
and the endpoint check then refuses the event. So the reactant is relaxed from the latest saved
frame, no later than the tracker's and at most `reactant_lookback` observations before it (10 by
default), in which every changed bond is on its reactant side of the gap: a bond that breaks is
within its formation distance, and a bond that forms is beyond its break distance. When no such
frame is saved, or that frame relaxes to bonds that differ from the tracker's frame anywhere outside
the event, the tracker's frame is used. Only a pair on opposite sides of the gap in the two counts
as a difference. `reactant_lookback` 0 always uses the tracker's frame.

An event that changes two or more bonds can pass through a minimum on the way, and one band across
both changes then has no saddle. With `split_steps` (the default), refinement relaxes the saved
frames between the reactant and product frames in turn, until one relaxes to the product. A relaxed
frame that holds more of the event's changes than the state before it, and no other change or gap
pair among the event's atoms and region, is an intermediate. The event is then refined as
consecutive steps through its intermediates, in the order the trajectory reached them. Each step
starts from the relaxed end of the step before, so all steps share one set of surroundings. Its
other end is built like a one-band product, from the first frame that relaxes into the next
intermediate, or from the product frame for the last step. Each step has its own endpoint check,
band, and saddle check. An event that changes one bond, or shows no intermediate, is refined in one
band.

When the reactant itself relaxes partway along the event, the first step is `unresolved` with that
reason, and the steps from the intermediate it relaxed into are still refined. A step is also
`unresolved` when the step before it failed before its end was confirmed.

An event refined in more than one step ends as `stepwise`, with no band or barrier of its own.
`PathwayOutcome.steps` holds each step's outcome and the bonds of its two ends. `frames` gives the
saved frames that the two ends of the event, and of each step that was refined, came from.
`ReactionRun` writes each step to `pathways/<occurrence-id>/step-N/`, with its own `result.json`
and `images.traj`, and the event's `result.json` lists the steps with their statuses and barriers.
`reactionflow status` counts each step as an event of its own local class.

Only events that change two or more bonds pay more: one relaxation for each saved frame between the
reactant and product frames, up to the first that relaxes to the product, and one band for each
extra step. A reactant frame that falls back to the tracker's costs one more relaxation.

A trajectory started before step-by-step refinement cannot resume under it, because its pathway
settings, and so its campaign contract, have changed. Finish it with the version that started it.
Its saved frames can be refined again with `refine_pathway`. A run reopened through
`ReactionRun.open` from state written before the change keeps one band from the tracker's frame
(`reactant_lookback` 0, `split_steps` false).

## Saddle check

`check_saddle()` tests a converged band. It runs inside the NEB calculator lease after every
CI-NEB, and on any band file through `reactionflow check`. The saddle is the highest interior image
of the profile: energy for NVT, enthalpy for NPT.

- **Active atoms.** The atoms that move more than 0.05 Å between the two images next to the saddle.
  When fewer than six move, the six that move most.
- **Modes.** Central differences of the forces, with `frequency_delta` steps (0.01 Å), give the
  Hessian over the active atoms, with the cell and every other atom fixed. A mode is an eigenvalue
  below `-curvature_cutoff_eV_A2` (0.05 eV/Å² by default). A curvature cutoff treats every element
  alike, where a frequency cutoff counts more hydrogen noise as a mode.
- **Connectivity.** When there is a mode, the saddle is moved both ways along the lowest one and each
  side is relaxed, as described below.

The check ends a converged band as one of these:

| Status | When |
| --- | --- |
| `saddle_validated` | one mode, and the two sides relax to the band's two ends |
| `no_saddle` | an endpoint is the highest point, or the saddle image has no mode |
| `saddle_rejected` | more than one mode, or the sides do not reach both ends |
| `saddle_unchecked` | an image's energy was not finite, the Hessian failed, or the connectivity check failed or was inconclusive |

The outcome's message says which case applies. A saddle lies above both endpoints, so when an
endpoint is the highest point of the band, there is no saddle to test, and the outcome has no
frequency diagnostic or connectivity check.

`frequency_validation` records the saddle-image index, active atom IDs, finite-difference step,
curvature cutoff, active-atom residual force, and every Hessian eigenvalue in eV/Å², in ascending
order. It also records the frequencies of the same Hessian with mass weighting, in cm⁻¹ with
imaginary frequencies as negative values. A Hessian has the same number of negative eigenvalues
with or without mass weighting. The lowest mode's overlap with the band tangent at the saddle (the
displacement between the images on either side, over the active atoms) is recorded too, and so is
the lowest mode itself when it counts as a mode. The mode is normalized over its active Cartesian
components, and its sign is arbitrary. Its status is `zero_imaginary_modes`, `one_imaginary_mode`,
`multiple_imaginary_modes`, or `failed`.

The Hessian is partial, with a fixed environment and a fixed cell. A saddle that is mostly a change
of cell, which SSNEB can find, may have no mode at fixed cell; it then ends as `no_saddle`.

## Saddle connectivity

The saddle is moved each way along its lowest mode until the atom that moves most has moved 0.1 Å.
Each copy is then relaxed exactly like the endpoints: every atom free, the same `relax_fmax` and
`relax_steps`, and the cell filter at the target pressure for NPT. Each relaxed side is classified
with the detector's bond thresholds:

- `reactant`, `product`, or `other`;
- `ambiguous` when any atom pair stays inside its hysteresis gap;
- `not_converged` when the relaxation does not converge; and
- `no_step` when the moved copy already meets the force tolerance, so the mode is too soft to test
  at this displacement.

A side is labeled `reactant` or `product` only when its whole-cell bond topology matches the
corresponding end of the band. A bond change elsewhere in the cell makes that side `other`. When
both ends have the same bonds, as in a conformer change, a side reaches the end it lies nearer to
by root-mean-square displacement. An end with any pair in the hysteresis gap makes the check
`inconclusive` before launching the descents. Matching unambiguous bond topology does not establish
identical conformations.

`connectivity.status` is `connects_endpoints` when one side reaches the reactant and the other the
product. It is `inconclusive` when either side is `ambiguous`, `not_converged`, or `no_step`,
`does_not_connect` otherwise, and `failed` if the check raises. A saddle with one mode that
connects both ends is strong evidence for the transition state of the detected reaction, but it is
not an intrinsic reaction coordinate.

## Refining a known step

```bash
reactionflow band campaign.json reactant.extxyz product.extxyz --pressure 25 --out bands/25GPa
```

`reactionflow band` refines one step without MD, from a reactant structure to a product structure.
It is for a step that is already known, such as one a trajectory found at 20 GPa whose barrier is
wanted at other pressures. The step goes through `refine_pathway()` exactly as an event of `run`
does, with the campaign's model, bond thresholds, region radius, and pathway settings. `--index`
picks the trajectory whose model and pressure are used, and `--pressure` replaces that pressure, as
for `reactionflow check`. At a pressure, zero included, the endpoints relax their cells and the
band is SSNEB with an enthalpy barrier. When the trajectory's pressure is `null` and none is given,
the cell is fixed and the band is NEB.

The two files must hold the same atoms. Atoms are matched by ID when both files carry IDs, as a
pathway's `images.traj` does, and by their order when neither does. One file with IDs and one
without is refused. A file with several frames gives its last one, with a warning, and ASE's
`file@N` picks frame N: `images.traj@0` and `images.traj@-1` are the relaxed ends of an earlier
band. Constraints are removed, as in every refinement, also with a warning.

The step becomes a candidate the way the tracker makes one from two observations. A structure's
bonds are the pairs within their formation distance, as in the first frame of a trajectory, and the
region is the changed bonds with the atoms within `candidate_region_radius` bonds of them.
Structures with the same bonds have no step to refine. Structures that differ in two or more
separate regions are refused, because `run` refines those as separate events. Both refusals come
before the model is loaded. Give relaxed structures. In a hot MD frame, such as the two frames
stored with an occurrence, a bond that is changing can sit between its two thresholds, where
distance alone does not say which side it is on, and a step read from such frames often ends
`unresolved` once they relax.

Refinement then treats the candidate like any other ([scientific workflow](#scientific-workflow)).
The reactant relaxes from its file. The product starts from the relaxed reactant, cell included,
with the atoms in changed bonds and the atoms bonded to them placed at their fractional coordinates
in the product file, and relaxes from there, so the rest of the product file is not used. Endpoints
whose bonds change on relaxation end as `collapsed` or `unresolved` with the reason, and no band is
run. The band is interpolated between the two relaxed endpoints and takes no images from another
band. No saved frames lie between the two files, so a step that changes several bonds is split only
when its reactant relaxes partway along it ([steps](#reactant-frame-and-steps)). The step limits
are `relax_steps`, `neb_steps`, and `ci_neb_steps`. `max_hours_per_barrier` limits the refinements
inside `run` and does not apply, so a band has no time limit.

`--out` is a folder for this band alone. It gets what a trajectory's folder holds for one event:

```text
bands/25GPa/
├── candidates/band/     candidate.json and the two structures as given
├── pathways/band/       result.json, images.traj, and step-N/ for a step refined in steps
└── reactions.sqlite3
```

The files have the same form as a trajectory's, so `reactionflow check` and
`reactionflow export-electrace` read `pathways/band` unchanged. `frames` in `result.json` is
`[0, 1]`, the two files. `check` takes the trajectory's pressure unless told otherwise, so give it
the band's `--pressure`. `reactionflow status` lists a campaign's trajectories and does not read
this folder. The command prints the band's folder, status, barrier, pressure, and message.

A result is never overwritten: a folder that already holds a band, or a trajectory's own folder, is
refused. An interrupted or failed band has published nothing, and the same command starts it over in
its folder, as a run does with an interrupted refinement. Other endpoints or bond thresholds are
refused there.

## Checking a band

```bash
reactionflow check campaign.json runs/<trajectory>/pathways/<occurrence>/images.traj
```

`reactionflow check` runs the same check on any band file ASE can read, both ends included: a
pathway's `images.traj`, a band from another code, or an EON saddle written as three images
(minimum, saddle, minimum). The campaign supplies the model, the bond thresholds, and the pathway
settings. `--index` picks the trajectory whose model and pressure are used; a campaign with several
trajectories needs it, even inside a Slurm job. `--pressure` replaces that pressure. The verdict is written beside the band as `<band>.check.json`, in the form
of a pathway's `result.json`, and its status, barrier, and message are printed. The images must hold
the same atoms, elements, and periodicity, or the check refuses the band; images with atom IDs in
another order are put in the first image's order, and a file without IDs is taken in its own order.

The verdict rests on curvature and connectivity, and the barrier is the highest image minus the first
image as given, so it means what it says only for relaxed ends and a stationary highest image, which
a band from another code may not have. `largest_force_eV_A` in the verdict gives the largest atomic
force on the first, highest, and last images, and the message of a validated band says when these
pass `neb_fmax` or `relax_fmax`. A converged band of this package can pass `neb_fmax` slightly,
because that tolerance applies to the band's projected forces. Neither changes the verdict.

Campaign and state files written before the saddle check may name `active_radius` and
`imaginary_frequency_cutoff_cm1`. They still open, and those two settings are ignored. A trajectory
started before the check cannot resume under it, because its pathway settings, and so its campaign
contract, have changed. Finish it with the version that started it, and test its bands with
`reactionflow check`. Its results keep their `ci_neb_converged` status.

## Electronic analysis with ElecTrace

```bash
reactionflow export-electrace runs/<trajectory>/pathways/<occurrence> --out band-dft
```

`reactionflow export-electrace` lays out one band for
[ElecTrace](https://github.com/Austin243/ElecTrace), which follows charges, critical points and
bonds from image to image. `band-dft` must be new or empty. It gets one numbered folder per image
(`00`, `01`, ...) holding only a `POSCAR`, plus two files:

- `electrace.toml` analyzes the folders as one NEB path with `atom_identity = "index"`. An NPT band
  sets `pressure_gpa`, so that ElecTrace compares H = E + PV at the band's pressure, the same
  enthalpy as `barrier_eV`. `focus_atoms` lists the atoms of the bonds that differ between the
  band's two ends.
- `reactionflow.json` keeps the pathway's `result.json` and the changed bonds, plus `atom_ids`,
  the stable ID of the atom at each POSCAR index.

Each species is one POSCAR block, and an atom has the same index in every frame. Constraints are
not written, and neither are the model's energies, which stay in `reactionflow.json`: run the
electronic-structure calculations and analyses in the frame folders, then `electrace analyze
band-dft/electrace.toml`. A band whose saddle check failed, or that did not converge, is still
exported, and its status is printed. An event refined in steps has no band of its own; export one
of its `step-N` folders, whose focus atoms come from that step's bonds.

## Constant-pressure SSNEB

Campaigns pass `pressure_GPa` automatically. Direct calls to refinement or run methods must supply
it on each call: `None` selects NVT, and a number (including zero) selects NPT. Positive pressure
means compression. The calculator must supply stress; otherwise refinement records `failed`.
SSNEB relaxes volume and shape even when MD uses hydrostatic scaling. Existing force tolerances
apply to the combined atomic/cell gradient, with the cell scaling documented in `ssneb.py`.

Results identify `method`, `pressure_GPa`, and `barrier_quantity`. `energies_eV` remains potential
energy; NPT adds `enthalpies_eV` and `volumes_A3`, and `barrier_eV` uses enthalpy. Saved images retain
their individual cells.

## Current limits

This layer does not write files, schedule work, run images concurrently, select among mechanisms,
run an IRC, calculate thermal or free-energy corrections, refine higher-order saddles, or produce
kinetics.
