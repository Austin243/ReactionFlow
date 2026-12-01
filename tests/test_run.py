from __future__ import annotations

import csv
import json
import shutil
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.io import read, write

from reactionflow import (
    BondDetectorConfig,
    ComponentState,
    ExactRestartSnapshot,
    PathwayConfig,
    PathwayOutcome,
    ReactionRun,
    ReactionRunConfig,
    assign_atom_ids,
    pathway,
)
from reactionflow.campaign import CampaignConfig
from reactionflow.cli import main, run_selected_trajectory
from reactionflow.run import refine_pathway
from reactionflow.status import _trajectory, campaign_status, format_status


class PairDoubleWell(Calculator):
    implemented_properties: ClassVar[list[str]] = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        vector = self.atoms.positions[1] - self.atoms.positions[0]
        distance = float(np.linalg.norm(vector))
        offset = distance - 1.1
        inner = offset * offset - 0.25
        derivative = 4 * offset * inner
        direction = vector / distance
        forces = np.zeros((2, 3))
        forces[0] = derivative * direction
        forces[1] = -derivative * direction
        self.results = {"energy": inner * inner, "forces": forces}


class LeaseCounter:
    def __init__(self) -> None:
        self.live = 0
        self.max_live = 0
        self.stages: list[str] = []

    @contextmanager
    def __call__(self, stage: str):
        self.live += 1
        self.max_live = max(self.max_live, self.live)
        self.stages.append(stage)
        try:
            yield PairDoubleWell()
        finally:
            self.live -= 1


def run_config(
    *,
    observation_interval: int = 9,
    persistence_frames: int = 1,
) -> ReactionRunConfig:
    return ReactionRunConfig(
        observation_interval=observation_interval,
        detector=BondDetectorConfig(
            persistence_frames=persistence_frames,
            pair_thresholds={"H-H": (0.8, 1.2)},
        ),
        candidate_stability_frames=1,
        pathway=PathwayConfig(
            relax_fmax=0.005,
            relax_steps=100,
            images=3,
            neb_fmax=0.005,
            neb_steps=200,
            ci_neb_steps=200,
        ),
    )


def pair(distance: float) -> Atoms:
    return Atoms("H2", positions=[[0, 0, 0], [distance, 0, 0]])


class ScriptedExactRuntime:
    def __init__(
        self,
        atoms: Atoms,
        *,
        nsteps: int = 0,
        rng_state=None,
        before_run=None,
        script=None,
    ) -> None:
        self._atoms = atoms
        self._nsteps = nsteps
        self._rng = np.random.default_rng(1234)
        if rng_state is not None:
            self._rng.bit_generator.state = rng_state
        self._before_run = before_run
        # Step at which the second atom jumps to each x position; the bond breaks at step 1.
        self._script = {1: 1.55} if script is None else script

    @property
    def atoms(self) -> Atoms:
        return self._atoms

    @property
    def nsteps(self) -> int:
        return self._nsteps

    def run(self, steps: int) -> None:
        if self._before_run is not None:
            self._before_run()
        for _ in range(steps):
            self._rng.random()
            self._nsteps += 1
            if self._nsteps in self._script:
                self._atoms.positions[1, 0] = self._script[self._nsteps]

    def snapshot(self) -> ExactRestartSnapshot:
        return ExactRestartSnapshot(
            atoms=self._atoms,
            dynamics=ComponentState(
                kind="test.scripted-dynamics",
                metadata={
                    "nsteps": self._nsteps,
                    "rng_state": self._rng.bit_generator.state,
                },
            ),
            calculator=ComponentState(kind="test.stateless-calculator"),
        )


class ScriptedRuntimeProvider:
    def __init__(
        self,
        leases: LeaseCounter,
        *,
        interrupt_after_calls: int | None = None,
        script=None,
    ):
        self.leases = leases
        self.interrupt_after_calls = interrupt_after_calls
        self.script = script
        self.calls = 0

    def _before_run(self) -> None:
        self.calls += 1
        if self.interrupt_after_calls is not None and self.calls > self.interrupt_after_calls:
            raise KeyboardInterrupt("simulated scheduler interruption")

    @contextmanager
    def start(self, atoms: Atoms):
        with self.leases("md"):
            yield ScriptedExactRuntime(atoms, before_run=self._before_run, script=self.script)

    @contextmanager
    def restore(self, snapshot: ExactRestartSnapshot):
        metadata = snapshot.dynamics.metadata
        with self.leases("md"):
            yield ScriptedExactRuntime(
                snapshot.atoms,
                nsteps=int(metadata["nsteps"]),
                rng_state=metadata["rng_state"],
                before_run=self._before_run,
                script=self.script,
            )


def interrupt_refinement(*_args, **_kwargs):
    raise KeyboardInterrupt("interrupted before refinement")


def test_run_detects_refines_and_resumes(tmp_path) -> None:
    leases = LeaseCounter()
    run = ReactionRun.create(tmp_path, config=run_config())

    summary = run.run(
        pair(0.6),
        runtime_provider=ScriptedRuntimeProvider(leases),
        pathway_calculator_provider=leases,
        total_steps=18,
    )

    assert (summary.phase, summary.generation, summary.global_step) == ("completed", 1, 18)
    assert (summary.occurrences, summary.pathways) == (1, 1)
    (record,) = run.occurrences.records()
    assert record.is_representative
    result_dir = tmp_path / "pathways" / record.occurrence_id
    assert {path.name for path in result_dir.iterdir()} == {"result.json", "images.traj"}
    result = json.loads((result_dir / "result.json").read_text())
    assert result["schema_version"] == 1
    assert result["status"] == "saddle_validated"
    assert result["barrier_eV"] == pytest.approx(0.0625, abs=2e-4)
    frequency = result["frequency_validation"]
    assert frequency["status"] == "one_imaginary_mode"
    assert frequency["scope"] == "active_atoms_fixed_environment"
    assert frequency["transition_state_index"] == 1
    assert frequency["active_atom_ids"] == [0, 1]
    assert frequency["eigenvalues_eV_A2"][0] < -frequency["curvature_cutoff_eV_A2"]
    assert frequency["frequencies_cm1"][0] < 0
    assert np.linalg.norm(frequency["primary_mode"]) == pytest.approx(1)
    assert result["connectivity"]["status"] == "connects_endpoints"
    assert len(read(result_dir / "images.traj", ":")) == 3
    assert (tmp_path / "segments/0000/trajectory.traj").is_file()
    assert (tmp_path / "segments/0001/trajectory.traj").is_file()
    assert leases.stages == ["md", "relax_reactant", "relax_product", "neb", "md"]
    assert leases.live == 0 and leases.max_live == 1


def pair_campaign(tmp_path, *ids: str) -> Path:
    """A campaign of pair trajectories whose model is never imported, and the pair run's start."""

    write(tmp_path / "start.extxyz", pair(0.6))
    campaign = {
        "schema_version": 2,
        "structure": "start.extxyz",
        "output_root": "runs",
        "require_gpu": False,
        "adapter_profiles": {"pair": {"factory": "never_imported:create_adapter", "options": {}}},
        "trajectories": [
            {
                "id": name,
                "adapter_profile": "pair",
                "total_steps": 18,
                "timestep_fs": 1.0,
                "temperature_K": 300.0,
                "pressure_GPa": None,
                "seed": 1,
            }
            for name in ids
        ],
    }
    path = tmp_path / "campaign.json"
    path.write_text(json.dumps(campaign))
    return path


def run_pair(root: Path) -> ReactionRun:
    leases = LeaseCounter()
    run = ReactionRun.create(root, config=run_config())
    run.run(
        pair(0.6),
        runtime_provider=ScriptedRuntimeProvider(leases),
        pathway_calculator_provider=leases,
        total_steps=18,
    )
    return run


def test_status_takes_barriers_only_from_validated_saddles(tmp_path) -> None:
    loaded = CampaignConfig.load(pair_campaign(tmp_path, "pair"))
    run_pair(tmp_path / "runs/pair")

    report = campaign_status(loaded)
    (reaction,) = report["reactions"]
    assert reaction["pathways"] == {"saddle_validated": 1}
    assert reaction["barriers_eV"] == [pytest.approx(0.0625, abs=2e-4)]
    text = format_status(report)
    assert "Saddle check: 1 validated, 0 no saddle, 0 rejected, 0 unchecked." in text

    # A result from before the saddle check keeps its status and gives no barrier.
    (path,) = (tmp_path / "runs/pair/pathways").glob("*/result.json")
    path.write_text(json.dumps({**json.loads(path.read_text()), "status": "ci_neb_converged"}))
    report = campaign_status(loaded)
    assert report["reactions"][0]["barriers_eV"] == []
    assert report["trajectories"][0]["pathways"] == {"ci_neb_converged": 1}
    text = format_status(report)
    assert "; 1 converged before the check, without a verdict." in text


class ChainDoubleWell(Calculator):
    """H0-C1-O2 with each bond a double well in its length; breaking C-O costs twice C-H."""

    implemented_properties: ClassVar[list[str]] = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        energy = 0.0
        forces = np.zeros((3, 3))
        for (first, second), height in (((0, 1), 1.0), ((1, 2), 2.0)):
            vector = self.atoms.positions[second] - self.atoms.positions[first]
            distance = float(np.linalg.norm(vector))
            offset = distance - 1.1
            inner = offset * offset - 0.25
            energy += height * inner * inner
            derivative = 4 * height * offset * inner * vector / distance
            forces[first] += derivative
            forces[second] -= derivative
        self.results = {"energy": energy, "forces": forces}


class ChainLeases(LeaseCounter):
    @contextmanager
    def __call__(self, stage: str):
        self.stages.append(stage)
        yield ChainDoubleWell()


def test_bonds_broken_in_turn_are_published_and_counted_as_steps(tmp_path, monkeypatch) -> None:
    # H leaves at step 1 and O at step 2, and the event is confirmed at frame 4 with its reactant
    # at frame 0 and its product at frame 2. Frame 1 relaxes to H gone and C-O intact.
    original_run = ScriptedExactRuntime.run

    def break_in_turn(runtime, steps):
        original_run(runtime, steps)
        if runtime.nsteps >= 1:
            runtime.atoms.positions[0, 0] = -1.0
        if runtime.nsteps >= 2:
            runtime.atoms.positions[2, 0] = 2.2

    monkeypatch.setattr(ScriptedExactRuntime, "run", break_in_turn)
    loaded = CampaignConfig.load(pair_campaign(tmp_path, "chain"))
    root = tmp_path / "runs/chain"
    thresholds = {"C-H": (0.8, 1.2), "C-O": (0.8, 1.2), "H-O": (0.1, 0.2)}
    config = ReactionRunConfig(
        observation_interval=1,
        detector=BondDetectorConfig(persistence_frames=1, pair_thresholds=thresholds),
        candidate_stability_frames=3,
        pathway=run_config().pathway,
    )
    leases = ChainLeases()
    ReactionRun.create(root, config=config).run(
        Atoms("HCO", positions=[[0, 0, 0], [0.6, 0, 0], [1.2, 0, 0]]),
        runtime_provider=ScriptedRuntimeProvider(leases, script={}),
        pathway_calculator_provider=leases,
        total_steps=5,
    )

    assert leases.stages == [
        "md",
        "relax_reactant",
        "relax_frame",
        *["relax_product", "neb"] * 2,
        "md",
    ]
    (event,) = (root / "pathways").iterdir()
    result = json.loads((event / "result.json").read_text())
    assert (result["status"], result["frames"]) == ("stepwise", [0, 2])
    assert [step["status"] for step in result["steps"]] == ["saddle_validated"] * 2
    assert {path.name for path in event.iterdir()} == {
        "result.json",
        "images.traj",
        "step-1",
        "step-2",
    }
    first, second = (json.loads((event / f"step-{n}/result.json").read_text()) for n in (1, 2))
    assert (first["step"], first["frames"], first["occurrence_id"]) == (1, [0, 1], event.name)
    assert (first["reactant_bonds"], first["product_bonds"]) == ([[0, 1], [1, 2]], [[1, 2]])
    assert (second["reactant_bonds"], second["product_bonds"]) == ([[1, 2]], [])
    assert first["barrier_eV"] == pytest.approx(0.0625, abs=2e-4)
    assert second["barrier_eV"] == pytest.approx(0.125, abs=4e-4)
    assert len(read(event / "step-2/images.traj", ":")) == 3

    report = campaign_status(loaded)
    assert report["trajectories"][0]["pathways"] == {"stepwise": 1, "saddle_validated": 2}
    reactions = {entry["reaction"]: entry for entry in report["reactions"]}
    assert reactions["broken C-H; broken C-O [CHO]"]["pathways"] == {"stepwise": 1}
    assert reactions["broken C-H [CHO]"]["barriers_eV"] == [first["barrier_eV"]]
    assert reactions["broken C-O [CO]"]["barriers_eV"] == [second["barrier_eV"]]
    text = format_status(report)
    assert text.splitlines()[1].split()[-1] == "2/2"  # the trajectory's two converged steps
    assert "1 event refined in steps: each step counts as an event of its own class." in text


def test_scan_replays_a_run_finds_its_own_candidate_and_changes_nothing(tmp_path, capsys) -> None:
    campaign = pair_campaign(tmp_path, "pair", "waiting")
    root = tmp_path / "runs/pair"
    (record,) = run_pair(root).occurrences.records()
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}

    assert main(["scan", str(campaign)]) == 0

    replay, waiting = map(json.loads, capsys.readouterr().out.splitlines())
    # The second generation starts with the frame the first one stopped at, which is read once.
    assert (replay["scan"], replay["frames"], replay["bonds_broken"]) == (str(root / "scan"), 3, 1)
    assert (replay["recorded_by_run"], replay["matching_recorded"]) == (1, 1)
    assert waiting == {"scan": None, "trajectory_id": "waiting", "message": "not started"}
    with (root / "scan/candidates.csv").open(newline="") as handle:
        (row,) = csv.DictReader(handle)
    assert (row["occurrence_id"], row["product_time_ps"]) == (record.occurrence_id, "0.009")
    after = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    assert {path: data for path, data in after.items() if path.parent.name != "scan"} == before

    # Options replace the run's own settings, here its region rule.
    options = ["--index", "0", "--radius", "none", "--out", str(tmp_path / "whole")]
    assert main(["scan", str(campaign), *options]) == 0
    replay = json.loads(capsys.readouterr().out)
    summary = json.loads((tmp_path / "whole/pair/summary.json").read_text())
    assert summary["settings"]["candidate_region_radius"] is None
    assert replay["matching_recorded"] == 1


def test_frequency_failure_is_recorded_and_md_continues(tmp_path, monkeypatch) -> None:
    def fail_frequencies(*_args, **_kwargs):
        raise RuntimeError("synthetic frequency failure")

    monkeypatch.setattr("reactionflow.pathway._hessian", fail_frequencies)
    leases = LeaseCounter()
    run = ReactionRun.create(tmp_path, config=run_config())

    summary = run.run(
        pair(0.6),
        runtime_provider=ScriptedRuntimeProvider(leases),
        pathway_calculator_provider=leases,
        total_steps=18,
    )

    assert (summary.phase, summary.generation, summary.global_step) == ("completed", 1, 18)
    assert run.failure is None
    result_path = next((tmp_path / "pathways").glob("*/result.json"))
    result = json.loads(result_path.read_text())
    assert result["status"] == "saddle_unchecked"
    assert result["barrier_eV"] is None
    assert len(result["energies_eV"]) == 3
    assert result["frequency_validation"]["status"] == "failed"
    assert result["frequency_validation"]["message"] == "synthetic frequency failure"
    assert result["frequency_validation"]["frequencies_cm1"] == []
    assert (tmp_path / "segments/0001/trajectory.traj").is_file()
    assert leases.live == 0 and leases.max_live == 1


@pytest.mark.parametrize("stage", ["_minimize", "_hessian", "_check_connectivity"])
def test_time_limit_ends_a_refinement_at_any_stage_and_md_continues(
    tmp_path, monkeypatch, stage
) -> None:
    # The Hessian and connectivity check record any Exception as their own failure and carry on, so
    # a limit they caught would end as saddle_unchecked. The clock jumps when the stage starts.
    clock = {"seconds": 0.0}
    original = getattr(pathway, stage)

    def late(*args, **kwargs):
        clock["seconds"] = 5 * 3600.0
        return original(*args, **kwargs)

    monkeypatch.setattr(pathway, stage, late)
    monkeypatch.setattr(
        "reactionflow.run.time", SimpleNamespace(monotonic=lambda: clock["seconds"])
    )
    leases = LeaseCounter()
    run = ReactionRun.create(tmp_path, config=run_config())

    summary = run.run(
        pair(0.6),
        runtime_provider=ScriptedRuntimeProvider(leases),
        pathway_calculator_provider=leases,
        total_steps=18,
        max_hours_per_barrier=4.0,
    )

    assert (summary.phase, summary.global_step, run.failure) == ("completed", 18, None)
    assert leases.live == 0 and leases.max_live == 1
    result = json.loads(next((tmp_path / "pathways").glob("*/result.json")).read_text())
    assert (result["status"], result["barrier_eV"]) == ("time_limit", None)
    assert "4 h" in result["message"]
    assert json.loads((tmp_path / "state.json").read_text())["barrier_seconds"] == 0.0


def test_time_limit_counts_across_jobs_too_short_to_finish_a_barrier(tmp_path, monkeypatch) -> None:
    # An interrupted refinement starts over when it resumes, so without a count that outlives each
    # 70 s job, this refinement would repeat forever under a 100 s limit.
    clock = {"seconds": 0.0, "job_ends": 70.0}

    class EndsWithTheJob(PairDoubleWell):
        def calculate(self, *args, **kwargs):
            clock["seconds"] += 10.0
            if clock["seconds"] >= clock["job_ends"]:
                raise KeyboardInterrupt("the job ended")
            super().calculate(*args, **kwargs)

    @contextmanager
    def calculators(_stage):
        yield EndsWithTheJob()

    def advance(run, atoms=None):
        clock["job_ends"] = clock["seconds"] + 70.0
        return run.run(
            atoms,
            runtime_provider=ScriptedRuntimeProvider(LeaseCounter()),
            pathway_calculator_provider=calculators,
            total_steps=18,
            max_hours_per_barrier=100 / 3600,
        )

    monkeypatch.setattr(
        "reactionflow.run.time", SimpleNamespace(monotonic=lambda: clock["seconds"])
    )
    with pytest.raises(KeyboardInterrupt, match="the job ended"):
        advance(ReactionRun.create(tmp_path, config=run_config()), pair(0.6))
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["phase"] == "refining" and 60.0 <= state["barrier_seconds"] <= 70.0

    summary = advance(ReactionRun.open(tmp_path))

    assert (summary.phase, summary.pathways) == ("completed", 1)
    result = json.loads(next((tmp_path / "pathways").glob("*/result.json")).read_text())
    assert result["status"] == "time_limit"


def test_reopen_refines_the_reverse_reaction_too_and_serializes_leases(
    tmp_path, monkeypatch
) -> None:
    leases = LeaseCounter()
    script = {1: 1.55, 2: 0.65}  # break, then re-form the same bond
    run = ReactionRun.create(tmp_path, config=run_config(observation_interval=1))
    with monkeypatch.context() as patch:
        patch.setattr("reactionflow.run.refine_pathway", interrupt_refinement)
        with pytest.raises(KeyboardInterrupt, match="before refinement"):
            run.run(
                pair(0.65),
                runtime_provider=ScriptedRuntimeProvider(leases, script=script),
                pathway_calculator_provider=leases,
                total_steps=2,
            )

    reopened = ReactionRun.open(tmp_path)
    assert reopened.phase == "refining"
    (representative,) = reopened.occurrences.records()
    (tmp_path / "segments/0001").mkdir()  # interrupted generation handoff
    summary = reopened.run(
        runtime_provider=ScriptedRuntimeProvider(leases, script=script),
        pathway_calculator_provider=leases,
        total_steps=2,
    )

    records = reopened.occurrences.records()
    assert [record.class_id for record in records] == [representative.class_id] * 2
    assert [record.is_representative for record in records] == [True, False]
    assert records[1].occurrence_id != representative.occurrence_id
    assert reopened.pending_pathway_ids == ()
    assert (summary.phase, summary.pathways) == ("completed", 2)
    assert len([path for path in (tmp_path / "pathways").iterdir() if path.is_dir()]) == 2
    refinement = ["relax_reactant", "relax_product", "neb"]
    assert leases.stages == ["md", "md", *refinement, "md", *refinement]
    assert leases.live == 0 and leases.max_live == 1
    assert not list(tmp_path.rglob("*.tmp"))


@pytest.mark.parametrize(
    "failure_status",
    ["unresolved", "collapsed", "relaxation_failed", "neb_failed", "ci_neb_failed", "failed"],
)
def test_every_occurrence_is_refined_after_a_failure_and_replays(
    tmp_path, monkeypatch, failure_status
) -> None:
    attempts = []

    def fail_first(candidate, **kwargs):
        attempts.append(candidate)
        if len(attempts) == 1:
            return PathwayOutcome(status=failure_status, images=(candidate.reactant,))
        return refine_pathway(candidate, **kwargs)

    def fail_frequencies(*_args, **_kwargs):
        raise RuntimeError("the saddle check can fail without stopping the run")

    monkeypatch.setattr("reactionflow.run.refine_pathway", fail_first)
    monkeypatch.setattr("reactionflow.pathway._hessian", fail_frequencies)
    leases = LeaseCounter()

    def advance(run, atoms=None):
        return run.run(
            atoms,
            # Break the bond, re-form it, and break it again.
            runtime_provider=ScriptedRuntimeProvider(leases, script={1: 1.55, 2: 0.65, 3: 1.55}),
            pathway_calculator_provider=leases,
            total_steps=3,
        )

    publish_checkpoint = ReactionRun._checkpoint

    def interrupt_second_boundary(run, runtime):
        if run.global_frame == 2:
            raise KeyboardInterrupt("after registration, before its checkpoint")
        publish_checkpoint(run, runtime)

    run = ReactionRun.create(tmp_path, config=run_config(observation_interval=1))
    with monkeypatch.context() as patch:
        patch.setattr(ReactionRun, "_checkpoint", interrupt_second_boundary)
        with pytest.raises(KeyboardInterrupt, match="before its checkpoint"):
            advance(run, pair(0.65))
    first, retry = run.occurrences.records()
    assert first.is_representative
    assert not retry.is_representative and retry.class_id == first.class_id
    first_result = tmp_path / "pathways" / first.occurrence_id / "result.json"
    original_result = first_result.read_bytes()
    assert json.loads(original_result)["status"] == failure_status

    publish_outcome = ReactionRun._publish_outcome

    def interrupt_after_publication(run, occurrence_id, outcome):
        publish_outcome(run, occurrence_id, outcome)
        raise KeyboardInterrupt("after immutable outcome publication")

    run = ReactionRun.open(tmp_path)  # Registration survived; its queued attempt did not.
    assert run.pending_pathway_ids == ()
    with monkeypatch.context() as patch:
        patch.setattr(ReactionRun, "_publish_outcome", interrupt_after_publication)
        with pytest.raises(KeyboardInterrupt, match="outcome publication"):
            advance(run)

    run = ReactionRun.open(tmp_path)
    # The replayed observation queued the retry exactly once.
    assert run.pending_pathway_ids == (retry.occurrence_id,)
    summary = advance(run)
    assert len(attempts) == 3  # Reopen reused the published outcome.
    assert first_result.read_bytes() == original_result
    retried = json.loads((tmp_path / "pathways" / retry.occurrence_id / "result.json").read_text())
    assert retried["status"] == "saddle_unchecked"
    assert retried["frequency_validation"]["status"] == "failed"
    # The third occurrence repeats a converged reaction and is refined as well.
    assert (summary.phase, summary.occurrences, summary.pathways) == ("completed", 3, 3)
    assert run.pending_pathway_ids == ()
    row = {}
    (reaction,) = _trajectory(tmp_path, row)
    assert row["pathways"] == {failure_status: 1, "saddle_unchecked": 2}
    assert reaction[1] == 3
    statuses = [result["status"] for result in reaction[2]]
    assert statuses == [failure_status, "saddle_unchecked", "saddle_unchecked"]


@pytest.mark.parametrize("pressure", [None, 0.0])
def test_run_restores_pending_monitor_then_refines_and_continues(tmp_path, pressure) -> None:
    initial = pair(0.6)
    if pressure is not None:
        initial.set_cell([10, 10, 10])
        initial.pbc = True
    leases = LeaseCounter()
    interrupted = ReactionRun.create(
        tmp_path,
        config=run_config(observation_interval=1, persistence_frames=2),
    )

    with pytest.raises(KeyboardInterrupt, match="scheduler interruption"):
        interrupted.run(
            initial,
            runtime_provider=ScriptedRuntimeProvider(leases, interrupt_after_calls=1),
            pathway_calculator_provider=leases,
            total_steps=4,
            pressure_GPa=pressure,
        )

    interrupted_state = json.loads((tmp_path / "state.json").read_text())
    assert (interrupted_state["phase"], interrupted_state["global_step"]) == ("running", 1)
    assert interrupted_state["detector_state"]["pending"]
    assert interrupted_state["active_checkpoint"] is not None

    reopened = ReactionRun.open(tmp_path)
    summary = reopened.run(
        runtime_provider=ScriptedRuntimeProvider(leases),
        pathway_calculator_provider=leases,
        total_steps=4,
        pressure_GPa=pressure,
    )

    assert (summary.phase, summary.generation, summary.global_step) == ("completed", 1, 4)
    assert (summary.occurrences, summary.pathways) == (1, 1)
    final_state = json.loads((tmp_path / "state.json").read_text())
    final_snapshot = ExactRestartSnapshot.read(
        tmp_path / final_state["active_checkpoint"] / "exact-restart"
    )
    control_atoms = assign_atom_ids(initial.copy())
    control = ScriptedExactRuntime(control_atoms)
    control.run(4)
    control_snapshot = control.snapshot()

    np.testing.assert_array_equal(final_snapshot.atoms.positions, control_snapshot.atoms.positions)
    assert final_snapshot.dynamics.metadata == control_snapshot.dynamics.metadata
    assert final_snapshot.calculator == control_snapshot.calculator
    result = json.loads(next((tmp_path / "pathways").glob("*/result.json")).read_text())
    if pressure is None:
        assert result["status"] == "saddle_validated"
        assert result["method"] == "neb" and result["barrier_quantity"] == "potential_energy"
    else:
        # This calculator has no stress. Record the SSNEB failure and resume
        # the exact MD state instead of silently falling back to fixed-cell NEB.
        assert result["status"] == "failed" and "stress" in result["message"]
        assert result["method"] == "ssneb" and result["pressure_GPa"] == pressure
    assert leases.live == 0 and leases.max_live == 1
    expected_stages = [
        "md",
        "md",
        "relax_reactant",
        "relax_product",
        "neb",
        "md",
    ]
    if pressure is not None:
        expected_stages = ["md", "md", "relax_reactant", "md"]
    assert leases.stages == expected_stages


def independent_run_config() -> ReactionRunConfig:
    return ReactionRunConfig(
        observation_interval=1,
        detector=BondDetectorConfig(
            persistence_frames=2,
            pair_thresholds={"H-H": (0.8, 1.2), "C-O": (0.8, 1.2)},
        ),
        candidate_stability_frames=2,
    )


def independent_pairs() -> Atoms:
    return Atoms("H2CO", positions=[[0, 0, 0], [0.6, 0, 0], [10, 0, 0], [10.6, 0, 0]])


def skipped_refinement(candidate, **_kwargs):
    return PathwayOutcome(status="failed", images=(candidate.reactant, candidate.product))


def interrupted_two_pair_run(tmp_path, monkeypatch, *, total_steps):
    """Stop in refinement of the first pair while the second pair's change is still pending."""

    original_run = ScriptedExactRuntime.run

    def run_both_pairs(runtime, steps):
        original_run(runtime, steps)
        if runtime.nsteps >= 3:
            runtime.atoms.positions[3, 0] = 11.55

    monkeypatch.setattr(ScriptedExactRuntime, "run", run_both_pairs)
    leases = LeaseCounter()
    initial = independent_pairs()
    run = ReactionRun.create(tmp_path, config=independent_run_config())
    with monkeypatch.context() as patch:
        patch.setattr("reactionflow.run.refine_pathway", interrupt_refinement)
        with pytest.raises(KeyboardInterrupt, match="before refinement"):
            run.run(
                initial,
                runtime_provider=ScriptedRuntimeProvider(leases),
                pathway_calculator_provider=leases,
                total_steps=total_steps,
            )
    assert run.phase == "refining" and run.global_frame == 3
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["detector_state"]["pending"]
    monkeypatch.setattr("reactionflow.run.refine_pathway", skipped_refinement)
    reopened = ReactionRun.open(tmp_path)
    summary = reopened.run(
        runtime_provider=ScriptedRuntimeProvider(leases),
        pathway_calculator_provider=leases,
        total_steps=total_steps,
    )
    return initial, reopened, summary


def test_reopen_after_local_confirmation_preserves_other_pending_region(tmp_path, monkeypatch):
    initial, reopened, summary = interrupted_two_pair_run(tmp_path, monkeypatch, total_steps=5)

    assert (summary.phase, summary.occurrences, summary.pathways) == ("completed", 2, 2)
    candidates = [
        reopened.occurrences.load(record.occurrence_id) for record in reopened.occurrences.records()
    ]
    assert [
        (item.atom_ids, item.reactant_frame, item.product_frame, item.observed_frame)
        for item in candidates
    ] == [((0, 1), 0, 1, 3), ((2, 3), 2, 3, 5)]
    assert all(item.resolved for item in candidates)
    final_state = json.loads((tmp_path / "state.json").read_text())
    final_snapshot = ExactRestartSnapshot.read(
        tmp_path / final_state["active_checkpoint"] / "exact-restart"
    )
    control = ScriptedExactRuntime(assign_atom_ids(initial.copy()))
    control.run(5)
    assert final_snapshot.dynamics.metadata == control.snapshot().dynamics.metadata
    np.testing.assert_array_equal(final_snapshot.atoms.positions, control.atoms.positions)


def test_completion_drains_other_pending_region_as_unresolved(tmp_path, monkeypatch):
    _, reopened, summary = interrupted_two_pair_run(tmp_path, monkeypatch, total_steps=3)

    assert (summary.phase, summary.occurrences, summary.pathways) == ("completed", 2, 1)
    (unresolved,) = [
        reopened.occurrences.load(record.occurrence_id)
        for record in reopened.occurrences.records()
        if not record.is_representative
    ]
    assert unresolved.atom_ids == (2, 3) and not unresolved.resolved
    assert (unresolved.reactant_frame, unresolved.product_frame) == (2, 3)
    leases = LeaseCounter()
    again = reopened.run(
        runtime_provider=ScriptedRuntimeProvider(leases),
        pathway_calculator_provider=leases,
        total_steps=3,
    )
    assert again == summary and leases.stages == []


def test_missing_tracker_checkpoint_does_not_reset_pending_history(tmp_path, monkeypatch):
    monkeypatch.setattr("reactionflow.run.refine_pathway", interrupt_refinement)
    leases = LeaseCounter()
    run = ReactionRun.create(tmp_path, config=run_config(observation_interval=1))
    with pytest.raises(KeyboardInterrupt, match="before refinement"):
        run.run(
            pair(0.6),
            runtime_provider=ScriptedRuntimeProvider(leases),
            pathway_calculator_provider=leases,
            total_steps=2,
        )
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["phase"] == "refining"
    shutil.rmtree(tmp_path / state["active_checkpoint"] / "tracker")
    with pytest.raises(FileNotFoundError):
        ReactionRun.open(tmp_path)


def test_refine_after_md_runs_md_through_and_then_refines(tmp_path, monkeypatch) -> None:
    path = pair_campaign(tmp_path, "pair")
    value = {
        **json.loads(path.read_text()),
        "refine_after_md": True,
        "reaction_run": run_config().to_dict(),
    }
    path.write_text(json.dumps(value))
    leases = LeaseCounter()
    adapter = ScriptedRuntimeProvider(leases)
    adapter.calculator = leases
    monkeypatch.setattr("reactionflow.cli.load_mlip_adapter", lambda *_: adapter)

    summary = run_selected_trajectory(CampaignConfig.load(path), index=0, environment={})

    # One unbroken segment, and the MD model is gone before refinement loads its own.
    assert (summary.phase, summary.generation, summary.pathways) == ("completed", 0, 1)
    assert leases.stages == ["md", "relax_reactant", "relax_product", "neb"]
    assert leases.live == 0 and leases.max_live == 1
    result = json.loads(next((tmp_path / "runs/pair/pathways").glob("*/result.json")).read_text())
    assert result["barrier_eV"] == pytest.approx(0.0625, abs=2e-4)


def test_refine_after_md_keeps_its_queue_across_interruptions(tmp_path, monkeypatch) -> None:
    def advance(leases, **provider):
        state = tmp_path / "state.json"
        config = run_config(observation_interval=1)
        run = (
            ReactionRun.open(tmp_path)
            if state.exists()
            else ReactionRun.create(tmp_path, config=config)
        )
        return run.run(
            pair(0.65) if run.phase == "new" else None,
            # Break the bond, re-form it, and break it again.
            runtime_provider=ScriptedRuntimeProvider(
                leases, script={1: 1.55, 2: 0.65, 3: 1.55}, **provider
            ),
            pathway_calculator_provider=leases,
            total_steps=3,
            refine_after_md=True,
        )

    def saved_state():
        state = json.loads((tmp_path / "state.json").read_text())
        return state["phase"], state["global_step"], len(state["pending_pathway_ids"])

    with pytest.raises(KeyboardInterrupt, match="scheduler interruption"):
        advance(LeaseCounter(), interrupt_after_calls=2)
    assert saved_state() == ("running", 2, 2)

    with monkeypatch.context() as patch:
        patch.setattr("reactionflow.run.refine_pathway", interrupt_refinement)
        with pytest.raises(KeyboardInterrupt, match="before refinement"):
            advance(LeaseCounter())
    assert saved_state() == ("refining", 3, 3)

    leases = LeaseCounter()
    summary = advance(leases)

    # The model is checked against the checkpoint once, MD does not run again, and each event is
    # refined once.
    assert leases.stages == ["md", *["relax_reactant", "relax_product", "neb"] * 3]
    assert (summary.phase, summary.generation, summary.pathways) == ("completed", 0, 3)


def test_refine_after_md_drains_queue_when_resumed_at_total_steps(tmp_path) -> None:
    config = run_config(observation_interval=1)
    run = ReactionRun.create(tmp_path, config=config)
    with pytest.raises(KeyboardInterrupt, match="scheduler interruption"):
        run.run(
            pair(0.65),
            runtime_provider=ScriptedRuntimeProvider(
                LeaseCounter(), script={1: 1.55, 2: 0.65}, interrupt_after_calls=2
            ),
            pathway_calculator_provider=LeaseCounter(),
            total_steps=4,
            refine_after_md=True,
        )
    state = json.loads((tmp_path / "state.json").read_text())
    assert (state["phase"], state["global_step"], len(state["pending_pathway_ids"])) == (
        "running",
        2,
        2,
    )

    leases = LeaseCounter()
    summary = ReactionRun.open(tmp_path).run(
        runtime_provider=ScriptedRuntimeProvider(leases, script={}),
        pathway_calculator_provider=leases,
        total_steps=2,
        refine_after_md=True,
    )
    assert (summary.phase, summary.global_step, summary.pathways) == ("completed", 2, 2)
    assert leases.stages == ["md", *["relax_reactant", "relax_product", "neb"] * 2]


def test_saved_frames_sorts_segments_numerically_and_ignores_non_numeric_dirs(tmp_path) -> None:
    from ase.io.trajectory import Trajectory

    run = ReactionRun.create(tmp_path, config=run_config())
    (tmp_path / "segments/scratch").mkdir(parents=True)
    with Trajectory(tmp_path / "segments/scratch/trajectory.traj", "w") as traj:
        frame = pair(0.9)
        frame.info["reactionflow_global_frame"] = 0
        traj.write(frame)
    for generation, x in ((2, 0.6), (10, 1.5)):
        folder = tmp_path / f"segments/{generation}"
        folder.mkdir(parents=True)
        with Trajectory(folder / "trajectory.traj", "w") as traj:
            frame = pair(x)
            frame.info["reactionflow_global_frame"] = 0
            traj.write(frame)

    saved = run._saved_frames(0, 0)
    assert saved[0].positions[1, 0] == pytest.approx(0.6)


def test_status_isolates_malformed_results_without_counting_or_crashing_campaign(tmp_path) -> None:
    loaded = CampaignConfig.load(pair_campaign(tmp_path, "bad", "good"))
    run_pair(tmp_path / "runs/bad")
    run_pair(tmp_path / "runs/good")

    (bad_result,) = (tmp_path / "runs/bad/pathways").glob("*/result.json")
    for payload in (
        {"status": "saddle_validated"},
        {"status": "saddle_validated", "barrier_eV": 0.1, "frequency_validation": {}},
        {"status": "stepwise", "steps": [{}]},
    ):
        bad_result.write_text(json.dumps(payload), encoding="utf-8")
        report = campaign_status(loaded)
        rows = {row["trajectory"]: row for row in report["trajectories"]}
        assert rows["bad"]["pathways"] == {}
        assert "1 result file" in rows["bad"]["unreadable"]
        assert rows["good"]["pathways"] == {"saddle_validated": 1}
        assert len(report["reactions"]) == 1
        assert report["reactions"][0]["trajectories"] == ["bad", "good"]
        assert len(report["reactions"][0]["barriers_eV"]) == 1

    # A corrupt step result must not be counted in pathways[status] before bond validation.
    step_dir = bad_result.parent / "step-1"
    step_dir.mkdir()
    (step_dir / "result.json").write_text(
        json.dumps(
            {
                "status": "saddle_validated",
                "barrier_eV": 0.2,
                "reactant_bonds": [[0]],
                "product_bonds": [],
            }
        ),
        encoding="utf-8",
    )
    bad_result.write_text(
        json.dumps({"status": "stepwise", "steps": [{"step": 1}]}), encoding="utf-8"
    )
    report = campaign_status(loaded)
    rows = {row["trajectory"]: row for row in report["trajectories"]}
    assert rows["bad"]["pathways"] == {"stepwise": 1}
    assert "1 result file" in rows["bad"]["unreadable"]
