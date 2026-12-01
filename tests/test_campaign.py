from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.io import write

from reactionflow import ComponentState, ExactRestartSnapshot, PathwayConfig
from reactionflow.campaign import CampaignConfig
from reactionflow.cli import main, resolve_task_index, run_selected_trajectory, visible_gpu
from reactionflow.run import ReactionRun, ReactionRunConfig


class _TestRuntime:
    def __init__(self, atoms: Atoms, *, nsteps: int = 0) -> None:
        self._atoms = atoms
        self._nsteps = nsteps

    @property
    def atoms(self) -> Atoms:
        return self._atoms

    @property
    def nsteps(self) -> int:
        return self._nsteps

    def run(self, steps: int) -> None:
        self._nsteps += steps

    def snapshot(self) -> ExactRestartSnapshot:
        return ExactRestartSnapshot(
            atoms=self._atoms,
            dynamics=ComponentState(
                kind="test.campaign-runtime",
                metadata={"nsteps": self._nsteps},
            ),
            calculator=ComponentState(kind="test.campaign-calculator"),
        )


class _TestAdapter:
    def __init__(self, trajectory, options) -> None:
        self.trajectory = trajectory
        self.options = options

    @contextmanager
    def start(self, atoms: Atoms):
        yield _TestRuntime(atoms)

    @contextmanager
    def restore(self, snapshot: ExactRestartSnapshot):
        yield _TestRuntime(snapshot.atoms, nsteps=int(snapshot.dynamics.metadata["nsteps"]))

    @contextmanager
    def calculator(self, _stage: str):
        raise AssertionError("a single inert atom should not launch a pathway")
        yield


FACTORY_CALLS: list[tuple[str, dict[str, object]]] = []


def create_test_adapter(*, trajectory, options):
    FACTORY_CALLS.append((trajectory.id, options))
    return _TestAdapter(trajectory, options)


def _campaign(tmp_path, *, count: int = 1, require_gpu: bool = False):
    structure = Atoms("He", positions=[[0, 0, 0]])
    structure.set_array("source_marker", np.asarray([7]))
    write(tmp_path / "structure.extxyz", structure)
    value = {
        "schema_version": 2,
        "structure": "structure.extxyz",
        "output_root": "runs",
        "require_gpu": require_gpu,
        "adapter_profiles": {
            "test": {
                "factory": f"{__name__}:create_test_adapter",
                "options": {"model": "test-model"},
            }
        },
        "reaction_run": {"observation_interval": 1},
        "trajectories": [
            {
                "id": f"trajectory-{index:04d}",
                "adapter_profile": "test",
                "total_steps": 2,
                "timestep_fs": 1.0,
                "temperature_K": 100.0 + index,
                "pressure_GPa": 20.0,
                "seed": index,
                "conditions": {"integrator": "npt"},
            }
            for index in range(count)
        ],
    }
    path = tmp_path / "campaign.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _profile_campaign(tmp_path, assignments: list[str]):
    path = _campaign(tmp_path, count=len(assignments))
    value = json.loads(path.read_text(encoding="utf-8"))
    adapter = value["adapter_profiles"]["test"]
    value["adapter_profiles"] = {
        name: {
            **adapter,
            "options": {"model": name},
        }
        for name in dict.fromkeys(assignments)
    }
    for trajectory, profile in zip(value["trajectories"], assignments, strict=True):
        trajectory["adapter_profile"] = profile
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def test_campaign_loads_relative_paths_and_arbitrary_trajectory_count(tmp_path) -> None:
    campaign = CampaignConfig.load(_campaign(tmp_path, count=130))

    assert set(campaign.trajectory_structures) == {tmp_path / "structure.extxyz"}
    assert campaign.output_root == tmp_path / "runs"
    assert len(campaign.trajectories) == 130
    assert campaign.trajectory(129).temperature_K == 229.0
    assert campaign.trajectory(129).conditions == {"integrator": "npt"}
    assert campaign.reaction_run.observation_interval == 1
    assert campaign.adapter_for(129) == campaign.adapter_profiles["test"]
    assert campaign.adapter_profile_for(129) == "test"


def test_reaction_regions_reach_two_bonds_unless_a_run_predates_them(tmp_path) -> None:
    path = _campaign(tmp_path)
    assert CampaignConfig.load(path).reaction_run.candidate_region_radius == 2
    value = json.loads(path.read_text(encoding="utf-8"))
    value["reaction_run"]["candidate_region_radius"] = None
    path.write_text(json.dumps(value), encoding="utf-8")
    assert CampaignConfig.load(path).reaction_run.candidate_region_radius is None

    # The state of a run started before local regions names no radius.
    stored = ReactionRunConfig().to_dict()
    del stored["candidate_region_radius"]
    assert ReactionRunConfig.from_dict(stored).candidate_region_radius is None
    with pytest.raises(ValueError, match="candidate_region_radius"):
        ReactionRunConfig(candidate_region_radius=-1)


def test_events_refine_in_steps_unless_a_run_predates_them(tmp_path) -> None:
    pathway = CampaignConfig.load(_campaign(tmp_path)).reaction_run.pathway
    assert (pathway.reactant_lookback, pathway.split_steps) == (10, True)

    # The state of a run started before step-by-step refinement names neither setting.
    stored = ReactionRunConfig().to_dict()
    del stored["pathway"]["reactant_lookback"], stored["pathway"]["split_steps"]
    pathway = ReactionRunConfig.from_dict(stored).pathway
    assert (pathway.reactant_lookback, pathway.split_steps) == (0, False)


def test_campaign_assigns_profiles_and_reports_counts(tmp_path, capsys) -> None:
    assignments = ["model-a"] * 4 + ["model-b"] * 2 + ["model-c"] * 2
    path = _profile_campaign(tmp_path, assignments)
    campaign = CampaignConfig.load(path)

    assert [campaign.adapter_profile_for(index) for index in range(8)] == assignments
    assert [campaign.adapter_for(index).options["model"] for index in range(8)] == assignments

    assert main(["validate", str(path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["adapter_profile_counts"] == {
        "model-a": 4,
        "model-b": 2,
        "model-c": 2,
    }
    assert report["trajectories"] == 8

    FACTORY_CALLS.clear()
    run_selected_trajectory(campaign, index=4, environment={})
    assert FACTORY_CALLS == [("trajectory-0004", {"model": "model-b"})]


def test_campaign_rejects_invalid_profile_configuration(tmp_path) -> None:
    path = _profile_campaign(tmp_path, ["model-a"])
    valid = json.loads(path.read_text(encoding="utf-8"))

    missing_assignment = json.loads(json.dumps(valid))
    del missing_assignment["trajectories"][0]["adapter_profile"]
    unknown_assignment = json.loads(json.dumps(valid))
    unknown_assignment["trajectories"][0]["adapter_profile"] = "missing"
    empty_profiles = {**valid, "adapter_profiles": {}}
    unsafe_profile = json.loads(json.dumps(valid))
    unsafe_profile["adapter_profiles"]["not safe"] = unsafe_profile["adapter_profiles"].pop(
        "model-a"
    )
    single_adapter_schema = {**valid, "schema_version": 1}
    top_level_adapter = {**valid, "adapter": valid["adapter_profiles"]["model-a"]}

    cases = [
        (missing_assignment, "must name an adapter profile"),
        (unknown_assignment, "references unknown adapter profile: 'missing'"),
        (empty_profiles, "must be a non-empty object"),
        (unsafe_profile, "profile name must be a safe non-empty identifier"),
        (single_adapter_schema, "unsupported campaign schema"),
        (top_level_adapter, "unknown campaign keys"),
    ]
    for value, message in cases:
        path.write_text(json.dumps(value), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            CampaignConfig.load(path)


def test_campaign_opens_with_settings_of_the_retired_frequency_check(tmp_path) -> None:
    path = _campaign(tmp_path)
    value = json.loads(path.read_text(encoding="utf-8"))
    pathway = {"active_radius": 4.0, "imaginary_frequency_cutoff_cm1": 50.0, "images": 5}
    value["reaction_run"]["pathway"] = pathway
    path.write_text(json.dumps(value), encoding="utf-8")

    assert CampaignConfig.load(path).reaction_run.pathway == PathwayConfig(images=5)

    value["reaction_run"]["pathway"] = {"active_radii": 4.0}
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match=r"unknown reaction_run\.pathway keys"):
        CampaignConfig.load(path)


def test_contract_uses_resolved_adapter_not_profile_name(tmp_path) -> None:
    path = _profile_campaign(tmp_path, ["model-a"])
    first = run_selected_trajectory(CampaignConfig.load(path), index=0, environment={})
    value = json.loads(path.read_text(encoding="utf-8"))
    value["adapter_profiles"]["renamed"] = value["adapter_profiles"].pop("model-a")
    value["trajectories"][0]["adapter_profile"] = "renamed"
    path.write_text(json.dumps(value), encoding="utf-8")

    assert run_selected_trajectory(CampaignConfig.load(path), index=0, environment={}) == first

    value["adapter_profiles"]["renamed"]["options"]["model"] = "changed-model"
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="scientific configuration changed"):
        run_selected_trajectory(CampaignConfig.load(path), index=0, environment={})


def test_task_mapping_requires_exactly_one_process_per_trajectory() -> None:
    assert (
        resolve_task_index(
            130,
            None,
            environment={"SLURM_NTASKS": "130", "SLURM_PROCID": "129"},
        )
        == 129
    )
    assert resolve_task_index(1, None, environment={}) == 0
    with pytest.raises(ValueError, match="exactly one task per trajectory"):
        resolve_task_index(
            130,
            None,
            environment={"SLURM_NTASKS": "128", "SLURM_PROCID": "0"},
        )
    with pytest.raises(ValueError, match="use --index"):
        resolve_task_index(2, None, environment={})
    with pytest.raises(ValueError, match="conflicts"):
        resolve_task_index(2, 0, environment={"SLURM_PROCID": "1"})


def test_gpu_worker_accepts_one_visible_device_and_rejects_shared_visibility() -> None:
    assert visible_gpu({"CUDA_VISIBLE_DEVICES": "GPU-abc"}) == "GPU-abc"
    with pytest.raises(RuntimeError, match="exactly one"):
        visible_gpu({"CUDA_VISIBLE_DEVICES": "0,1"})
    with pytest.raises(RuntimeError, match="exactly one"):
        visible_gpu({})


def test_selected_trajectory_runs_and_relaunch_is_idempotent(tmp_path, monkeypatch) -> None:
    FACTORY_CALLS.clear()
    path = _campaign(tmp_path)
    campaign = CampaignConfig.load(path)
    received = []
    original = ReactionRun.run

    def capture(self, *args, **kwargs):
        received.append(kwargs["pressure_GPa"])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ReactionRun, "run", capture)

    first = run_selected_trajectory(campaign, index=0, environment={})
    second = run_selected_trajectory(campaign, index=0, environment={})

    assert (first.phase, first.global_step) == ("completed", 2)
    assert second == first
    assert received == [20.0, 20.0]
    assert FACTORY_CALLS == [
        ("trajectory-0000", {"model": "test-model"}),
        ("trajectory-0000", {"model": "test-model"}),
    ]
    state = json.loads((tmp_path / "runs/trajectory-0000/state.json").read_text())
    assert state["phase"] == "completed"
    contract = json.loads((tmp_path / "runs/trajectory-0000/trajectory-contract.json").read_text())
    assert contract["trajectory_id"] == "trajectory-0000"

    changed = json.loads(path.read_text())
    changed["trajectories"][0]["temperature_K"] = 999.0
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="scientific configuration changed"):
        run_selected_trajectory(CampaignConfig.load(path), index=0, environment={})


def test_cli_validate_has_no_campaign_size_ceiling(tmp_path, capsys) -> None:
    path = _campaign(tmp_path, count=130)

    assert main(["validate", str(path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert len(report.pop("warnings")) == 2  # this toy has no cell at its pressure, and few steps
    assert report == {
        "adapter_profile_counts": {"test": 130},
        "structure_atoms": {"structure.extxyz": 1},
        "campaign": str(path),
        "require_gpu": False,
        "trajectories": 130,
    }


def test_cli_run_maps_slurm_rank_and_one_gpu_to_one_trajectory(
    tmp_path,
    capsys,
    monkeypatch,
) -> None:
    path = _campaign(tmp_path, require_gpu=True)
    monkeypatch.setenv("SLURM_NTASKS", "1")
    monkeypatch.setenv("SLURM_PROCID", "0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

    assert main(["run", str(path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["trajectory_id"] == "trajectory-0000"
    assert result["trajectory_index"] == 0
    assert result["phase"] == "completed"
    assert result["global_step"] == 2


def test_perlmutter_template_maps_four_local_cpu_monitors_to_four_gpus() -> None:
    script = (Path(__file__).parents[1] / "examples/perlmutter/run-campaign.sbatch").read_text()

    assert "#SBATCH --ntasks-per-node=4" in script
    assert "#SBATCH --gpus-per-task=1" in script
    assert "#SBATCH --cpus-per-task=32" in script
    assert 'srun --cpu-bind=cores reactionflow run "$campaign"' in script
    assert "--ntasks=32" not in script


def test_barrier_time_limit_defaults_to_four_hours_and_null_turns_it_off(tmp_path) -> None:
    path = _campaign(tmp_path)
    assert CampaignConfig.load(path).max_hours_per_barrier == 4.0
    value = json.loads(path.read_text())
    path.write_text(json.dumps({**value, "max_hours_per_barrier": None}))
    assert CampaignConfig.load(path).max_hours_per_barrier is None
    path.write_text(json.dumps({**value, "max_hours_per_barrier": 0}))
    with pytest.raises(ValueError, match="max_hours_per_barrier"):
        CampaignConfig.load(path)


def test_campaign_load_rejects_nonfinite_json_and_float_schema_version(tmp_path) -> None:
    path = _campaign(tmp_path)
    text = path.read_text(encoding="utf-8")

    for bad in ("NaN", "Infinity", "-Infinity"):
        path.write_text(text.replace("20.0", bad), encoding="utf-8")
        with pytest.raises(ValueError, match="non-finite"):
            CampaignConfig.load(path)

    value = json.loads(text)
    value["schema_version"] = 2.0
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version 2"):
        CampaignConfig.load(path)


def test_check_band_forwards_pressure_enforces_gpu_and_emits_valid_json(
    tmp_path, monkeypatch
) -> None:
    from reactionflow import cli
    from reactionflow.pathway import PathwayOutcome

    seen_pressures: list[float | None] = []

    class _CheckAdapter:
        def __init__(self, trajectory, _options) -> None:
            seen_pressures.append(trajectory.pressure_GPa)

        @contextmanager
        def calculator(self, _stage: str):
            yield object()

    path = _campaign(tmp_path, require_gpu=True)
    loaded = CampaignConfig.load(path)
    band_path = tmp_path / "band.extxyz"
    write(band_path, [Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]])] * 3)

    with pytest.raises(RuntimeError, match="GPU"):
        cli.check_band(loaded, band_path, index=0, pressure_GPa=5.0, environment={})

    monkeypatch.setattr(cli, "load_mlip_adapter", lambda spec, traj: _CheckAdapter(traj, None))
    monkeypatch.setattr(
        cli,
        "check_saddle",
        lambda images, calc, **kwargs: PathwayOutcome(
            status="saddle_validated",
            images=tuple(images),
            energies=(0.0, float("nan"), 0.0),
            barrier=0.5,
        ),
    )
    monkeypatch.setattr(
        cli,
        "largest_forces",
        lambda outcome, calc: {"first": None, "highest": 2.0, "last": 0.01},
    )

    out_path, result = cli.check_band(
        loaded, band_path, index=0, pressure_GPa=5.0, environment={"CUDA_VISIBLE_DEVICES": "0"}
    )
    assert seen_pressures == [5.0]
    assert "highest image carries a force" in str(result["message"])
    written = json.loads(out_path.read_text(encoding="utf-8"))
    assert written["energies_eV"] == [0.0, None, 0.0]


def test_wizard_parsers_reject_nonfinite_overflow_and_tilde_directories() -> None:
    from reactionflow import wizard

    with pytest.raises(ValueError, match="finite"):
        wizard._positive(float)("inf")
    with pytest.raises(ValueError, match="finite"):
        wizard._positive(float)("nan")
    with pytest.raises(ValueError, match="too large"):
        wizard._numbers("0:1e308:1e-308")
    with pytest.raises(ValueError, match="finite"):
        wizard._numbers("0:inf:1")
    with pytest.raises(ValueError, match="too large"):
        wizard._numbers("0:100000:1")
    with pytest.raises(ValueError, match="finite"):
        wizard._keywords("scale=NaN")
    with pytest.raises(ValueError, match="finite"):
        wizard._keywords("opts=[1,Infinity]")
    assert wizard._keywords("scale=0.5 mode=auto") == {"scale": 0.5, "mode": "auto"}
    with pytest.raises(ValueError, match="relative"):
        wizard._relative_directory("~/runs")
    assert wizard._relative_directory("runs") == "runs"
