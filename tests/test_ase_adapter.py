from __future__ import annotations

import hashlib
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from reactionflow.adapters.ase import ASECalculatorAdapter
from reactionflow.campaign import AdapterSpec, TrajectorySpec
from reactionflow.mlip import load_mlip_adapter


class HarmonicSolid(Calculator):
    implemented_properties: ClassVar[list[str]] = ["energy", "forces", "stress"]

    def __init__(self, *, scale: float = 1.0) -> None:
        super().__init__()
        self.scale = scale

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        positions = self.atoms.positions
        self.results = {
            "energy": float(0.5 * self.scale * np.sum(positions**2)),
            "forces": -self.scale * positions.copy(),
            "stress": np.zeros(6),
        }


def create_harmonic_calculator(*, scale: float = 1.0) -> Calculator:
    return HarmonicSolid(scale=scale)


def create_invalid_calculator() -> object:
    return object()


def _trajectory(**overrides) -> TrajectorySpec:
    value = {
        "id": "generic-mlip",
        "total_steps": 6,
        "timestep_fs": 0.25,
        "temperature_K": 300.0,
        "pressure_GPa": 0.1,
        "seed": 77,
        "conditions": {
            "hydrostatic": True,
            "thermostat_tau_fs": 25.0,
            "barostat_tau_fs": 250.0,
        },
        **overrides,
    }
    return TrajectorySpec.from_dict(value)


def _atoms() -> Atoms:
    return Atoms(
        "H2",
        positions=[[0.2, 0.1, 0.3], [1.1, 0.4, 0.2]],
        cell=[5.0, 5.0, 5.0],
        pbc=True,
    )


def _options(model: Path) -> dict[str, object]:
    return {
        "calculator_factory": f"{__name__}:create_harmonic_calculator",
        "calculator_kwargs": {"scale": 0.5},
        "model_files": [str(model)],
        "packages": ["ase"],
    }


def test_campaign_factory_loads_a_configured_ase_calculator(tmp_path) -> None:
    model = tmp_path / "model.ckpt"
    model.write_bytes(b"weights-v1")
    spec = AdapterSpec(
        factory="reactionflow.adapters.ase:create_adapter",
        options=_options(model),
    )

    adapter = load_mlip_adapter(spec, _trajectory())

    assert isinstance(adapter, ASECalculatorAdapter)
    with adapter.calculator("neb") as calculator:
        assert isinstance(calculator, HarmonicSolid)
        assert calculator.scale == 0.5


def test_generic_adapter_restart_matches_uninterrupted_npt_exactly(tmp_path) -> None:
    model = tmp_path / "model.ckpt"
    model.write_bytes(b"weights-v1")
    adapter = ASECalculatorAdapter(trajectory=_trajectory(), options=_options(model))

    uninterrupted_atoms = _atoms()
    with adapter.start(uninterrupted_atoms) as uninterrupted:
        uninterrupted.run(6)
        uninterrupted_snapshot = uninterrupted.snapshot()

    split_atoms = _atoms()
    with adapter.start(split_atoms) as split:
        split.run(2)
        checkpoint = split.snapshot()
    with adapter.restore(checkpoint) as resumed:
        resumed.run(4)
        resumed_snapshot = resumed.snapshot()

    assert resumed_snapshot.calculator == uninterrupted_snapshot.calculator
    assert resumed_snapshot.dynamics.metadata == uninterrupted_snapshot.dynamics.metadata
    for name in resumed_snapshot.atoms.arrays:
        np.testing.assert_array_equal(
            resumed_snapshot.atoms.arrays[name],
            uninterrupted_snapshot.atoms.arrays[name],
        )
    np.testing.assert_array_equal(
        resumed_snapshot.atoms.cell.array,
        uninterrupted_snapshot.atoms.cell.array,
    )
    for name in resumed_snapshot.dynamics.arrays:
        np.testing.assert_array_equal(
            resumed_snapshot.dynamics.arrays[name],
            uninterrupted_snapshot.dynamics.arrays[name],
        )


def test_model_file_and_environment_are_bound_to_exact_restart(tmp_path) -> None:
    model = tmp_path / "model.ckpt"
    model.write_bytes(b"weights-v1")
    adapter = ASECalculatorAdapter(trajectory=_trajectory(), options=_options(model))

    with adapter.start(_atoms()) as runtime:
        checkpoint = runtime.snapshot()

    metadata = checkpoint.calculator.metadata
    assert metadata["model_files"] == {str(model): hashlib.sha256(b"weights-v1").hexdigest()}
    assert metadata["package_versions"]["ase"]

    model.write_bytes(b"weights-v2")
    changed_adapter = ASECalculatorAdapter(trajectory=_trajectory(), options=_options(model))
    with (
        pytest.raises(ValueError, match="differs from the checkpoint"),
        changed_adapter.restore(checkpoint),
    ):
        pass


def test_generic_adapter_rejects_invalid_configuration_and_factory(tmp_path) -> None:
    model = tmp_path / "model.ckpt"
    model.write_bytes(b"weights")

    with pytest.raises(ValueError, match="calculator_factory"):
        ASECalculatorAdapter(trajectory=_trajectory(), options={})
    with pytest.raises(ValueError, match="unknown ASE calculator adapter options"):
        ASECalculatorAdapter(
            trajectory=_trajectory(),
            options={**_options(model), "mystery": True},
        )
    with pytest.raises(TypeError, match="model_files"):
        ASECalculatorAdapter(
            trajectory=_trajectory(),
            options={**_options(model), "model_files": str(model)},
        )
    with pytest.raises(ValueError, match="unknown ASE trajectory conditions"):
        ASECalculatorAdapter(
            trajectory=_trajectory(conditions={"unknown": True}),
            options=_options(model),
        )

    invalid = ASECalculatorAdapter(
        trajectory=_trajectory(),
        options={
            "calculator_factory": f"{__name__}:create_invalid_calculator",
            "model_files": [str(model)],
        },
    )
    with pytest.raises(TypeError, match="not an ASE Calculator"), invalid.calculator("neb"):
        pass


def test_generic_adapter_requires_each_declared_model_file(tmp_path) -> None:
    missing = tmp_path / "missing.ckpt"
    adapter = ASECalculatorAdapter(trajectory=_trajectory(), options=_options(missing))

    with pytest.raises(FileNotFoundError, match="model file is missing"), adapter.start(_atoms()):
        pass


def test_torch_device_sets_deterministic_inference_and_records_it(tmp_path, monkeypatch) -> None:
    from contextlib import nullcontext

    from reactionflow.adapters import _torch

    model = tmp_path / "model.ckpt"
    model.write_bytes(b"weights")
    loaded = []
    monkeypatch.setattr(_torch, "_load_torch", lambda device: loaded.append(device) or "torch")
    monkeypatch.setattr(_torch, "_preserve_rng", lambda torch: nullcontext())
    monkeypatch.setattr(_torch, "_torch_environment", lambda torch, device: {"device": device})
    adapter = ASECalculatorAdapter(
        trajectory=_trajectory(), options={**_options(model), "torch_device": "cpu"}
    )

    with adapter.start(_atoms()) as runtime:
        checkpoint = runtime.snapshot()

    assert loaded == ["cpu"]
    assert checkpoint.calculator.metadata["device"] == "cpu"
    with pytest.raises(ValueError, match="torch_device"):
        ASECalculatorAdapter(
            trajectory=_trajectory(), options={**_options(model), "torch_device": "gpu"}
        )


def test_perlmutter_setup_keeps_torchani_as_the_default() -> None:
    root = Path(__file__).parents[1]
    setup = (root / "scripts/setup-perlmutter-ani1xnr.sh").read_text(encoding="utf-8")
    requirements = (root / "requirements/perlmutter-ani1xnr.txt").read_text(encoding="utf-8")
    guide = (root / "docs/campaigns.md").read_text(encoding="utf-8")

    assert "module load pytorch/2.11.0" in setup
    assert "PYTHONUSERBASE" in setup
    assert "perlmutter-ani1xnr.txt" in setup
    assert "reactionflow prepare" in setup
    assert "torchani==2.8.4" in requirements
    assert "setup-perlmutter-ani1xnr.sh" in guide
    assert "setup-perlmutter.sh" not in guide


def test_restore_does_not_mutate_snapshot_and_start_detaches_calc_on_error(tmp_path) -> None:
    model = tmp_path / "model.ckpt"
    model.write_bytes(b"weights-v1")
    adapter = ASECalculatorAdapter(trajectory=_trajectory(), options=_options(model))

    atoms = _atoms()
    atoms.info["external_field"] = np.array([0.0, 0.0, 0.0])
    with adapter.start(atoms) as runtime:
        runtime.run(2)
        checkpoint = runtime.snapshot()

    saved_positions = checkpoint.atoms.positions.copy()
    saved_momenta = checkpoint.atoms.get_momenta().copy()
    with adapter.restore(checkpoint) as resumed:
        resumed.atoms.info["external_field"][0] = 9.0
        resumed.run(3)

    assert checkpoint.atoms.calc is None
    np.testing.assert_array_equal(checkpoint.atoms.positions, saved_positions)
    np.testing.assert_array_equal(checkpoint.atoms.get_momenta(), saved_momenta)
    np.testing.assert_array_equal(checkpoint.atoms.info["external_field"], np.zeros(3))

    bad_atoms = _atoms()
    bad_adapter = ASECalculatorAdapter(
        trajectory=_trajectory(conditions={"thermostat_tau_fs": -1.0}),
        options=_options(model),
    )
    with pytest.raises(ValueError, match="thermostat_tau_fs"), bad_adapter.start(bad_atoms):
        pass
    assert bad_atoms.calc is None


@pytest.mark.parametrize("flag", ["hydrostatic", "zero_total_momentum", "disable_cell_langevin"])
def test_ase_dynamics_rejects_non_boolean_condition_flags(tmp_path, flag) -> None:
    model = tmp_path / "model.ckpt"
    model.write_bytes(b"weights")
    adapter = ASECalculatorAdapter(
        trajectory=_trajectory(conditions={flag: "false"}),
        options=_options(model),
    )
    atoms = _atoms()
    with pytest.raises(TypeError, match=f"{flag} must be a boolean"), adapter.start(atoms):
        pass
    assert atoms.calc is None


_TRACKED_CLOSES: list[bool] = []


class _TrackingCalculator(HarmonicSolid):
    def __init__(self, *, cfg: dict[str, object], scale: float = 1.0) -> None:
        super().__init__(scale=scale)
        cfg["mutated"] = True

    def close(self) -> None:
        _TRACKED_CLOSES.append(True)


def _create_tracking_calculator(*, cfg: dict[str, object]) -> Calculator:
    return _TrackingCalculator(cfg=cfg)


def test_ase_calculator_hardening_closes_leaks_copies_kwargs_and_checks_device_and_paths(
    tmp_path, monkeypatch
) -> None:
    from contextlib import nullcontext

    from reactionflow.adapters import _torch

    _TRACKED_CLOSES.clear()
    model = tmp_path / "model.ckpt"
    model.write_bytes(b"weights")
    relocated = tmp_path / "moved.ckpt"
    relocated.write_bytes(b"weights")
    nested_cfg: dict[str, object] = {"nested": [1, 2]}
    options = {
        "calculator_factory": f"{__name__}:_create_tracking_calculator",
        "calculator_kwargs": {"cfg": nested_cfg},
        "model_files": [str(model)],
        "packages": ["ase"],
        "torch_device": "cpu",
    }
    monkeypatch.setattr(_torch, "_load_torch", lambda device: "torch")
    monkeypatch.setattr(_torch, "_preserve_rng", lambda torch: nullcontext())
    env_state = {"device": "cpu", "num_threads": 4}
    monkeypatch.setattr(_torch, "_torch_environment", lambda torch, device: dict(env_state))

    adapter = ASECalculatorAdapter(trajectory=_trajectory(), options=options)
    nested_cfg["nested"].append(99)
    with adapter.start(_atoms()) as runtime:
        checkpoint = runtime.snapshot()
    assert checkpoint.calculator.metadata["calculator_kwargs"]["cfg"] == {"nested": [1, 2]}
    assert len(_TRACKED_CLOSES) == 1

    # Environment drift on lease 2+ is caught and the newly constructed calculator is closed.
    env_state["num_threads"] = 8
    with pytest.raises(ValueError, match="changed during the run"), adapter.calculator("neb"):
        pass
    assert len(_TRACKED_CLOSES) == 2

    # Relocated identical model file resumes cleanly, while changing device refuses.
    env_state["num_threads"] = 4
    moved_adapter = ASECalculatorAdapter(
        trajectory=_trajectory(),
        options={
            **options,
            "calculator_kwargs": {"cfg": {"nested": [1, 2]}},
            "model_files": [str(relocated)],
        },
    )
    with moved_adapter.restore(checkpoint):
        pass

    gpu_adapter = ASECalculatorAdapter(
        trajectory=_trajectory(),
        options={
            **options,
            "calculator_kwargs": {"cfg": {"nested": [1, 2]}},
            "torch_device": "cuda",
        },
    )
    monkeypatch.setattr(
        _torch, "_torch_environment", lambda torch, device: {"device": device, "num_threads": 4}
    )
    with (
        pytest.raises(ValueError, match="differs from the checkpoint"),
        gpu_adapter.restore(checkpoint),
    ):
        pass
