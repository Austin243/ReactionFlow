from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from contextlib import nullcontext
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from reactionflow.adapters import _torch, ani1xnr
from reactionflow.adapters.ani1xnr import ANI1xnrAdapter
from reactionflow.campaign import CampaignConfig, TrajectorySpec


class HarmonicSolid(Calculator):
    implemented_properties: ClassVar[list[str]] = ["energy", "forces", "stress"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        positions = self.atoms.positions
        self.results = {
            "energy": float(0.5 * np.sum(positions**2)),
            "forces": -positions.copy(),
            "stress": np.zeros(6),
        }


def _trajectory(**overrides) -> TrajectorySpec:
    value = {
        "id": "test",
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


def _fake_backend(monkeypatch, tmp_path) -> dict[str, object]:
    """Cache stand-in weights and replace Torch and TorchANI; return matching adapter options."""

    weights = tmp_path / "ani1xnr/StateDicts/ani1xnr.pt"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"weights")
    monkeypatch.setattr(ani1xnr, "MODEL_SHA256", hashlib.sha256(b"weights").hexdigest())
    monkeypatch.setattr(ani1xnr, "require_package", lambda *args: None)
    monkeypatch.setattr(_torch, "_load_torch", lambda device: None)
    monkeypatch.setattr(_torch, "_preserve_rng", lambda torch: nullcontext())
    monkeypatch.setattr(_torch, "_torch_environment", lambda torch, device: {"device": device})
    monkeypatch.setattr(_torch, "version", lambda name: "test-version")
    monkeypatch.setattr(ANI1xnrAdapter, "_new_calculator", lambda self: HarmonicSolid())
    return {"device": "cpu", "cache_dir": str(tmp_path)}


def test_adapter_validates_configuration_without_importing_optional_backend(
    monkeypatch, tmp_path
) -> None:
    options = _fake_backend(monkeypatch, tmp_path)
    adapter = ANI1xnrAdapter(
        trajectory=_trajectory(),
        options={**options, "device": "cuda", "model_index": 0, "dtype": "float32"},
    )
    assert (adapter.device, adapter.model_index, adapter.dtype) == ("cuda", 0, "float32")

    with pytest.raises(ValueError, match="unknown ANI-1xnr adapter options"):
        ANI1xnrAdapter(trajectory=_trajectory(), options={**options, "mystery": True})
    with pytest.raises(ValueError, match="unknown ASE trajectory conditions"):
        ANI1xnrAdapter(
            trajectory=_trajectory(conditions={"unknown": True}),
            options=options,
        )


def test_adapter_restart_matches_uninterrupted_npt_exactly(monkeypatch, tmp_path) -> None:
    options = _fake_backend(monkeypatch, tmp_path)
    adapter = ANI1xnrAdapter(trajectory=_trajectory(), options=options)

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


def test_adapter_rejects_changed_calculator_contract(monkeypatch, tmp_path) -> None:
    options = _fake_backend(monkeypatch, tmp_path)
    adapter = ANI1xnrAdapter(trajectory=_trajectory(), options=options)
    with adapter.start(_atoms()) as runtime:
        checkpoint = runtime.snapshot()

    monkeypatch.setattr(
        _torch, "_torch_environment", lambda torch, device: {"device": device, "changed": True}
    )
    resubmitted = ANI1xnrAdapter(trajectory=_trajectory(), options=options)
    with (
        pytest.raises(ValueError, match="differs from the checkpoint"),
        resubmitted.restore(checkpoint),
    ):
        pass


def test_checked_in_acn_campaign_and_slurm_shape() -> None:
    root = Path(__file__).parents[1]
    example = root / "examples/perlmutter/acn_20gpa_ani1xnr"
    campaign = CampaignConfig.load(example / "campaign.json")

    assert len(campaign.trajectories) == 4
    assert [trajectory.temperature_K for trajectory in campaign.trajectories] == [
        100.0,
        300.0,
        500.0,
        700.0,
    ]
    assert [trajectory.seed for trajectory in campaign.trajectories] == [11, 22, 33, 44]
    assert {trajectory.pressure_GPa for trajectory in campaign.trajectories} == {20.0}
    assert {trajectory.total_steps for trajectory in campaign.trajectories} == {1000}
    assert {campaign.adapter_for(index).factory for index in range(4)} == {
        "reactionflow.adapters.ani1xnr:create_adapter"
    }
    assert len(campaign.structure_for(0).read_text(encoding="utf-8").splitlines()) == 194

    script = (example / "submit.sbatch").read_text(encoding="utf-8")
    for directive in (
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=4",
        "#SBATCH --ntasks-per-node=4",
        "#SBATCH --gpus-per-task=1",
        "#SBATCH --cpus-per-task=32",
    ):
        assert directive in script
    assert "module load pytorch/2.11.0" in script
    assert "srun --cpu-bind=cores" in script
    assert (
        'repo_root="${REACTIONFLOW_ROOT:-${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is unset}}"' in script
    )
    assert 'repo_root="$(cd "$repo_root" && pwd -P)"' in script
    assert "BASH_SOURCE[0]" not in script

    raw = json.loads((example / "campaign.json").read_text(encoding="utf-8"))
    assert raw["adapter_profiles"]["ani1xnr"]["options"]["model_index"] == 0


def test_setup_uses_nersc_pytorch_module_and_pinned_weights() -> None:
    root = Path(__file__).parents[1]
    setup = (root / "scripts/setup-perlmutter-ani1xnr.sh").read_text(encoding="utf-8")
    adapter = (root / "src/reactionflow/adapters/ani1xnr.py").read_text(encoding="utf-8")

    assert "module load pytorch/2.11.0" in setup
    assert "PYTHONUSERBASE" in setup
    assert 'reactionflow prepare "$campaign"' in setup
    assert "revision=MODEL_REVISION" in adapter
    assert "digest != MODEL_SHA256" in adapter


def test_submitted_copy_resolves_checkout_from_slurm_submit_dir(tmp_path) -> None:
    root = Path(__file__).parents[1]
    repository = tmp_path / "ReactionFlow"
    spool = tmp_path / "spool"
    fake_bin = tmp_path / "bin"
    capture = tmp_path / "capture.txt"
    executable = repository / ".perlmutter-python/bin/reactionflow"
    campaign = repository / "examples/perlmutter/acn_20gpa_ani1xnr/campaign.json"
    for directory in (spool, fake_bin, executable.parent, campaign.parent):
        directory.mkdir(parents=True, exist_ok=True)
    executable.write_text("#!/bin/bash\n", encoding="utf-8")
    executable.chmod(0o755)
    campaign.write_text("{}\n", encoding="utf-8")

    module = fake_bin / "module"
    module.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    module.chmod(0o755)
    srun = fake_bin / "srun"
    srun.write_text(
        "#!/bin/bash\n"
        'printf \'%s\\n\' "$PYTHONUSERBASE" "$REACTIONFLOW_MODEL_CACHE" "$*" > "$CAPTURE"\n',
        encoding="utf-8",
    )
    srun.chmod(0o755)

    copied_script = spool / "slurm_script"
    shutil.copy2(root / "examples/perlmutter/acn_20gpa_ani1xnr/submit.sbatch", copied_script)
    environment = dict(os.environ)
    environment.update(
        PATH=f"{fake_bin}:{environment['PATH']}",
        SLURM_SUBMIT_DIR=str(repository),
        CAPTURE=str(capture),
    )
    for name in (
        "REACTIONFLOW_ROOT",
        "REACTIONFLOW_PYTHONUSERBASE",
        "REACTIONFLOW_MODEL_CACHE",
    ):
        environment.pop(name, None)

    completed = subprocess.run(
        ["bash", str(copied_script)],
        cwd=spool,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    python_base, model_cache, command = capture.read_text(encoding="utf-8").splitlines()
    assert python_base == str(repository / ".perlmutter-python")
    assert model_cache == str(repository / ".cache/models")
    assert str(executable) in command
    assert str(campaign) in command


def test_ani1xnr_validates_bounds_and_stages_verified_downloads(tmp_path, monkeypatch) -> None:
    import sys
    from types import ModuleType

    monkeypatch.setattr(ani1xnr, "require_package", lambda *args: None)
    with pytest.raises(ValueError, match="cache_dir"):
        ani1xnr.prepare({"cache_dir": "relative"})
    with pytest.raises(ValueError, match="0 to 7"):
        ani1xnr.prepare({"cache_dir": str(tmp_path), "model_index": 8})

    good = b"verified-ani1xnr-weights"
    monkeypatch.setattr(ani1xnr, "MODEL_SHA256", hashlib.sha256(good).hexdigest())
    payloads = iter([b"corrupt-weights", good])

    def fake_download(*, local_dir, filename, **_kwargs):
        target = Path(local_dir) / filename
        target.write_bytes(next(payloads))
        return str(target)

    hub = ModuleType("huggingface_hub")
    hub.hf_hub_download = fake_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)

    options = {"cache_dir": str(tmp_path)}
    with pytest.raises(ValueError, match="SHA-256"):
        ani1xnr.prepare(options, download=True)
    cached = tmp_path / "ani1xnr/StateDicts/ani1xnr.pt"
    assert not cached.exists()

    files = ani1xnr.prepare(options, download=True)
    assert files["checkpoint"] == cached
    assert cached.read_bytes() == good
