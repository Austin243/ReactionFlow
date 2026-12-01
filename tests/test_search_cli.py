from __future__ import annotations

import fcntl
import json
import subprocess
import sys
from typing import ClassVar

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms
from ase.io import write

from reactionflow.campaign import CampaignConfig
from reactionflow.cli import main
from reactionflow.detection import BondDetectorConfig
from reactionflow.search import cli as search_cli
from reactionflow.search import records
from reactionflow.search.eon import ProcessResult

MD = {
    "schema_version": 2,
    "structure": "start.extxyz",
    "output_root": "md-runs",
    "require_gpu": False,
    "adapter_profiles": {"fixture": {"factory": "not_imported:factory"}},
    "trajectories": [
        {
            "id": "a",
            "adapter_profile": "fixture",
            "total_steps": 1,
            "timestep_fs": 1,
            "temperature_K": 0,
            "seed": 1,
        }
    ],
}


class DoubleWell(Calculator):
    implemented_properties: ClassVar[list[str]] = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        x, y, z = self.atoms.positions[0]
        self.results = {
            "energy": (x * x - 1) ** 2 + y * y + z * z,
            "forces": np.array([[-4 * x * (x * x - 1), -2 * y, -2 * z]]),
        }


class Backend:
    """Stands in for EON: the saddle at x=0 joins the minima at x=-1 and x=+1."""

    searches = 0
    detector = None

    def __init__(self, calculator, settings, temperature_K, detector):
        assert isinstance(calculator, DoubleWell)
        self.calculator = calculator
        self.contract = {"backend": "fixture"}
        Backend.detector = detector

    def energy(self, atoms):
        atoms = atoms.copy()
        atoms.calc = self.calculator
        return atoms.get_potential_energy()

    def relax(self, atoms):
        return atoms, self.energy(atoms)

    def search(self, atoms, *, seed):
        Backend.searches += 1
        saddle, product = atoms.copy(), atoms.copy()
        saddle.positions[0, 0] = 0
        product.positions[0, 0] = -atoms.positions[0, 0]
        energies = [self.energy(item) for item in (atoms, saddle, product)]
        return ProcessResult("good", "", saddle, product, *energies, 1e13, 1e13)

    def same(self, first, first_energy, second, second_energy):
        return np.allclose(first.positions, second.positions)


@pytest.fixture(autouse=True)
def no_scheduler_environment(monkeypatch):
    for name in ("SLURM_NTASKS", "SLURM_PROCID"):
        monkeypatch.delenv(name, raising=False)


def campaign(tmp_path, atoms=None, **overrides):
    if atoms is None:
        atoms = Atoms("H", positions=[[-1, 0, 0]], cell=[12, 12, 12], pbc=True)
    write(tmp_path / "start.extxyz", atoms)
    value = {
        "schema_version": 2,
        "mode": "eon",
        "structure": "start.extxyz",
        "output_root": "runs",
        "require_gpu": False,
        "adapter": {
            "factory": "reactionflow.adapters.ase:create_adapter",
            "options": {"calculator_factory": f"{__name__}:DoubleWell"},
        },
        "akmc": {"steps": 1, "confidence": 0.5, "seed": 7},
        **overrides,
    }
    path = tmp_path / "campaign.json"
    path.write_text(json.dumps(value))
    return path


def forbid_resources(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("offline command attempted to load a backend or model")

    monkeypatch.setattr(search_cli, "EONBackend", unexpected)
    monkeypatch.setattr(search_cli, "load_mlip_adapter", unexpected)
    monkeypatch.setattr(records, "ensure_directory", unexpected)


def test_validate_and_status_are_offline(tmp_path, monkeypatch, capsys):
    path = campaign(tmp_path, adapter={"factory": "uninstalled_model:create_adapter"})
    forbid_resources(monkeypatch)
    assert main(["validate", str(path)]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["mode"] == "eon" and output["tasks"] == 1 and output["atoms"] == 1
    assert main(["status", str(path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "not_started"
    assert not (tmp_path / "runs").exists()
    # A free molecule's rate also depends on its rotations, which harmonic prefactors omit.
    molecule = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]], cell=[12, 12, 12])
    with pytest.raises(ValueError, match="harmonic prefactors"):
        main(["validate", str(campaign(tmp_path, molecule))])
    assert main(["validate", str(campaign(tmp_path, molecule, eon={"prefactor": 1e13}))]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["rigid_rotation"] and not output["warnings"]
    # One fixed atom cannot stop a molecule turning about it.
    molecule.set_constraint(FixAtoms(indices=[0]))
    assert main(["validate", str(campaign(tmp_path, molecule, eon={"prefactor": 1e13}))]) == 0
    output = json.loads(capsys.readouterr().out)
    assert not output["rigid_rotation"] and "turning" in output["warnings"][0]
    with pytest.raises(ValueError, match="force_metric"):
        main(["validate", str(campaign(tmp_path, eon={"force_metric": "max"}))])


def test_run_resume_and_read_only_status(tmp_path, monkeypatch, capsys):
    path = campaign(tmp_path)
    monkeypatch.setattr(search_cli, "EONBackend", Backend)
    Backend.searches = 0
    assert main(["run", str(path), "--index", "0"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["steps"] == 1 and output["current"] == "state-000001"
    assert output["attempt_statuses"] == {"new": 1, "repeat": 2}
    row = output["step_rows"][0]
    assert row["barrier_eV"] == pytest.approx(1) and row["bonds"] == "no bond change"
    assert main(["run", str(path)]) == 0
    capsys.readouterr()
    assert Backend.searches == 3
    (tmp_path / "start.extxyz").unlink()
    root = tmp_path / "runs"
    before = {
        p.relative_to(root): (p.stat().st_mtime_ns, p.stat().st_size) for p in root.rglob("*")
    }
    forbid_resources(monkeypatch)
    assert main(["status", str(path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == output
    assert main(["status", str(path)]) == 0
    assert "state-000000 -> state-000001" in capsys.readouterr().out
    after = {p.relative_to(root): (p.stat().st_mtime_ns, p.stat().st_size) for p in root.rglob("*")}
    assert before == after


def test_a_field_on_a_freely_turning_molecule_needs_rotation_kept(tmp_path, monkeypatch):
    from reactionflow.adapters.ase import ASECalculatorAdapter

    monkeypatch.setattr(ASECalculatorAdapter, "external_field", lambda self, atoms: np.ones(3))
    monkeypatch.setattr(search_cli, "EONBackend", Backend)
    molecule = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]], cell=[12, 12, 12])
    path = campaign(tmp_path, molecule, eon={"prefactor": 1e13})
    with pytest.raises(ValueError, match="rigid_rotation false"):
        main(["run", str(path)])


def test_status_counts_failed_searches_that_kept_a_saddle(tmp_path, monkeypatch, capsys):
    class Rejected(Backend):
        def search(self, atoms, *, seed):
            result = super().search(atoms, seed=seed)
            if Backend.searches > 1:
                return result
            minima = ((atoms, result.reactant_energy), (result.product, result.product_energy))
            return ProcessResult(
                "failed", "not connected", saddle=result.saddle, saddle_energy=1.0, minima=minima
            )

    path = campaign(tmp_path)
    monkeypatch.setattr(search_cli, "EONBackend", Rejected)
    Backend.searches = 0
    assert main(["run", str(path), "--index", "0"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["attempt_statuses"] == {"failed": 1, "new": 1, "repeat": 2}
    assert (output["failed_with_saddle"], output["failed_with_bond_change"]) == (1, 0)
    assert main(["status", str(path)]) == 0
    assert "Failed searches that kept a saddle: 1, of which 0" in capsys.readouterr().out


def test_detector_settings_reach_the_backend_and_the_labels(tmp_path, monkeypatch, capsys):
    # The H leaves a Cu atom 1.5 Å away, a broken bond by the default distances.
    atoms = Atoms("HCu", positions=[[-1, 0, 0], [-2.5, 0, 0]], cell=[12, 12, 12], pbc=True)
    monkeypatch.setattr(search_cli, "EONBackend", Backend)
    for name, settings, bonds in (
        ("default", {}, "broken Cu-H"),
        ("set", {"detector": {"pair_thresholds": {"Cu-H": [0.1, 0.2]}}}, "no bond change"),
    ):
        path = campaign(tmp_path, atoms, output_root=name, **settings)
        assert main(["run", str(path)]) == 0
        assert json.loads(capsys.readouterr().out)["step_rows"][0]["bonds"] == bonds
        assert Backend.detector == BondDetectorConfig(**settings.get("detector", {}))


def test_validate_refuses_a_malformed_detector_block_as_in_an_md_campaign(tmp_path, monkeypatch):
    forbid_resources(monkeypatch)

    def validate(mode, detector):
        path = campaign(tmp_path, detector=detector)
        if mode == "md":
            path.write_text(json.dumps({**MD, "reaction_run": {"detector": detector}}))
        return main(["validate", str(path)])

    for malformed in (
        ["Cu-H"],
        {"radius": 2},
        {"form_scale": 1.4},
        {"form_scale": True},
        {"break_scale": "inf"},
        {"persistence_frames": 0},
        {"pair_thresholds": None},
        {"pair_thresholds": ["Cu-H"]},
        {"pair_thresholds": {"Cu-Q": [0.1, 0.2]}},
        {"pair_thresholds": {"Cu-H": [0.2, 0.1]}},
        {"pair_thresholds": {"Cu-H": [0.1]}},
        {"pair_thresholds": {"Cu-H": [0.1, "inf"]}},
        {"pair_thresholds": {"Cu-H": [0.1, True]}},
        {"pair_thresholds": {"C-O": [0.1, 0.2], "O-C": [1.5, 1.8]}},
    ):
        with pytest.raises(ValueError, match="detector"):
            validate("eon", malformed)
        with pytest.raises((TypeError, ValueError)):
            validate("md", malformed)
    copied = {"break_scale": 1.4, "persistence_frames": 2, "pair_thresholds": {"Cu-H": [1, 2]}}
    assert validate("eon", copied) == validate("md", copied) == 0


def test_md_mode_is_optional_and_explicit_md_keeps_validation_output(tmp_path, capsys):
    path = campaign(tmp_path)
    data = dict(MD)
    path.write_text(json.dumps(data))
    legacy = CampaignConfig.load(path)
    assert main(["validate", str(path)]) == 0
    original = json.loads(capsys.readouterr().out)
    data["mode"] = "md"
    path.write_text(json.dumps(data))
    assert CampaignConfig.load(path) == legacy
    assert main(["validate", str(path)]) == 0
    assert json.loads(capsys.readouterr().out) == original


def test_lock_contention_and_bad_rank_keep_last_error_and_eon_output_flushes(tmp_path):
    path = campaign(tmp_path)
    root = tmp_path / "runs"
    root.mkdir()
    last_error = root / "last-error.json"
    saved = json.dumps({"error": "RuntimeError: previous run failed"}) + "\n"
    last_error.write_text(saved)

    with pytest.raises(IndexError):
        main(["run", str(path), "--index", "1"])
    assert last_error.read_text() == saved

    with (root / ".search.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="another process"):
            main(["run", str(path), "--index", "0"])
    assert last_error.read_text() == saved

    log = tmp_path / "eon.log"
    script = (
        "from pathlib import Path; "
        "from reactionflow.search.cli import _eon_output; "
        f"log = Path({str(log)!r});\n"
        "with _eon_output(log):\n"
        "    print('buffered line', end='')\n"
        "print('after')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )
    assert completed.stdout == "after\n"
    assert log.read_text() == "buffered line"
