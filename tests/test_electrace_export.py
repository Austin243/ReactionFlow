from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.io import read, write

from reactionflow.electrace_export import export_band


def _images() -> list[Atoms]:
    frames = []
    for offset in (0.0, 0.4, 0.8):
        atoms = Atoms(
            "OH",
            positions=[[1.0, 1.0, 1.0], [1.9 + offset, 1.0, 1.0]],
            cell=[10.0, 10.0, 10.0],
            pbc=True,
        )
        atoms.set_array("atom_id", np.asarray([10, 20]))
        frames.append(atoms)
    return frames


def _write_pathway(root: Path, *, occurrence_id: str = "occ-0001") -> Path:
    pathway = root / "pathways" / occurrence_id
    pathway.mkdir(parents=True)
    write(pathway / "images.traj", _images())
    result = {
        "schema_version": 1,
        "occurrence_id": occurrence_id,
        "status": "saddle_validated",
        "barrier_eV": 0.42,
        "barrier_quantity": "enthalpy",
        "pressure_GPa": 2.5,
        "frequency_validation": {"status": "one_imaginary_mode"},
    }
    (pathway / "result.json").write_text(json.dumps(result), encoding="utf-8")
    candidate_dir = root / "candidates" / occurrence_id
    candidate_dir.mkdir(parents=True)
    candidate = {
        "occurrence_id": occurrence_id,
        "candidate": {
            "reactant_bonds": [[10, 20]],
            "product_bonds": [],
        },
    }
    (candidate_dir / "candidate.json").write_text(json.dumps(candidate), encoding="utf-8")
    return pathway


def test_export_band_resolves_relative_dot_path_and_sorts_species(tmp_path, monkeypatch) -> None:
    pathway = _write_pathway(tmp_path / "traj")
    out = tmp_path / "export"
    monkeypatch.chdir(pathway)

    summary = export_band(".", out)

    assert summary == {
        "export": str(out),
        "frames": 3,
        "focus_atoms": [0, 1],
        "status": "saddle_validated",
        "saddle_check": "one_imaginary_mode",
        "barrier_eV": 0.42,
        "barrier_quantity": "enthalpy",
        "pressure_GPa": 2.5,
    }
    poscar = read(out / "00/POSCAR")
    # Sorted by species symbol: H (atom_id 20) before O (atom_id 10).
    assert poscar.get_chemical_symbols() == ["H", "O"]
    metadata = json.loads((out / "reactionflow.json").read_text(encoding="utf-8"))
    assert metadata["atom_ids"] == [20, 10]
    assert metadata["source"] == str(pathway.resolve())
    toml = (out / "electrace.toml").read_text(encoding="utf-8")
    assert "pressure_gpa = 2.5" in toml
    assert "focus_atoms = [0, 1]" in toml


def test_export_band_validates_metadata_before_writing_any_output(tmp_path) -> None:
    pathway = _write_pathway(tmp_path / "traj")
    (tmp_path / "traj/candidates/occ-0001/candidate.json").unlink()
    out = tmp_path / "should-not-exist"
    with pytest.raises(FileNotFoundError):
        export_band(pathway, out)
    assert not out.exists()

    # A folder not under pathways/ fails before creating output.
    detached = tmp_path / "elsewhere/occ-0001"
    detached.mkdir(parents=True)
    write(detached / "images.traj", _images())
    (detached / "result.json").write_text(
        (pathway / "result.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="pathways/"):
        export_band(detached, out)
    assert not out.exists()

    # Stepwise step-N carries its own bonds and succeeds from any folder.
    step_dir = tmp_path / "step-2"
    step_dir.mkdir()
    write(step_dir / "images.traj", _images())
    step_result = {
        "schema_version": 1,
        "occurrence_id": "occ-0001",
        "step": 2,
        "status": "saddle_validated",
        "barrier_eV": 0.3,
        "barrier_quantity": "potential_energy",
        "pressure_GPa": None,
        "reactant_bonds": [[10, 20]],
        "product_bonds": [],
    }
    (step_dir / "result.json").write_text(json.dumps(step_result), encoding="utf-8")
    step_out = tmp_path / "step-export"
    assert export_band(step_dir, step_out)["focus_atoms"] == [0, 1]
    assert 'name = "ReactionFlow occ-0001 step 2"' in (step_out / "electrace.toml").read_text()

    with pytest.raises(FileExistsError, match="not an empty folder"):
        export_band(step_dir, step_out)
