"""The atom pairs a guided EON search pushes, and how; no EON needed."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from reactionflow.detection import BondDetectorConfig, assign_atom_ids
from reactionflow.search.eon import (
    EONBackend,
    EONSettings,
    ProcessResult,
    _finite_result,
    _linked_sets,
    guided_push,
)

# C bonded to both H, and N alone: 3.0 Å from C, 1.9 Å from the first H, 4.1 Å from the second.
ATOMS = assign_atom_ids(
    Atoms("CHHN", positions=[[0, 0, 0], [1.09, 0, 0], [-1.09, 0, 0], [3.0, 0, 0]])
)
# A C-H 2.9 Å from the C of a C≡N, with its H 2.9 Å from that N and 1.8 Å from a lone N.
STEP = assign_atom_ids(
    Atoms(
        "CHCNN",
        positions=[[0, 0, 0], [1.09, 0, 0], [0, 2.9, 0], [1.16, 2.9, 0], [2.6, -1.0, 0]],
    )
)
# CO over the bridge between two Cu atoms 2.55 Å apart: its C is 1.97 Å from each Cu and its O
# 2.94 Å. By the default distances the Cu are bonded to each other and to the C.
BRIDGE = assign_atom_ids(
    Atoms("Cu2CO", positions=[[0, 0, 0], [2.55, 0, 0], [1.275, 0, 1.5], [1.275, 0, 2.65]])
)


def push(guide, fixed=(), seed=0, atoms=ATOMS, detector=None):
    mask = np.isin(np.arange(len(atoms)), fixed)
    rng = np.random.default_rng(seed)
    return guided_push(atoms, mask, EONSettings(guide=guide), rng, detector or BondDetectorConfig())


def picks(guide, fixed=(), **system):
    return {
        (record["push"], *record["atom_ids"])
        for _, _, record in (push(guide, fixed, seed, **system) for seed in range(40))
    }


def test_a_guide_lists_element_pairs_to_form_or_break():
    guide = EONSettings(guide={"form": ["N-C", ("C", "N")], "break": ["H-C"]}).guide
    assert guide == {"form": ["C-N"], "break": ["C-H"], "within_A": 3.5, "together": False}
    for bad, error in (
        ({"form": "C-N"}, "list of element pairs"),
        ({"form": ["C-Q"]}, "invalid element pair"),
        ({"form": [], "break": []}, "needs an element pair"),
        ({"form": ["C-N"], "near": 3.0}, "takes 'form', 'break'"),
        ({"form": ["C-N"], "within_A": 0}, "within_A must be positive"),
    ):
        with pytest.raises(ValueError, match=error):
            EONSettings(guide=bad)
    with pytest.raises(ValueError, match="leave displace unset"):
        EONSettings(guide={"form": ["C-N"]}, displace="local")


def test_a_guide_also_names_pairs_by_atom_id_and_together_counts_each_entry():
    guide = EONSettings(guide={"form": [[95, 14], "N-C", (14, 95)], "break": [[14, 157]]}).guide
    assert guide == {
        "form": ["C-N", [14, 95]],
        "break": [[14, 157]],
        "within_A": 3.5,
        "together": False,
    }
    guide = EONSettings(guide={"form": ["O-Pt", "Pt-O"], "break": ["O-O"], "together": True}).guide
    assert guide["form"] == ["O-Pt", "O-Pt"] and guide["together"] is True
    for bad, error in (
        ({"form": [[1, 1]]}, "two different IDs"),
        ({"form": [[1, -2]]}, "two different IDs"),
        ({"form": [[1, 2, 3]]}, "two different IDs"),
        ({"form": [[1, "N"]]}, "invalid element pair"),
        ({"form": ["C-N"], "together": 1}, "true or false"),
    ):
        with pytest.raises(ValueError, match=error):
            EONSettings(guide=bad)


def test_a_guided_push_moves_one_pair_of_the_guide_together_or_apart():
    # Not the two H, which share the C, nor the second H and N, beyond within_A.
    guide = {"form": ["C-N", "H-H", "H-N"], "break": ["C-H"]}
    assert picks(guide) == {("form", 0, 3), ("form", 1, 3), ("break", 0, 1), ("break", 0, 2)}
    assert picks({"form": ["C-N", "H-N"], "within_A": 2.0}) == {("form", 1, 3)}
    # Never a pair of fixed atoms.
    assert picks({"break": ["C-H"]}, fixed=[0, 1]) == {("break", 0, 2)}
    assert push({"form": ["N-N"]}) is None
    # Pairs named by atom ID follow the same rules: the two H share the C.
    assert picks({"form": [[3, 0]], "break": [[0, 2]]}) == {("form", 0, 3), ("break", 0, 2)}
    assert push({"form": [[1, 2]]}) is None

    positions, mode, record = push({"form": ["C-N"]})
    assert record == {"push": "form", "atom_ids": [0, 3], "elements": "C-N"}
    # The pair closes by displace_size_A, each atom in proportion to the other's mass, and every
    # atom also moves a little at random.
    distance = np.linalg.norm(positions[3] - positions[0])
    assert distance == pytest.approx(3.0 - EONSettings.displace_size_A, abs=0.1)
    assert np.linalg.norm(mode) == pytest.approx(1)
    assert mode[0, 0] > 0 > mode[3, 0] and not mode[[1, 2]].any()
    np.testing.assert_allclose(ATOMS.get_masses() @ mode, 0, atol=1e-12)

    # A fixed atom stays put, and the other atom of its pair moves the whole push.
    positions, mode, _ = push({"break": ["C-H"]}, fixed=[0])
    moved = 1 if mode[1].any() else 2
    np.testing.assert_array_equal(positions[0], ATOMS.positions[0])
    assert not mode[0].any()
    distance = np.linalg.norm(positions[moved] - positions[0])
    assert distance == pytest.approx(1.09 + EONSettings.displace_size_A, abs=0.1)


def test_a_guide_takes_its_bonds_from_the_detector_settings():
    contacts = {"break": ["Cu-Cu", "C-Cu"]}
    assert picks(contacts, atoms=BRIDGE) == {("break", 0, 1), ("break", 0, 2), ("break", 1, 2)}
    # The O and each Cu share the C as a bonded neighbor, so they are no pair to form.
    assert push({"form": ["Cu-O"]}, atoms=BRIDGE) is None
    # With the metal contacts left out of the bonds there is none to break, and the C no longer
    # stands between the O and the Cu.
    no_metal = BondDetectorConfig(pair_thresholds={"Cu-Cu": (0.1, 0.2), "C-Cu": (0.1, 0.2)})
    assert push(contacts, atoms=BRIDGE, detector=no_metal) is None
    found = picks({"form": ["Cu-O"]}, atoms=BRIDGE, detector=no_metal)
    assert found == {("form", 0, 3), ("form", 1, 3)}


def test_together_pushes_one_pair_per_entry_linked_through_shared_atoms():
    def step(guide, fixed=(), seed=0):
        mask = np.isin(np.arange(len(STEP)), fixed)
        settings = EONSettings(guide={**guide, "together": True})
        return guided_push(STEP, mask, settings, np.random.default_rng(seed), BondDetectorConfig())

    guide = {"form": ["C-C", "H-N"], "break": ["C-H"]}
    found = set()
    for seed in range(40):
        _, _, record = step(guide, seed=seed)
        assert record["push"] == "together"
        found.add(frozenset((pair["push"], *pair["atom_ids"]) for pair in record["pairs"]))
    # The C-H breaks while its C closes on the other C and its H on either N.
    assert found == {
        frozenset({("break", 0, 1), ("form", 0, 2), ("form", 1, 3)}),
        frozenset({("break", 0, 1), ("form", 0, 2), ("form", 1, 4)}),
    }
    # Pairs that share no atom are never pushed together, nor a pair of fixed atoms.
    assert step({"form": [[1, 4], [0, 2]]}) is None
    assert step(guide, fixed=[0, 2]) is None

    positions, mode, record = step({"form": [[0, 2], [1, 4]], "break": [[0, 1]]})
    assert [pair["atom_ids"] for pair in record["pairs"]] == [[0, 1], [0, 2], [1, 4]]
    # Every pair moves at once: the C closes on the other C, the H leaves its C for the lone N.
    assert np.linalg.norm(mode) == pytest.approx(1)
    np.testing.assert_allclose(STEP.get_masses() @ mode, 0, atol=1e-12)
    assert mode[0, 1] > 0 > mode[2, 1] and not mode[3].any()
    assert mode[1] @ (STEP.positions[1] - STEP.positions[0]) > 0
    assert mode[1] @ (STEP.positions[4] - STEP.positions[1]) > 0
    distance = np.linalg.norm(positions[2] - positions[0])
    assert distance == pytest.approx(2.9 - EONSettings.displace_size_A, abs=0.1)


def test_symmetric_together_push_is_finite_and_linked_sets_memoizes_rings():
    # Collinear Pt(fixed)-C-Pt(fixed): breaking both C-Pt bonds cancels the raw push vector,
    # so guided_push must fall back to a finite unit direction along free-atom jitter.
    bridged = assign_atom_ids(
        Atoms("PtCPt", positions=[[0, 0, 0], [1.9, 0, 0], [3.8, 0, 0]], cell=[12, 12, 12])
    )
    pushed = push({"break": ["C-Pt", "C-Pt"], "together": True}, fixed=[0, 2], atoms=bridged)
    assert pushed is not None
    positions, mode, _ = pushed
    assert np.isfinite(positions).all()
    assert np.isfinite(mode).all()
    assert np.linalg.norm(mode) == pytest.approx(1.0)
    assert not mode[[0, 2]].any()

    # An 8-bond ring has 8! unmemoized orderings for one linked set; memoization solves it at once.
    ring = [(i, (i + 1) % 8) for i in range(8)]
    assert _linked_sets([ring] * 8) == [tuple(sorted(ring))]


def test_finite_result_and_backend_interrupt_and_dead_model_propagation():
    bad_atoms = Atoms("H2", positions=[[0, 0, 0], [np.nan, 0, 0]], cell=[6, 6, 6])
    for broken in (
        ProcessResult("good", "ok", saddle_energy=np.nan, prefactor=1e13, reverse_prefactor=1e13),
        ProcessResult("good", "ok", saddle_energy=0.5, prefactor=0.0, reverse_prefactor=1e13),
        ProcessResult("failed", "nc", saddle=bad_atoms, saddle_energy=0.5),
    ):
        checked = _finite_result(broken)
        assert checked.status == "failed" and checked.saddle is None

    # Stub an EONBackend without pyeonclient to verify relax() and prefactors() propagate Ctrl-C
    # and dead-model RuntimeError rather than swallowing them.
    class FakeMatter:
        def __init__(self, failures, exc):
            self._failures = failures
            self._exc = exc

        def relax(self):
            self._failures.append(self._exc)
            return self, False

    class FakeParams:
        prefactor_min_value = 1e8
        prefactor_max_value = 1e18

    class FakeEON:
        def get_prefactors(self, params, *matters):
            matters[0]._failures.append(matters[0]._exc)
            raise RuntimeError("hessian failed")

    class BrokenCalc:
        def get_potential_energy(self, *_args, **_kwargs):
            raise RuntimeError("gpu lost")

    atoms = assign_atom_ids(Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]], cell=[8, 8, 8]))
    backend = object.__new__(EONBackend)
    backend.calculator = BrokenCalc()
    backend.settings = EONSettings()
    backend.temperature_K = 300.0
    backend.detector = BondDetectorConfig()
    backend._failures = []
    backend._eon = FakeEON()
    backend._parameters = lambda **_kwargs: FakeParams()

    exc_box: list[BaseException] = [KeyboardInterrupt("ctrl-c")]
    backend._matter = lambda *_args, **_kwargs: (FakeMatter(backend._failures, exc_box[0]), None)
    with pytest.raises(KeyboardInterrupt, match="ctrl-c"):
        backend.relax(atoms)

    exc_box[0] = RuntimeError("gpu lost")
    with pytest.raises(RuntimeError, match="gpu lost"):
        backend.relax(atoms)

    backend._failures.clear()
    with pytest.raises(RuntimeError, match="starting structure"):
        backend.prefactors(atoms, atoms, atoms)

    backend._failures.clear()
    exc_box[0] = KeyboardInterrupt("ctrl-c-pref")
    with pytest.raises(KeyboardInterrupt, match="ctrl-c-pref"):
        backend.prefactors(atoms, atoms, atoms)
