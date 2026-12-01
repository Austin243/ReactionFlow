"""EON process searches and state comparison through ReactionFlow's live ASE calculator.

The supported interface is pyeonclient 0.4.2, the EON 3.5.0 client. One search is EON's own
ProcessSearchJob: a random push, a min-mode saddle search, relaxation of both sides along the
saddle mode, the check that exactly one side is the starting minimum, the barriers, and harmonic
transition-state prefactors. A guided search pushes chosen atom pairs instead and runs the same
steps from EON's saddle search, dimer, and relaxation. States are compared with EON's structure
comparison.
"""

from __future__ import annotations

import contextlib
import copy
import math
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from importlib import import_module
from importlib.metadata import version
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms
from ase.geometry import find_mic, get_distances
from ase.neighborlist import neighbor_list

from .._durable import file_digest
from ..detection import BondDetectorConfig, _element_pair, atom_ids, canonical_copy, classify_bonds

EON_VERSION = "0.4.2"
# EON ends a search with these after its saddle converged: 6 not connected to the start,
# 7 prefactors out of range, 9 minimizations from the saddle not converged, 10 Hessian failed.
NOT_CONNECTED = 6
_AFTER_SADDLE = {NOT_CONNECTED, 7, 9, 10}
# EON's own words for the endings a guided search reports itself.
_ENDINGS = {
    3: "Barrier too high",
    5: "Too many iterations",
    NOT_CONNECTED: "Saddle is not connected to initial state",
    7: "Prefactors not within window",
    9: "Minimizations from saddle did not converge",
}
# A guided push also moves every free atom this far in total, so a pair picked again starts a
# little differently; both sides of a guided saddle are relaxed from EON's default offset.
_JITTER_A = 0.1
_OFFSET_A = 0.2


def _number(value: object, name: str, *, integer: bool = False) -> float:
    kind = Integral if integer else Real
    if isinstance(value, bool) or not isinstance(value, kind) or not math.isfinite(value):
        raise ValueError(f"eon.{name} must be a finite {'integer' if integer else 'number'}")
    if value <= 0:
        raise ValueError(f"eon.{name} must be positive")
    return int(value) if integer else float(value)


def _guide_entry(value: object) -> str | list[int]:
    """An element pair as 'C-N', or two atom IDs as [i, j] with i < j."""

    if isinstance(value, (list, tuple)) and all(
        isinstance(part, Integral) and not isinstance(part, bool) for part in value
    ):
        if len(value) != 2 or min(value) < 0 or value[0] == value[1]:
            raise ValueError("eon.guide atom IDs come in pairs of two different IDs >= 0")
        return sorted(int(part) for part in value)
    return "-".join(_element_pair(value))


def _guide(value: object) -> dict[str, Any]:
    allowed = {"form", "break", "within_A", "together"}
    if not isinstance(value, Mapping) or not set(value) <= allowed:
        raise ValueError("eon.guide takes 'form', 'break', 'within_A', and 'together'")
    together = value.get("together", False)
    if type(together) is not bool:
        raise ValueError("eon.guide.together must be true or false")
    guide: dict[str, Any] = {}
    for kind in ("form", "break"):
        pairs = value.get(kind, [])
        if not isinstance(pairs, (list, tuple)):
            raise ValueError(
                f"eon.guide.{kind} must be a list of element pairs such as 'C-N' or atom ID pairs"
            )
        entries = sorted(map(_guide_entry, pairs), key=lambda entry: (type(entry) is list, entry))
        # Together, each entry is one bond to change, so an entry listed twice asks for two.
        if not together:
            entries = [entry for n, entry in enumerate(entries) if entry not in entries[:n]]
        guide[kind] = entries
    if not guide["form"] and not guide["break"]:
        raise ValueError("eon.guide needs an element pair or atom ID pair to form or break")
    guide["within_A"] = _number(value.get("within_A", 3.5), "guide.within_A")
    guide["together"] = together
    return guide


@dataclass(frozen=True)
class EONSettings:
    """Search settings. The push covers every free atom unless `displace` is "local"; with a
    `guide` it moves chosen atom pairs together or apart."""

    displace: str = "all"
    displace_size_A: float = 0.5
    displace_radius_A: float = 4.0
    displace_centers: tuple = ()
    guide: Mapping | None = None
    force_tolerance: float = 0.01
    force_metric: str = "norm"
    max_iterations: int = 1000
    max_energy_eV: float = 20.0
    prefactor: float | None = None
    match_distance_A: float = 0.1
    match_energy_eV: float = 0.01
    equivalent_atoms: bool = True
    rigid_rotation: bool | str = "auto"
    log: str = "file"

    def __post_init__(self) -> None:
        if self.displace not in {"all", "local"}:
            raise ValueError("eon.displace must be 'all' or 'local'")
        if self.force_metric not in {"norm", "max_atom"}:
            raise ValueError("eon.force_metric must be 'norm' or 'max_atom'")
        if self.rigid_rotation != "auto" and type(self.rigid_rotation) is not bool:
            raise ValueError("eon.rigid_rotation must be 'auto', true, or false")
        if self.log not in {"file", "terminal"}:
            raise ValueError("eon.log must be 'file' or 'terminal'")
        for name in (
            "displace_size_A",
            "displace_radius_A",
            "force_tolerance",
            "max_energy_eV",
            "match_distance_A",
            "match_energy_eV",
        ):
            object.__setattr__(self, name, _number(getattr(self, name), name))
        _number(self.max_iterations, "max_iterations", integer=True)
        if self.prefactor is not None:
            object.__setattr__(self, "prefactor", _number(self.prefactor, "prefactor"))
        centers = self.displace_centers
        if not isinstance(centers, (list, tuple)):
            raise ValueError("eon.displace_centers must be a list of elements or atom indices")
        for center in centers:
            if isinstance(center, bool) or not isinstance(center, (str, Integral)):
                raise ValueError("eon.displace_centers holds element symbols or atom indices")
            if isinstance(center, Integral) and center < 0:
                raise ValueError("eon.displace_centers atom indices must be non-negative")
        if centers and self.displace != "local" and self.guide is None:
            raise ValueError(
                "eon.displace_centers applies only to a local push; "
                "set eon.displace to 'local', or leave the centers out"
            )
        object.__setattr__(self, "displace_centers", tuple(centers))
        if type(self.equivalent_atoms) is not bool:
            raise ValueError("eon.equivalent_atoms must be true or false")
        if self.guide is not None:
            object.__setattr__(self, "guide", _guide(self.guide))
            if self.displace != "all" or self.displace_centers:
                raise ValueError("eon.guide replaces the random push; leave displace unset")

    def rotation_for(self, atoms: Atoms) -> bool:
        """EON can treat rigid rotation as a symmetry only when no atom is fixed."""

        if self.rigid_rotation != "auto":
            return self.rigid_rotation
        return free_rotation(atoms) == "free"


@dataclass(frozen=True)
class ProcessResult:
    """One EON process search. Prefactors are in 1/s, energies in eV. A search that EON rejects
    after its saddle converged keeps the saddle and the minima reached from it, with energies.
    Status "no_push" means the state has no atom or pair the push settings select."""

    status: str
    message: str
    saddle: Atoms | None = None
    product: Atoms | None = None
    reactant_energy: float | None = None
    saddle_energy: float | None = None
    product_energy: float | None = None
    prefactor: float | None = None
    reverse_prefactor: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    minima: tuple[tuple[Atoms, float], ...] = ()


def _load_eon():
    try:
        module = import_module("pyeonclient")
    except ImportError as error:
        raise RuntimeError(
            "EON search requires the optional backend; install "
            f"'reactionflow[eon]' (pyeonclient[ase]=={EON_VERSION})"
        ) from error
    installed = version("pyeonclient")
    if installed != EON_VERSION:
        raise RuntimeError(f"EON requires pyeonclient=={EON_VERSION}; found {installed}")
    return module


def validate_start(atoms: Atoms) -> np.ndarray:
    """Check a structure EON can search from and return its per-atom fixed mask."""

    if "atom_id" not in atoms.arrays and "atom_ids" not in atoms.info:
        atoms = canonical_copy(atoms)
    atom_ids(atoms)
    if len(atoms) == 0 or not np.isfinite(atoms.positions).all():
        raise ValueError("EON requires a non-empty structure with finite positions")
    if not np.isfinite(atoms.cell).all() or abs(np.linalg.det(atoms.cell)) < 1e-12:
        raise ValueError("EON requires a nonsingular fixed cell, including molecules")
    if atoms.pbc.any() and not atoms.pbc.all():
        raise ValueError("EON requires fully periodic or nonperiodic structures")
    fixed = np.zeros(len(atoms), dtype=bool)
    for constraint in atoms.constraints:
        if not isinstance(constraint, FixAtoms):
            raise ValueError("EON supports only FixAtoms constraints")
        fixed[constraint.get_indices()] = True
    if fixed.all():
        raise ValueError("EON requires at least one unconstrained atom")
    return fixed


def free_rotation(atoms: Atoms) -> str | None:
    """'free' when nothing stops the structure turning as a whole, 'pinned' when only fixed atoms
    fewer than three or on one line hold it, otherwise None (a periodic cell or a firm anchor)."""

    fixed = validate_start(atoms)
    if atoms.pbc.any():
        return None
    if not fixed.any():
        return "free"
    anchors = atoms.positions[fixed] - atoms.positions[fixed].mean(axis=0)
    if len(anchors) >= 3 and np.linalg.matrix_rank(anchors, tol=1e-3) >= 2:
        return None
    return "pinned"


def guided_push(
    atoms: Atoms,
    fixed: np.ndarray,
    settings: EONSettings,
    rng: np.random.Generator,
    detector: BondDetectorConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    """Positions, starting direction, and record of a push that moves atom pairs together or
    apart, or None when the structure has nothing the guide selects.

    A guide entry is an element pair or two atom IDs. A pair to form is unbonded, within
    `within_A`, and shares no bonded neighbor; a pair to break is bonded, by the bond distances of
    `detector`. A search pushes one pair that matches any entry, or with `together` one
    pair for every entry at once, picked so the pairs link up through shared atoms. Each pair
    moves `displace_size_A` along its axis, split by mass, and every free atom gets a small random
    push as well.
    """

    guide = settings.guide
    symbols = atoms.get_chemical_symbols()
    ids = atom_ids(atoms)
    index = {atom_id: number for number, atom_id in enumerate(ids)}
    bonds = classify_bonds(atoms, detector)[0]
    bonded = {tuple(sorted(index[i] for i in bond)) for bond in bonds}
    neighbors: list[set[int]] = [set() for _ in atoms]
    for i, j in bonded:
        neighbors[i].add(j)
        neighbors[j].add(i)

    def elements(i: int, j: int) -> str:
        return "-".join(sorted((symbols[i], symbols[j])))

    # Every pair a guide may push, as (i, j): (vector from i to j, 1 to form or -1 to break), with
    # the nearest periodic image of a pair to form.
    pairs: dict[tuple[int, int], tuple[np.ndarray, float]] = {}
    for i, j, vector in zip(*neighbor_list("ijD", atoms, guide["within_A"]), strict=True):
        if i >= j or (i, j) in bonded or neighbors[i] & neighbors[j]:
            continue
        if (i, j) not in pairs or np.linalg.norm(vector) < np.linalg.norm(pairs[i, j][0]):
            pairs[i, j] = vector, 1.0
    for i, j in sorted(bonded):
        pairs[i, j] = atoms.get_distance(i, j, mic=True, vector=True), -1.0

    candidates = [
        [
            (i, j)
            for (i, j), (_, sign) in pairs.items()
            if (sign > 0) == (kind == "form")
            and not (fixed[i] and fixed[j])
            and entry in (elements(i, j), sorted((ids[i], ids[j])))
        ]
        for kind in ("form", "break")
        for entry in guide[kind]
    ]
    if guide["together"]:
        choices = _linked_sets(candidates)
    else:
        wanted = {pair for found in candidates for pair in found}
        choices = [(pair,) for pair in pairs if pair in wanted]
    if not choices:
        return None
    chosen = choices[rng.integers(len(choices))]
    masses = atoms.get_masses()
    mode = np.zeros((len(atoms), 3))
    records = []
    for i, j in chosen:
        vector, sign = pairs[i, j]
        # Each atom moves in proportion to the other's mass, and a fixed atom not at all.
        share = np.array([masses[j], masses[i]]) * ~fixed[[i, j]]
        share /= share.sum()
        distance = float(np.linalg.norm(vector))
        if distance > 0.0:
            unit = vector / distance
            mode[i] += sign * share[0] * unit
            mode[j] -= sign * share[1] * unit
        push = "form" if sign > 0 else "break"
        records.append({"push": push, "atom_ids": [ids[i], ids[j]], "elements": elements(i, j)})
    positions = atoms.positions + settings.displace_size_A * mode
    free = np.flatnonzero(~fixed)
    jitter = rng.normal(0.0, _JITTER_A / math.sqrt(3 * len(free)), (len(free), 3))
    positions[free] += jitter
    mode_norm = float(np.linalg.norm(mode))
    if mode_norm < 1e-12:
        # Paired pushes cancelled symmetrically (e.g. a free atom bridged between fixed atoms);
        # start the dimer along the free-atom jitter rather than dividing by zero.
        direction = np.zeros_like(mode)
        direction[free] = jitter
        direction_norm = float(np.linalg.norm(direction))
        if direction_norm == 0.0:
            direction[free[0], 0] = 1.0
            direction_norm = 1.0
        direction /= direction_norm
    else:
        direction = mode / mode_norm
    record = {"push": "together", "pairs": records} if guide["together"] else records[0]
    return positions, direction, record


def _linked_sets(candidates: list[list[tuple[int, int]]]) -> list[tuple[tuple[int, int], ...]]:
    """Every set that takes one pair from each list, with no pair twice, whose pairs link up
    through shared atoms."""

    touching = []
    for found in candidates:
        table: dict[int, list[tuple[int, int]]] = {}
        for pair in found:
            for atom in pair:
                table.setdefault(atom, []).append(pair)
        touching.append(table)
    sets: dict[frozenset, tuple[tuple[int, int], ...]] = {}
    seen: set[tuple[frozenset[tuple[int, int]], frozenset[int]]] = set()

    def grow(chosen: list[tuple[int, int]], left: frozenset) -> None:
        key = (frozenset(chosen), left)
        if key in seen:
            return
        seen.add(key)
        if not left:
            sets.setdefault(key[0], tuple(sorted(chosen)))
            return
        atoms = sorted({atom for pair in chosen for atom in pair})
        # A linked set can be built by adding, one at a time, pairs that touch those already in.
        for entry in sorted(left):
            for pair in dict.fromkeys(p for atom in atoms for p in touching[entry].get(atom, ())):
                if pair not in chosen:
                    grow([*chosen, pair], left - {entry})

    first = min(range(len(candidates)), key=lambda entry: len(candidates[entry]))
    for pair in candidates[first]:
        grow([pair], frozenset(range(len(candidates))) - {first})
    return list(sets.values())


class _PreservingCalculator(Calculator):
    """Restore info/arrays omitted by EON's geometry-only ASE conversion."""

    implemented_properties = ("energy", "forces")

    def __init__(self, calculator: Calculator, template: Atoms, failures: list[BaseException]):
        super().__init__()
        self.calculator = calculator
        self.template = template.copy()
        self.template.info = copy.deepcopy(template.info)
        self.failures = failures

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        for failure in self.failures:
            if not isinstance(failure, Exception):  # Ctrl-C: end this search without the model
                raise failure
        if not np.array_equal(atoms.numbers, self.template.numbers):
            raise ValueError("EON changed atom order or species")
        # EON passes a zero force-evaluation cell for isolated molecules while
        # retaining Matter's original cell for geometry/I/O. Restore the ASE
        # cell from the source; a periodic calculation must keep its real cell.
        isolated = not self.template.pbc.any() and not atoms.cell.array.any()
        if not (isolated or np.allclose(atoms.cell, self.template.cell, rtol=0, atol=1e-12)):
            raise ValueError("EON changed the fixed cell")
        physical = _moved(self.template, atoms.positions)
        physical.calc = self.calculator
        try:
            energy = physical.get_potential_energy()
            # EON applies the fixed-coordinate mask itself.
            forces = physical.get_forces(apply_constraint=False)
            if not np.isfinite(energy) or forces.shape != physical.positions.shape:
                raise ValueError("calculator returned invalid energy or force shape")
            if not np.isfinite(forces).all():
                raise ValueError("calculator returned nonfinite forces")
        except BaseException as error:
            # EON's own code can take this for an ordinary failed stage and carry on, so it is
            # noted here for the search to look at afterwards. See EONBackend.search.
            self.failures.append(error)
            raise
        self.results = {"energy": energy, "forces": forces}


def _ini(sections: dict[str, dict[str, object]]) -> str:
    lines = []
    for section, values in sections.items():
        lines.append(f"[{section}]")
        for key, value in values.items():
            text = str(value).lower() if isinstance(value, bool) else str(value)
            lines.append(f"{key} = {text}")
    return "\n".join(lines) + "\n"


def _results(path: Path) -> dict[str, str]:
    """EON's results.dat: one '<value> <key>' pair per line."""

    pairs = {}
    for line in path.read_text().splitlines():
        value, _, key = line.strip().rpartition(" ")
        if key:
            pairs[key] = value
    return pairs


def _moved(atoms: Atoms, positions: np.ndarray) -> Atoms:
    moved = atoms.copy()
    moved.info = copy.deepcopy(atoms.info)
    moved.set_positions(np.asarray(positions, dtype=float), apply_constraint=False)
    return moved


def _detector_contract(detector: BondDetectorConfig) -> dict[str, Any]:
    """Bond-distance settings that affect EON searches and labels, omitting MD persistence."""

    return {k: v for k, v in detector.to_dict().items() if k != "persistence_frames"}


def _finite_result(result: ProcessResult) -> ProcessResult:
    """Reject non-finite EON outputs as an ordinary failed search before JSON/store writes."""

    scalars = (
        result.reactant_energy,
        result.saddle_energy,
        result.product_energy,
        result.prefactor,
        result.reverse_prefactor,
    )
    if any(value is not None and not math.isfinite(value) for value in scalars):
        return ProcessResult(
            "failed", "EON returned non-finite energies or prefactors", metadata=result.metadata
        )
    if result.status == "good" and (
        result.prefactor is None
        or result.reverse_prefactor is None
        or not (result.prefactor > 0 and result.reverse_prefactor > 0)
    ):
        return ProcessResult(
            "failed", "EON returned non-positive prefactors", metadata=result.metadata
        )
    structures = [result.saddle, result.product, *(atoms for atoms, _ in result.minima)]
    if any(atoms is not None and not np.isfinite(atoms.positions).all() for atoms in structures):
        return ProcessResult(
            "failed", "EON returned non-finite atomic positions", metadata=result.metadata
        )
    if any(not math.isfinite(value) for _, value in result.minima):
        return ProcessResult(
            "failed", "EON returned non-finite minimum energies", metadata=result.metadata
        )
    return result


class EONBackend:
    """EON on one caller-owned calculator, in eV, Å and atomic mass units. A guided search takes
    its bonds from `detector`, by default the distances of MD reaction detection."""

    def __init__(
        self,
        calculator: Calculator,
        settings: EONSettings,
        temperature_K: float,
        detector: BondDetectorConfig | None = None,
    ):
        self.calculator = calculator
        self.settings = settings
        self.temperature_K = float(temperature_K)
        self.detector = detector or BondDetectorConfig()
        self._failures: list[BaseException] = []
        self._eon = _load_eon()
        # Comparisons never evaluate the potential; they need only the comparison settings.
        self._comparison = {
            rotation: self._parameters(seed=1, rotation=rotation) for rotation in (False, True)
        }

    @property
    def contract(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "backend": "pyeonclient",
            "version": EON_VERSION,
            # Where EON's log goes does not change any result.
            "settings": {k: v for k, v in asdict(self.settings).items() if k != "log"},
            "source_sha256": file_digest(Path(__file__)),
        }
        detector = _detector_contract(self.detector)
        if detector != _detector_contract(BondDetectorConfig()):
            data["detector"] = detector
        return data

    def _parameters(
        self, *, seed: int, rotation: bool, center: int = 0, radius: float = 0.0, size: float = 0.0
    ):
        options = self.settings
        sections = {
            # EON reseeds its own generator from random_seed whenever settings are loaded.
            "Main": {"random_seed": seed % 2147483646 + 1, "temperature": self.temperature_K},
            "Saddle Search": {
                "method": "min_mode",
                "min_mode_method": "dimer",
                "client_displace_type": "listed_atoms",
                "displace_atom_list": center,
                "displace_radius": radius,
                "displace_magnitude": size,
                "max_energy": options.max_energy_eV,
                "max_iterations": options.max_iterations,
                "remove_rotation": rotation,
            },
            "Dimer": {"remove_rotation": rotation},
            "Process Search": {"minimize_first": False},
            # EON's saddle search takes its force tolerance and metric from here as well.
            "Optimizer": {
                "converged_force": options.force_tolerance,
                "convergence_metric": options.force_metric,
                "max_iterations": options.max_iterations,
            },
            "Prefactor": {"default_value": options.prefactor or 0.0},
            "Structure Comparison": {
                "distance_difference": options.match_distance_A,
                "energy_difference": options.match_energy_eV,
                "indistinguishable_atoms": options.equivalent_atoms,
                # Also drops the rigid-body zero modes from the prefactor Hessians.
                "check_rotation": rotation,
            },
        }
        parameters = self._eon.Parameters()
        parameters.load_ini_text(_ini(sections))
        parameters.quiet = True
        parameters.write_log = False
        parameters.write_movies = False
        return parameters

    def _matter(self, atoms: Atoms, fixed: np.ndarray, parameters):
        bridge = _PreservingCalculator(self.calculator, atoms, self._failures)
        potential = self._eon.potential_from_ase(bridge)
        geometry = atoms.copy()
        geometry.set_constraint()
        matter = self._eon.from_ase(geometry, potential, parameters)
        matter.fixed = np.repeat(fixed[:, None], 3, axis=1).astype(np.int32)
        return matter, potential

    def _push(self, atoms: Atoms, fixed: np.ndarray, seed: int) -> tuple[int, float, float] | None:
        """Choose the push center and give EON the Gaussian width for the requested size, or
        return None when no free atom matches `displace_centers`."""

        free = np.flatnonzero(~fixed)
        candidates = free
        options = self.settings
        if options.displace == "local" and options.displace_centers:
            symbols = atoms.get_chemical_symbols()
            wanted = set(options.displace_centers)
            candidates = np.array([i for i in free if i in wanted or symbols[i] in wanted], int)
            if not len(candidates):
                return None
        center = int(np.random.default_rng(seed).choice(candidates))
        if options.displace == "all":
            radius, moved = 1e6, len(free)
        else:
            radius = options.displace_radius_A
            distances = get_distances(
                atoms.positions[center], atoms.positions[free], cell=atoms.cell, pbc=atoms.pbc
            )[1][0]
            moved = int(np.count_nonzero(distances <= radius))
        return center, radius, options.displace_size_A / math.sqrt(3 * moved)

    def relax(self, atoms: Atoms) -> tuple[Atoms, float]:
        """Relax a starting structure with the optimizer the process searches use."""

        self._failures.clear()
        source = canonical_copy(atoms)
        fixed = validate_start(source)
        parameters = self._parameters(seed=1, rotation=self.settings.rotation_for(source))
        matter, _ = self._matter(source, fixed, parameters)
        relaxed, converged = matter.relax()
        self._raise_interrupt()
        if self._failures:
            raise RuntimeError(
                "the model failed while relaxing the starting structure: "
                f"{type(self._failures[0]).__name__}: {self._failures[0]}"
            ) from self._failures[0]
        if not converged:
            raise ValueError("starting structure did not relax to a minimum")
        positions = np.asarray(relaxed.positions, dtype=float)
        energy = float(relaxed.potential_energy)
        if not np.isfinite(positions).all() or not math.isfinite(energy):
            raise ValueError("starting structure relaxation returned non-finite values")
        return _moved(source, positions), energy

    def _raise_interrupt(self) -> None:
        """Ctrl-C inside a model call, which EON's own code can take for a failed stage."""

        for failure in self._failures:
            if not isinstance(failure, Exception):
                raise failure

    def _check_model(self, atoms: Atoms) -> None:
        """After the model failed in a search, stop the run if it fails on the search's start too.

        The start is a structure it has evaluated before, so this tells a model that has stopped
        working from a geometry it cannot handle. A failing search would otherwise be recorded, and
        the next one started, for as long as the job lasts.
        """

        physical = canonical_copy(atoms)
        physical.calc = self.calculator
        try:
            energy = physical.get_potential_energy()
            forces = physical.get_forces(apply_constraint=False)
            if not (np.isfinite(energy) and np.isfinite(forces).all()):
                raise ValueError("calculator returned nonfinite energy or forces")
        except Exception as error:
            raise RuntimeError(
                "the model fails on this search's starting structure, which it evaluated before, "
                "so the search was not recorded and a rerun repeats it: "
                f"{type(error).__name__}: {error}"
            ) from error

    def search(self, atoms: Atoms, *, seed: int) -> ProcessResult:
        """Run one process search from a relaxed state.

        Failures are results, not errors, unless the model itself has stopped working or the search
        was interrupted. Then this raises, and the search is repeated with its seed on a rerun.
        """

        self._failures.clear()
        result = _finite_result(self._search(atoms, seed))
        self._raise_interrupt()
        if self._failures:
            self._check_model(atoms)
            # EON may have reported this as an ordinary ending, such as too many iterations.
            raised = f"{type(self._failures[0]).__name__}: {self._failures[0]}"
            if raised not in result.message:
                result = replace(result, message=f"{result.message} (the model raised {raised})")
        return result

    def _search(self, atoms: Atoms, seed: int) -> ProcessResult:
        metadata: dict[str, Any] = {"seed": int(seed)}
        try:
            source = canonical_copy(atoms)
            fixed = validate_start(source)
            if self.settings.guide is not None:
                return self._guided(source, fixed, seed, metadata)
            push = self._push(source, fixed, seed)
            if push is None:
                return ProcessResult(
                    "no_push", "no free atom matches eon.displace_centers", metadata=metadata
                )
            center, radius, size = push
            metadata.update(center=center, displace_magnitude_A=size)
            rotation = self.settings.rotation_for(source)
            parameters = self._parameters(
                seed=seed, rotation=rotation, center=center, radius=radius, size=size
            )
            matter, potential = self._matter(source, fixed, parameters)
            # pyeonclient 0.4.2 binds the full job in _core without re-exporting it.
            job = self._eon._core.ProcessSearchJob(potential, parameters)
            # The job writes EON's results.dat and .con files to the working directory.
            with tempfile.TemporaryDirectory() as work, contextlib.chdir(work):
                job.run_from_matter(matter)
                results = _results(Path("results.dat"))
            message = results.get("termination_reason_text", "")
            reason = int(results["termination_reason"])
            metadata["force_calls"] = int(results.get("total_force_calls", 0))
            metadata["termination_reason"] = reason
            if reason in _AFTER_SADDLE:
                return ProcessResult(
                    "failed",
                    message,
                    saddle=_moved(source, job.saddle.positions),
                    saddle_energy=float(results["potential_energy_saddle"]),
                    metadata=metadata,
                    minima=tuple(
                        (_moved(source, side.positions), float(side.potential_energy))
                        for side in (job.min1, job.min2)
                    ),
                )
            if reason != 0:
                return ProcessResult("failed", message, metadata=metadata)
            return ProcessResult(
                "good",
                message,
                saddle=_moved(source, job.saddle.positions),
                product=_moved(source, job.min2.positions),
                reactant_energy=float(results["potential_energy_reactant"]),
                saddle_energy=float(results["potential_energy_saddle"]),
                product_energy=float(results["potential_energy_product"]),
                prefactor=float(results["prefactor_reactant_to_product"]),
                reverse_prefactor=float(results["prefactor_product_to_reactant"]),
                metadata=metadata,
            )
        except Exception as error:
            return ProcessResult("failed", f"{type(error).__name__}: {error}", metadata=metadata)

    def _guided(self, source: Atoms, fixed: np.ndarray, seed: int, metadata: dict) -> ProcessResult:
        """A guided push, EON's saddle search along it, both sides relaxed along the saddle's own
        mode, and the checks and prefactors of EON's own search."""

        push = guided_push(source, fixed, self.settings, np.random.default_rng(seed), self.detector)
        if push is None:
            return ProcessResult("no_push", "nothing here matches eon.guide", metadata=metadata)
        positions, mode, metadata["pair"] = push
        parameters = self._parameters(seed=seed, rotation=self.settings.rotation_for(source))
        matter, potential = self._matter(source, fixed, parameters)
        energy = float(matter.potential_energy)
        matter.positions = positions
        saddle, status = self._eon.min_mode_saddle_search(
            matter, np.ascontiguousarray(mode), energy, parameters, potential
        )
        metadata["termination_reason"] = status.value
        if status.value != 0:
            message = _ENDINGS.get(status.value, status.name)
            return ProcessResult("failed", message, metadata=metadata)
        # The saddle's lowest mode, converged from the direction the search climbed. EON wraps
        # atoms into the cell, so the climb is taken by the minimum image.
        dimer = self._eon.ImprovedDimer(saddle, parameters, potential)
        climb, _ = find_mic(saddle.positions - source.positions, source.cell, source.pbc)
        climb_norm = float(np.linalg.norm(climb))
        initial_axis = climb / climb_norm if climb_norm > 1e-12 else mode
        dimer.compute(saddle, np.ascontiguousarray(initial_axis))
        axis = np.asarray(dimer.eigenvector, dtype=float).reshape(-1, 3)
        axis_norm = float(np.linalg.norm(axis))
        if not np.isfinite(axis).all() or axis_norm == 0.0:
            return ProcessResult("failed", "Saddle mode is not finite", metadata=metadata)
        axis /= axis_norm
        minima, converged = [], True
        for sign in (1, -1):
            side, _ = self._matter(source, fixed, parameters)
            side.positions = saddle.positions + sign * _OFFSET_A * axis
            relaxed, done = side.relax()
            minima.append((_moved(source, relaxed.positions), float(relaxed.potential_energy)))
            converged = converged and bool(done)
        saddle_atoms = _moved(source, saddle.positions)
        saddle_energy = float(saddle.potential_energy)
        at_start = [self.same(source, energy, *minimum) for minimum in minima]
        # As in EON, a saddle joins the start when exactly one side is the start.
        code = 9 if not converged else 0 if sum(at_start) == 1 else NOT_CONNECTED
        if code == 0:
            product, product_energy = minima[1] if at_start[0] else minima[0]
            prefactors = self.prefactors(source, saddle_atoms, product)
            code = 7 if prefactors is None else 0
        metadata["termination_reason"] = code
        if code:
            return ProcessResult(
                "failed",
                _ENDINGS[code],
                saddle=saddle_atoms,
                saddle_energy=saddle_energy,
                metadata=metadata,
                minima=tuple(minima),
            )
        return ProcessResult(
            "good",
            "Success",
            saddle=saddle_atoms,
            product=product,
            reactant_energy=energy,
            saddle_energy=saddle_energy,
            product_energy=product_energy,
            prefactor=prefactors[0],
            reverse_prefactor=prefactors[1],
            metadata=metadata,
        )

    def prefactors(self, first: Atoms, saddle: Atoms, second: Atoms) -> tuple[float, float] | None:
        """EON's harmonic prefactors from `first` over `saddle` to `second` and back, or None when
        EON cannot compute them or they fall outside its accepted range. A fixed `prefactor` is
        returned as is."""

        if self.settings.prefactor is not None:
            return self.settings.prefactor, self.settings.prefactor
        parameters = self._parameters(seed=1, rotation=self.settings.rotation_for(first))
        fixed = validate_start(first)
        matters = [self._matter(atoms, fixed, parameters)[0] for atoms in (first, saddle, second)]
        before = len(self._failures)
        try:
            # EON writes its Hessian and frequencies to the working directory.
            with tempfile.TemporaryDirectory() as work, contextlib.chdir(work):
                values = tuple(float(v) for v in self._eon.get_prefactors(parameters, *matters))
        except Exception:
            self._raise_interrupt()
            if len(self._failures) > before:
                self._check_model(first)
            return None
        self._raise_interrupt()
        if len(self._failures) > before:
            self._check_model(first)
        low, high = parameters.prefactor_min_value, parameters.prefactor_max_value
        return (
            values
            if all(math.isfinite(value) and low <= value <= high for value in values)
            else None
        )

    def same(self, first: Atoms, first_energy: float, second: Atoms, second_energy: float) -> bool:
        """EON's structure comparison, after an energy check that needs no calculation."""

        if abs(first_energy - second_energy) > self.settings.match_energy_eV:
            return False
        rotation = self.settings.rotation_for(first)
        matters = [
            self._matter(atoms, validate_start(atoms), self._comparison[rotation])[0]
            for atoms in (first, second)
        ]
        # EON's comparison up to both rotation and exchange matches no structure of two or more
        # elements, not even an exact copy, so such a structure is compared up to rotation only.
        exchange = self.settings.equivalent_atoms and not (rotation and len(set(first.numbers)) > 1)
        return bool(self._eon.structures_equal(*matters, exchange))
