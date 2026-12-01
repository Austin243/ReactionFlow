"""Endpoint relaxation, NVT NEB or constant-pressure SSNEB, and the saddle check."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass, replace
from itertools import product
from numbers import Integral, Real
from typing import Any

import numpy as np
from ase import Atoms, units
from ase.calculators.calculator import Calculator
from ase.calculators.singlepoint import SinglePointCalculator
from ase.geometry import find_mic
from ase.mep import NEB
from ase.optimize import FIRE

from .candidates import ReactionCandidate
from .detection import Bond, BondDetectorConfig, _is_count, atom_ids, canonical_copy, classify_bonds
from .ssneb import SSNEB, cell_filter

CalculatorProvider = Callable[[str], AbstractContextManager[Calculator]]

# The saddle's Hessian covers the atoms that move more than _ACTIVE_MOTION_A between the images
# either side of it, and at least _MIN_ACTIVE_ATOMS atoms. Each side of the connectivity check
# starts from the saddle moved along its lowest mode until the atom that moves most has moved
# _CONNECTIVITY_DISPLACEMENT_A.
_ACTIVE_MOTION_A = 0.05
_MIN_ACTIVE_ATOMS = 6
_CONNECTIVITY_DISPLACEMENT_A = 0.1

# A converged CI-NEB band ends as one of these, and only saddle_validated carries a barrier.
CONVERGED_STATUSES = frozenset(
    {"saddle_validated", "no_saddle", "saddle_rejected", "saddle_unchecked"}
)

# Settings of the frequency check that the saddle check replaced. Campaign and state files that
# still name them open, and the settings are ignored.
_RETIRED_KEYS = frozenset({"active_radius", "imaginary_frequency_cutoff_cm1"})


class _EndpointUnresolved(ValueError):
    pass


class BarrierTimeLimit(BaseException):
    """Ends a refinement as ``time_limit``.

    Not an Exception: the Hessian and the connectivity check record any Exception as their own
    failure and carry on, which would report the wrong status and keep running the model.
    """


@dataclass(frozen=True, slots=True)
class PathwayConfig:
    """Small set of controls for endpoint relaxation, CI-NEB, and the saddle check.

    ``reactant_lookback`` is how many observations before the tracker's reactant frame refinement
    may go back for a frame with every changed bond on its reactant side, and ``split_steps``
    refines an event that changes several bonds one step per intermediate it passes through.
    """

    relax_fmax: float = 0.05
    relax_steps: int = 2000
    images: int = 7
    neb_fmax: float = 0.05
    neb_steps: int = 2000
    ci_neb_steps: int = 2000
    max_volume_change_fraction: float = 0.05
    max_cell_strain: float = 0.05
    frequency_delta: float = 0.01
    curvature_cutoff_eV_A2: float = 0.05
    reactant_lookback: int = 10
    split_steps: bool = True

    def __post_init__(self) -> None:
        positive_floats = (self.relax_fmax, self.neb_fmax, self.frequency_delta)
        if any(
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not np.isfinite(value)
            or value <= 0
            for value in positive_floats
        ):
            raise ValueError("force tolerances and frequency delta must be positive")
        counts = (self.relax_steps, self.images, self.neb_steps, self.ci_neb_steps)
        if any(isinstance(count, bool) or not isinstance(count, Integral) for count in counts):
            raise ValueError("step counts and images must be whole numbers")
        if self.relax_steps < 1 or self.images < 3 or self.neb_steps < 1 or self.ci_neb_steps < 1:
            raise ValueError("step counts must be positive and NEB needs at least three images")
        non_negative_floats = (
            self.max_volume_change_fraction,
            self.max_cell_strain,
            self.curvature_cutoff_eV_A2,
        )
        if any(
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not np.isfinite(value)
            or value < 0
            for value in non_negative_floats
        ):
            raise ValueError("cell-change limits and the curvature cutoff must be non-negative")
        if not _is_count(self.reactant_lookback, 0):
            raise ValueError("reactant_lookback must be a non-negative whole number")
        if not isinstance(self.split_steps, bool):
            raise ValueError("split_steps must be true or false")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> PathwayConfig:
        return cls(**{key: item for key, item in value.items() if key not in _RETIRED_KEYS})


@dataclass(frozen=True, slots=True)
class FrequencyValidation:
    """Fixed-cell Hessian of the saddle image over the atoms that move through it.

    Modes are the eigenvalues of the Cartesian Hessian below -curvature_cutoff_eV_A2.
    frequencies_cm1 comes from the same Hessian with mass weighting, with imaginary frequencies
    as negative values; a Hessian has the same number of negative eigenvalues either way.
    """

    status: str
    transition_state_index: int | None
    active_atom_ids: tuple[int, ...]
    displacement_A: float
    curvature_cutoff_eV_A2: float
    scope: str = "active_atoms_fixed_environment"
    active_max_force_eV_A: float | None = None
    eigenvalues_eV_A2: tuple[float, ...] = ()
    frequencies_cm1: tuple[float, ...] = ()
    tangent_overlap: float | None = None
    primary_mode: tuple[tuple[float, float, float], ...] = ()
    message: str = ""


@dataclass(frozen=True, slots=True)
class ConnectivityCheck:
    """Where the saddle relaxes when moved both ways along its lowest mode.

    displacement_A is how far the atom that moves most is moved. Each side is "reactant",
    "product", "other", "ambiguous" (a pair left inside the hysteresis gap), "not_converged", or
    "no_step" (the moved copy already met the force tolerance, so the mode is too soft to test at
    this displacement). When both ends of the band have the same bonds, a side reaches the end
    nearer to it.
    """

    status: str
    displacement_A: float
    sides: tuple[str, ...] = ()
    message: str = ""


@dataclass(frozen=True, slots=True)
class PathwayOutcome:
    """Bounded result with calculator-free snapshots of the attempted path.

    ``frames`` are the saved frames the reactant was relaxed from and the product built from. An
    event refined in steps is ``stepwise``, with no band of its own and one result per step.
    """

    status: str
    barrier: float | None = None
    energies: tuple[float, ...] = ()
    images: tuple[Atoms, ...] = ()
    message: str = ""
    frequency_validation: FrequencyValidation | None = None
    connectivity: ConnectivityCheck | None = None
    method: str = "neb"
    pressure_GPa: float | None = None
    enthalpies: tuple[float, ...] = ()
    volumes: tuple[float, ...] = ()
    frames: tuple[int, int] | None = None
    steps: tuple[PathwayStep, ...] = ()

    @property
    def barrier_quantity(self) -> str:
        return "potential_energy" if self.pressure_GPa is None else "enthalpy"

    @property
    def converged(self) -> bool:
        return self.status in CONVERGED_STATUSES

    def to_dict(self) -> dict[str, Any]:
        """The outcome without its images, as result.json and check.json store it."""

        return {
            "status": self.status,
            "barrier_eV": self.barrier,
            "energies_eV": list(self.energies),
            "method": self.method,
            "pressure_GPa": self.pressure_GPa,
            "barrier_quantity": self.barrier_quantity,
            "enthalpies_eV": list(self.enthalpies),
            "volumes_A3": list(self.volumes),
            "message": self.message,
            "frequency_validation": (
                None if self.frequency_validation is None else asdict(self.frequency_validation)
            ),
            "connectivity": None if self.connectivity is None else asdict(self.connectivity),
            "frames": None if self.frames is None else list(self.frames),
            "steps": [
                {"step": number, "status": step.outcome.status, "barrier_eV": step.outcome.barrier}
                for number, step in enumerate(self.steps, 1)
            ],
        }


@dataclass(frozen=True, slots=True)
class PathwayStep:
    """One step of an event refined through its intermediates, with the bonds of its two ends
    inside the event's region."""

    outcome: PathwayOutcome
    reactant_bonds: frozenset[Bond]
    product_bonds: frozenset[Bond]


def _check_pressure(pressure_GPa: float | None) -> None:
    if pressure_GPa is not None and (
        isinstance(pressure_GPa, bool)
        or not isinstance(pressure_GPa, Real)
        or not np.isfinite(pressure_GPa)
    ):
        raise ValueError("pressure_GPa must be a finite number or None")


def _standard_cell(atoms: Atoms) -> None:
    if (
        not atoms.pbc.all()
        or atoms.cell.rank < 3
        or not np.isfinite(atoms.cell).all()
        or np.linalg.det(atoms.cell) <= 0
    ):
        raise _EndpointUnresolved("SSNEB requires fully periodic right-handed cells")
    # Remove rigid cell rotation without changing fractional coordinates
    # or internal geometry. These are copies, never the MD checkpoint.
    cell, rotation = atoms.cell.standard_form()
    atoms.positions = atoms.positions @ rotation.T
    atoms.set_cell(cell)


def _align_periodic(atoms: Atoms, reference: Atoms, *, variable_cell: bool) -> None:
    """Shift ``atoms`` by whole lattice vectors to the image nearest ``reference``."""

    if variable_cell:
        reference_cell = np.asarray(reference.cell)
        reference_positions = atoms.get_scaled_positions(wrap=False) @ reference_cell
        difference = reference_positions - reference.positions
        displacement = find_mic(difference, cell=reference.cell, pbc=True)[0]
        shifts = np.rint(np.linalg.solve(reference_cell.T, (displacement - difference).T).T)
        if np.any(shifts):
            atoms.positions = atoms.positions + shifts @ np.asarray(atoms.cell)
    elif reference.pbc.any():
        difference = atoms.positions - reference.positions
        displacement = find_mic(difference, cell=reference.cell, pbc=reference.pbc)[0]
        if np.any(np.abs(displacement - difference) > 1e-12):
            atoms.positions = reference.positions + displacement


def _prepare_frames(
    frames: Mapping[int, Atoms], config: PathwayConfig, *, variable_cell: bool
) -> dict[int, Atoms]:
    """Constraint-free copies in the first frame's atom order, unwrapped step by step."""

    frame_numbers = list(frames)
    reactant = canonical_copy(frames[frame_numbers[0]])
    reactant.set_constraint()
    first_ids = atom_ids(reactant)
    if variable_cell:
        _standard_cell(reactant)
    prepared = {frame_numbers[0]: reactant}
    previous = reactant
    for frame_number in frame_numbers[1:]:
        product = canonical_copy(frames[frame_number])
        product.set_constraint()
        second_ids = atom_ids(product)
        if set(first_ids) != set(second_ids):
            raise ValueError("reactant and product atom IDs differ")
        order = {atom_id: index for index, atom_id in enumerate(second_ids)}
        product = product[[order[atom_id] for atom_id in first_ids]]
        if reactant.get_chemical_symbols() != product.get_chemical_symbols():
            raise ValueError("reactant and product elements differ")
        if reactant.pbc.tolist() != product.pbc.tolist():
            raise _EndpointUnresolved("reactant and product periodicity differs")
        if variable_cell:
            _standard_cell(product)
        elif not np.array_equal(reactant.cell, product.cell):
            if not reactant.pbc.all() or reactant.cell.rank < 3 or product.cell.rank < 3:
                raise _EndpointUnresolved(
                    "changed cells require fully periodic nonsingular endpoints"
                )
            reactant_volume = abs(float(np.linalg.det(reactant.cell)))
            product_volume = abs(float(np.linalg.det(product.cell)))
            try:
                deformation = np.linalg.solve(reactant.cell, product.cell)
                strain = float(np.max(np.abs(np.linalg.svd(deformation, compute_uv=False) - 1)))
            except np.linalg.LinAlgError:
                raise _EndpointUnresolved("endpoint cell is singular") from None
            volume_change = abs(product_volume / reactant_volume - 1)
            if volume_change > config.max_volume_change_fraction or strain > config.max_cell_strain:
                raise _EndpointUnresolved("endpoint cell change exceeds pathway limits")
            product.set_cell(reactant.cell, scale_atoms=True)

        _align_periodic(product, previous, variable_cell=variable_cell)
        prepared[frame_number] = product
        previous = product
    return prepared


def _local(candidate: ReactionCandidate) -> Callable[[Collection[Bond]], set[Bond]]:
    """Pairs inside the reacting region, plus any pair involving an atom of a changed bond."""

    region = set(candidate.atom_ids)
    changed = candidate.reactant_bonds ^ candidate.product_bonds
    changed_atoms = {atom_id for bond in changed for atom_id in bond}
    return lambda bonds: {
        bond for bond in bonds if region.issuperset(bond) or changed_atoms.intersection(bond)
    }


def _on_reactant_side(
    atoms: Atoms, candidate: ReactionCandidate, detector_config: BondDetectorConfig
) -> bool:
    """Whether each bond the candidate breaks is within its formation distance, and each bond it
    forms at or beyond its break distance."""

    bonded, gap = classify_bonds(atoms, detector_config)
    return all(
        bond in bonded if bond in candidate.reactant_bonds else bond not in bonded | gap
        for bond in candidate.reactant_bonds ^ candidate.product_bonds
    )


def _made(
    atoms: Atoms, candidate: ReactionCandidate, detector_config: BondDetectorConfig
) -> frozenset[Bond] | None:
    """The candidate's bond changes that a relaxed structure holds, or None when it also holds
    another change near them or a pair there inside the hysteresis gap."""

    local = _local(candidate)
    bonded, gap = classify_bonds(atoms, detector_config)
    made = frozenset(local(bonded) ^ candidate.reactant_bonds)
    if local(gap) or not made <= candidate.reactant_bonds ^ candidate.product_bonds:
        return None
    return made


def _matches_outside(
    relaxed: Atoms, frame: Atoms, changed: Collection[Bond], detector_config: BondDetectorConfig
) -> bool:
    """Whether a relaxed structure has the frame's bonds everywhere but the changed ones.

    Only a pair on opposite sides of the hysteresis gap in the two counts as a difference.
    """

    bonded, gap = classify_bonds(relaxed, detector_config)
    expected, unknown = classify_bonds(frame, detector_config)
    return not ((bonded ^ expected) - gap - unknown).difference(changed)


def _endpoint_status(
    candidate: ReactionCandidate,
    reactant: Atoms,
    product: Atoms,
    detector_config: BondDetectorConfig,
) -> tuple[str, str] | None:
    """Check the relaxed endpoints against the candidate with the detector's thresholds."""

    changed_bonds = candidate.reactant_bonds ^ candidate.product_bonds
    local = _local(candidate)
    (reactant_bonds, reactant_gap), (product_bonds, product_gap) = (
        classify_bonds(endpoint, detector_config) for endpoint in (reactant, product)
    )
    if local(reactant_gap | product_gap):
        return "unresolved", "a relaxed changed bond remains inside the hysteresis gap"
    if local(reactant_bonds) == local(product_bonds):
        return "collapsed", "relaxed endpoints occupy the same changed-bond basin"
    if (local(reactant_bonds), local(product_bonds)) != (
        local(candidate.reactant_bonds),
        local(candidate.product_bonds),
    ):
        return "unresolved", "relaxed endpoints do not match the candidate topology"
    # With every atom free, relaxation can also form or break bonds away from the reaction; a
    # difference between the endpoints there would enter the path and the barrier.
    outside = (reactant_bonds ^ product_bonds) - changed_bonds
    if outside:
        pairs = ", ".join(f"{first}-{second}" for first, second in sorted(outside)[:5])
        return "unresolved", f"relaxation changed bonds outside the reaction: {pairs}"
    # Connectivity requires both relaxed endpoints to be unambiguous across the whole cell, so
    # stop before NEB when a spectator pair sits inside the hysteresis gap.
    outside_gap = reactant_gap | product_gap
    if outside_gap:
        pairs = ", ".join(f"{first}-{second}" for first, second in sorted(outside_gap)[:5])
        return (
            "unresolved",
            f"a relaxed endpoint contains spectator pairs inside the hysteresis gap: {pairs}",
        )
    return None


def _ended(status: str, images: list[Atoms], message: object) -> PathwayOutcome:
    """An outcome with no barrier and calculator-free snapshots of the images it stopped at."""

    return PathwayOutcome(
        status, images=tuple(image.copy() for image in images), message=str(message)
    )


def _hessian(
    atoms: Atoms, active: Sequence[int], calculator: Calculator, step: float
) -> np.ndarray:
    """Symmetrized central-difference Hessian in eV/Å² over the active atoms, cell fixed."""

    columns = []
    for atom, axis in product(active, range(3)):
        gradients = []
        for sign in (1.0, -1.0):
            trial = atoms.copy()
            trial.positions[atom, axis] += sign * step
            trial.calc = calculator
            gradients.append(-trial.get_forces(apply_constraint=False)[active].reshape(-1))
        columns.append((gradients[0] - gradients[1]) / (2 * step))
    hessian = np.column_stack(columns)
    return 0.5 * (hessian + hessian.T)


def _internal_tangent(before: Atoms, saddle: Atoms, after: Atoms) -> np.ndarray:
    """Band displacement across the saddle in its fixed cell, free of uniform cell strain."""

    if (
        saddle.pbc.any()
        and not (
            np.array_equal(before.cell, saddle.cell) and np.array_equal(after.cell, saddle.cell)
        )
        and all(
            np.isfinite(image.cell).all() and image.cell.rank == 3
            for image in (before, saddle, after)
        )
    ):
        scaled = after.get_scaled_positions(wrap=False) - before.get_scaled_positions(wrap=False)
        tangent = scaled @ np.asarray(saddle.cell)
    else:
        tangent = after.positions - before.positions
    if saddle.pbc.any():
        tangent = find_mic(tangent, cell=saddle.cell, pbc=saddle.pbc)[0]
    return tangent


def _validate_frequencies(
    images: Sequence[Atoms], profile: Sequence[float], calculator: Calculator, config: PathwayConfig
) -> FrequencyValidation:
    transition_state_index: int | None = None
    active_atom_ids: tuple[int, ...] = ()
    active_max_force: float | None = None
    try:
        transition_state_index = 1 + int(np.argmax(profile[1:-1]))
        saddle = images[transition_state_index]
        before, after = images[transition_state_index - 1], images[transition_state_index + 1]
        tangent = _internal_tangent(before, saddle, after)
        moves = np.linalg.norm(tangent, axis=1)
        active = np.flatnonzero(moves > _ACTIVE_MOTION_A)
        if len(active) < _MIN_ACTIVE_ATOMS:  # a very local mode: keep the atoms that move most
            active = np.sort(np.argsort(moves)[-_MIN_ACTIVE_ATOMS:])
        active_atom_ids = tuple(atom_ids(saddle)[index] for index in active)
        evaluated = saddle.copy()
        evaluated.calc = calculator
        forces = evaluated.get_forces(apply_constraint=False)[active]
        active_max_force = float(np.linalg.norm(forces, axis=1).max())
        hessian = _hessian(saddle, active, calculator, config.frequency_delta)
        if not np.isfinite(active_max_force) or not np.isfinite(hessian).all():
            raise ValueError("saddle forces or Hessian are non-finite")

        values, vectors = np.linalg.eigh(hessian)
        modes = int((values < -config.curvature_cutoff_eV_A2).sum())
        weights = np.repeat(saddle.get_masses()[active] ** -0.5, 3)
        weighted = np.linalg.eigvalsh(hessian * np.outer(weights, weights))
        # hbar sqrt(eV / Å² / amu) in cm⁻¹
        scale = units._hbar * 1e10 / np.sqrt(units._e * units._amu) / units.invcm
        frequencies = np.sign(weighted) * scale * np.sqrt(np.abs(weighted))
        lowest = vectors[:, 0]
        primary = tuple(tuple(map(float, row)) for row in lowest.reshape(-1, 3)) if modes else ()
        along = tangent[active].reshape(-1)
        length = float(np.linalg.norm(along))
        return FrequencyValidation(
            status={0: "zero_imaginary_modes", 1: "one_imaginary_mode"}.get(
                modes, "multiple_imaginary_modes"
            ),
            transition_state_index=transition_state_index,
            active_atom_ids=active_atom_ids,
            displacement_A=config.frequency_delta,
            curvature_cutoff_eV_A2=config.curvature_cutoff_eV_A2,
            active_max_force_eV_A=active_max_force,
            eigenvalues_eV_A2=tuple(map(float, values)),
            frequencies_cm1=tuple(map(float, frequencies)),
            tangent_overlap=float(abs(lowest @ along) / length) if length else None,
            primary_mode=primary,
        )
    except Exception as exc:
        return FrequencyValidation(
            status="failed",
            transition_state_index=transition_state_index,
            active_atom_ids=active_atom_ids,
            displacement_A=config.frequency_delta,
            curvature_cutoff_eV_A2=config.curvature_cutoff_eV_A2,
            active_max_force_eV_A=active_max_force,
            message=str(exc),
        )


def _minimize(
    atoms: Atoms, calculator: Calculator, config: PathwayConfig, pressure_GPa: float | None
) -> tuple[bool, int]:
    """Relax like an endpoint (cell filter at pressure for NPT); return (converged, steps)."""

    atoms.calc = calculator
    try:
        target = (
            atoms if pressure_GPa is None else cell_filter(atoms, pressure_GPa, atoms.cell.copy())
        )
        optimizer = FIRE(target, logfile=None)
        converged = bool(optimizer.run(fmax=config.relax_fmax, steps=config.relax_steps))
        return converged, int(optimizer.nsteps)
    finally:
        atoms.calc = None


@dataclass(frozen=True, slots=True)
class _Refinement:
    """What every relaxation and band of one ``refine_pathway`` call shares."""

    calculator_provider: CalculatorProvider
    options: PathwayConfig
    detector_config: BondDetectorConfig
    pressure_GPa: float | None


def _relax(atoms: Atoms, stage: str, setup: _Refinement) -> bool:
    with setup.calculator_provider(stage) as calculator:
        return _minimize(atoms, calculator, setup.options, setup.pressure_GPa)[0]


def _rmsd(atoms: Atoms, reference: Atoms) -> float:
    difference = atoms.positions - reference.positions
    if reference.pbc.any():
        difference = find_mic(difference, cell=reference.cell, pbc=reference.pbc)[0]
    return float(np.sqrt((difference**2).sum(axis=1).mean()))


def _check_connectivity(
    saddle: Atoms,
    mode: tuple[tuple[float, float, float], ...],
    active_indices: tuple[int, ...],
    calculator: Calculator,
    config: PathwayConfig,
    pressure_GPa: float | None,
    detector_config: BondDetectorConfig,
    *,
    endpoints: tuple[Atoms, Atoms],
) -> ConnectivityCheck:
    """Relax the saddle moved both ways along its lowest mode and classify each side."""

    sides: list[str] = []
    try:
        (reactant, reactant_gap), (product, product_gap) = (
            classify_bonds(endpoint, detector_config) for endpoint in endpoints
        )
        if reactant_gap or product_gap:
            return ConnectivityCheck(
                "inconclusive",
                _CONNECTIVITY_DISPLACEMENT_A,
                message="a relaxed endpoint contains atom pairs inside the hysteresis gap",
            )
        vectors = np.asarray(mode, dtype=float)
        step = _CONNECTIVITY_DISPLACEMENT_A * vectors / np.linalg.norm(vectors, axis=1).max()
        for sign in (-1.0, 1.0):
            side = saddle.copy()
            side.positions[list(active_indices)] += sign * step
            converged, steps = _minimize(side, calculator, config, pressure_GPa)
            if not converged:
                sides.append("not_converged")
                continue
            if steps == 0:
                sides.append("no_step")
                continue
            # Every atom is free during descent; spectator changes and ambiguous pairs
            # must not count as reaching either of the actual relaxed NEB endpoints.
            bonds, gap = classify_bonds(side, detector_config)
            if gap:
                sides.append("ambiguous")
            elif bonds == reactant == product:
                # A step that changes no bond, such as a conformer change: the nearer end.
                nearer = _rmsd(side, endpoints[0]) <= _rmsd(side, endpoints[1])
                sides.append("reactant" if nearer else "product")
            else:
                sides.append(
                    "reactant" if bonds == reactant else "product" if bonds == product else "other"
                )
    except Exception as exc:
        return ConnectivityCheck(
            "failed", _CONNECTIVITY_DISPLACEMENT_A, tuple(sides), message=str(exc)
        )
    if sorted(sides) == ["product", "reactant"]:
        status = "connects_endpoints"
    elif {"not_converged", "no_step", "ambiguous"} & set(sides):
        status = "inconclusive"
    else:
        status = "does_not_connect"
    return ConnectivityCheck(status, _CONNECTIVITY_DISPLACEMENT_A, tuple(sides))


def _verdict(
    validation: FrequencyValidation, connectivity: ConnectivityCheck | None
) -> tuple[str, str]:
    if validation.status == "failed":
        return "saddle_unchecked", f"the Hessian failed: {validation.message}"
    if validation.status == "zero_imaginary_modes":
        return "no_saddle", "the highest image has no negative curvature beyond the cutoff"
    if validation.status == "multiple_imaginary_modes":
        return "saddle_rejected", "the highest image has more than one negative curvature"
    assert connectivity is not None
    if connectivity.status == "connects_endpoints":
        return "saddle_validated", ""
    if connectivity.status == "does_not_connect":
        return "saddle_rejected", "the saddle does not relax to both ends of the band"
    if connectivity.status == "failed":
        return "saddle_unchecked", f"the connectivity check failed: {connectivity.message}"
    detail = f": {connectivity.message}" if connectivity.message else ""
    return "saddle_unchecked", f"the connectivity check was inconclusive{detail}"


def _one_atom_list(images: Sequence[Atoms]) -> list[Atoms]:
    """The images in the first one's atom order, or a refusal if they do not hold the same atoms."""

    first = images[0]
    ids = atom_ids(first)
    band = [first]
    for number, image in enumerate(images[1:], 1):
        order = {atom_id: index for index, atom_id in enumerate(atom_ids(image))}
        if order.keys() != set(ids):
            raise ValueError(f"band image {number} holds different atoms from image 0")
        if list(order) != list(ids):
            image = image[[order[atom_id] for atom_id in ids]]
        if image.get_chemical_symbols() != first.get_chemical_symbols():
            raise ValueError(f"band image {number} holds different elements from image 0")
        if image.pbc.tolist() != first.pbc.tolist():
            raise ValueError(f"band image {number} has different periodicity from image 0")
        band.append(image)
    return band


def check_saddle(
    images: Sequence[Atoms],
    calculator: Calculator,
    *,
    detector_config: BondDetectorConfig,
    config: PathwayConfig | None = None,
    pressure_GPa: float | None = None,
) -> PathwayOutcome:
    """Test whether a converged band's highest interior image is a saddle between its two ends.

    The image must have exactly one negative curvature in its fixed-cell Hessian, and the saddle
    moved both ways along that mode must relax to the two ends; only then does the outcome carry a
    barrier. The profile is the energy, or the enthalpy at ``pressure_GPa``, where the sides also
    relax the cell. The images are not changed.
    """

    options = config or PathwayConfig()
    _check_pressure(pressure_GPa)
    if len(images) < 3:
        raise ValueError("a band needs its two ends and at least one image between them")
    carrying = {"atom_id" in image.arrays or "atom_ids" in image.info for image in images}
    if len(carrying) > 1:
        raise ValueError("some band images carry atom IDs and others do not, so atoms cannot match")
    band = _one_atom_list([canonical_copy(image) for image in images])
    for image in band:
        image.set_constraint()
    if pressure_GPa is not None:
        for image in band:
            if not image.pbc.all() or not np.isfinite(image.cell).all() or image.cell.rank < 3:
                raise ValueError(
                    "a band checked at a pressure needs a fully periodic full cell for every image"
                )
    energies = []
    for image in band:
        image.calc = calculator
        try:
            energies.append(float(image.get_potential_energy()))
        finally:
            image.calc = None
    volumes: tuple[float, ...] = ()
    enthalpies: tuple[float, ...] = ()
    if pressure_GPa is not None:
        volumes = tuple(float(image.get_volume()) for image in band)
        enthalpies = tuple(
            energy + pressure_GPa * units.GPa * volume
            for energy, volume in zip(energies, volumes, strict=True)
        )
    profile = energies if pressure_GPa is None else enthalpies
    common: dict[str, Any] = {
        "energies": tuple(energies),
        "enthalpies": enthalpies,
        "volumes": volumes,
        "images": tuple(band),
        "pressure_GPa": pressure_GPa,
    }
    if not np.isfinite(profile).all():
        message = "the model returned a non-finite energy for a band image"
        return PathwayOutcome("saddle_unchecked", message=message, **common)
    # A saddle between two minima lies above both. When an endpoint is the highest point, the band
    # has not found one, so there is no barrier or saddle to check.
    if max(profile[1:-1]) <= max(profile[0], profile[-1]):
        return PathwayOutcome(
            "no_saddle",
            message="an endpoint is the highest point, so the band holds no saddle",
            **common,
        )
    validation = _validate_frequencies(band, profile, calculator, options)
    connectivity = None
    if validation.primary_mode:
        assert validation.transition_state_index is not None
        index = {atom_id: position for position, atom_id in enumerate(atom_ids(band[0]))}
        connectivity = _check_connectivity(
            band[validation.transition_state_index],
            validation.primary_mode,
            tuple(index[atom_id] for atom_id in validation.active_atom_ids),
            calculator,
            options,
            pressure_GPa,
            detector_config,
            endpoints=(band[0], band[-1]),
        )
    status, message = _verdict(validation, connectivity)
    return PathwayOutcome(
        status,
        barrier=max(profile) - profile[0] if status == "saddle_validated" else None,
        message=message,
        frequency_validation=validation,
        connectivity=connectivity,
        **common,
    )


def largest_forces(outcome: PathwayOutcome, calculator: Calculator) -> dict[str, float | None]:
    """The largest atomic force in eV/Å on a checked band's first, highest and last images, or None
    for an image where the model fails or gives no finite one.

    ``check_saddle`` asks only about curvature and connectivity, and takes the barrier from the
    first image as given. These say whether the images it read are stationary points at all.
    """

    profile = outcome.enthalpies or outcome.energies
    forces: dict[str, float | None] = {}
    for name, index in (
        ("first", 0),
        ("highest", 1 + int(np.argmax(profile[1:-1]))),
        ("last", len(profile) - 1),
    ):
        atoms = outcome.images[index].copy()
        atoms.calc = calculator
        try:
            largest = float(np.linalg.norm(atoms.get_forces(apply_constraint=False), axis=1).max())
        except Exception:  # the verdict is already made, and this must not cost it
            largest = float("nan")
        forces[name] = largest if np.isfinite(largest) else None
    return forces


def refine_pathway(
    candidate: ReactionCandidate,
    *,
    calculator_provider: CalculatorProvider,
    config: PathwayConfig | None = None,
    detector_config: BondDetectorConfig,
    pressure_GPa: float | None = None,
    frames: Mapping[int, Atoms] | None = None,
) -> PathwayOutcome:
    """Run NVT NEB, or SSNEB when a target pressure (including zero) is supplied, then gate the
    converged band with ``check_saddle``.

    ``frames`` are saved observations by frame number. The reactant is relaxed from the latest one
    no later than the candidate's reactant frame, and at most ``reactant_lookback`` observations
    before it, in which every changed bond is on its reactant side of the hysteresis gap. With
    ``split_steps``, an event that changes several bonds is refined one step at a time through the
    intermediates that the frames between its reactant and product relax into.
    """

    _check_pressure(pressure_GPa)
    frames = frames or {}
    if not candidate.resolved:
        outcome = PathwayOutcome("unresolved", message="candidate topology was not resolved")
    elif candidate.reactant_bonds == candidate.product_bonds:
        outcome = PathwayOutcome("unresolved", message="candidate has no changed bonds")
    else:
        options = config or PathwayConfig()
        setup = _Refinement(calculator_provider, options, detector_config, pressure_GPa)
        outcome = _refine_pathway(candidate, setup, frames)
    method = "neb" if pressure_GPa is None else "ssneb"
    steps = tuple(
        replace(step, outcome=replace(step.outcome, method=method, pressure_GPa=pressure_GPa))
        for step in outcome.steps
    )
    return replace(outcome, method=method, pressure_GPa=pressure_GPa, steps=steps)


def _refine_pathway(
    candidate: ReactionCandidate, setup: _Refinement, frames: Mapping[int, Atoms]
) -> PathwayOutcome:
    options, detector_config = setup.options, setup.detector_config
    changed = candidate.reactant_bonds ^ candidate.product_bonds
    first, last = candidate.reactant_frame, candidate.product_frame
    saved = {**frames, first: candidate.reactant, last: candidate.product}
    images: list[Atoms] = []
    try:
        # By the tracker's reactant frame a changed bond can already be inside its hysteresis gap,
        # and relaxing that frame can carry the change on, so the reactant comes from the latest
        # frame before the bonds began to change.
        start = next(
            (
                frame
                for frame in range(first, first - options.reactant_lookback - 1, -1)
                if frame in saved and _on_reactant_side(saved[frame], candidate, detector_config)
            ),
            first,
        )
        variable_cell = setup.pressure_GPa is not None
        use_intermediates = options.split_steps and len(changed) > 1

        def prepare_window(begin: int) -> dict[int, Atoms]:
            if use_intermediates:
                window = {frame: saved[frame] for frame in sorted(saved) if begin <= frame <= last}
            else:
                window = {begin: saved[begin], last: saved[last]}
            return _prepare_frames(window, options, variable_cell=variable_cell)

        try:
            prepared = prepare_window(start)
        except _EndpointUnresolved:
            if start == first:
                raise
            start = first
            prepared = prepare_window(start)
        if not set(candidate.atom_ids) <= set(atom_ids(prepared[start])):
            raise ValueError("candidate atom IDs are missing from its endpoints")
        images = [prepared[start], prepared[last]]

        def relaxed(frame: int, stage: str) -> tuple[Atoms, bool]:
            atoms = prepared[frame].copy()
            converged = _relax(atoms, stage, setup)
            return atoms, converged

        reactant, converged = relaxed(start, "relax_reactant")
        if start != first and not (
            converged and _matches_outside(reactant, candidate.reactant, changed, detector_config)
        ):
            # Bonds away from the event differ between the two frames, so keep the tracker's.
            start = first
            prepared = prepare_window(start)
            images = [prepared[start], prepared[last]]
            reactant, converged = relaxed(start, "relax_reactant")
        state = _made(reactant, candidate, detector_config) if converged else None
        # The intermediates in the order the trajectory reached them, each with the first frame
        # that relaxes into it.
        ends: list[tuple[frozenset[Bond], int]] = []
        if options.split_steps and len(changed) > 1 and state is not None and state != changed:
            for frame in prepared:
                if not start < frame < last:
                    continue
                atoms, done = relaxed(frame, "relax_frame")
                made = _made(atoms, candidate, detector_config) if done else None
                if made == changed:
                    break
                if made is not None and made > (ends[-1][0] if ends else state):
                    ends.append((made, frame))
        ends.append((changed, last))
    except BarrierTimeLimit as exc:
        return _ended("time_limit", images, exc)
    except _EndpointUnresolved as exc:
        return _ended("unresolved", images, exc)
    except Exception as exc:
        return _ended("failed", images, exc)

    initial = candidate.reactant_bonds
    steps: list[PathwayStep] = []
    before: frozenset[Bond] = frozenset()
    if options.split_steps and state is not None and 0 < len(state) < len(changed):
        # The reactant frame relaxes into an intermediate, so the steps from there still count.
        before = state
        partway = _ended(
            "unresolved", [reactant], "the reactant frame relaxes partway along the event"
        )
        steps.append(PathwayStep(partway, initial, initial ^ state))
    source: int = start
    end: Atoms | None = reactant
    for made, frame in ends:
        step = replace(candidate, reactant_bonds=initial ^ before, product_bonds=initial ^ made)
        if steps and steps[-1].outcome.status == "time_limit":
            outcome = replace(steps[-1].outcome, images=())
        elif end is None:
            outcome = PathwayOutcome("unresolved", message="the step before ended elsewhere")
        else:
            outcome, end = _refine_step(step, end, converged, prepared[frame], setup)
        outcome = replace(outcome, frames=(source, frame))
        steps.append(PathwayStep(outcome, step.reactant_bonds, step.product_bonds))
        before, source, converged = made, frame, True
    if len(steps) == 1:
        return steps[0].outcome
    return PathwayOutcome(
        "stepwise",
        message=f"refined in {len(steps)} steps through {len(steps) - 1} intermediates",
        frames=(start, last),
        steps=tuple(steps),
    )


def _refine_step(
    candidate: ReactionCandidate,
    reactant: Atoms,
    reactant_converged: bool,
    frame: Atoms,
    setup: _Refinement,
) -> tuple[PathwayOutcome, Atoms | None]:
    """Refine the candidate from its relaxed reactant to a product built from the frame.

    Returns the outcome and, once both ends match the candidate, the relaxed product, where the
    next step starts.
    """

    options = setup.options
    images = [reactant]
    end: Atoms | None = None
    try:
        changed = candidate.reactant_bonds ^ candidate.product_bonds
        reacting = {atom_id for bond in changed for atom_id in bond}
        index = {atom_id: position for position, atom_id in enumerate(atom_ids(reactant))}
        moved = [
            index[atom_id]
            for bond in candidate.reactant_bonds | candidate.product_bonds
            if reacting.intersection(bond)
            for atom_id in bond
        ]
        # The product starts from the relaxed reactant, cell included, with only the atoms in
        # changed bonds and the atoms bonded to them where they sat in the product frame. Every
        # other atom starts at the same minimum in both endpoints, so the band spends its images
        # on the reaction rather than on hot-frame motion around it, and a hot frame cannot relax
        # the surroundings differently in each. Those atoms are placed, not moved by how far they
        # went between the frames: relaxing the reactant can swing a stretched atom round its
        # partner, and that move added on can land it on a neighbor. Nothing is constrained:
        # every atom and, for NPT, the cell relax.
        variable_cell = setup.pressure_GPa is not None
        product = frame.copy()
        _align_periodic(product, reactant, variable_cell=variable_cell)
        start = reactant.get_scaled_positions(wrap=False)
        start[moved] = product.get_scaled_positions(wrap=False)[moved]
        product.set_cell(reactant.cell)
        product.set_scaled_positions(start)
        images = [reactant, product]
        product_converged = _relax(product, "relax_product", setup)
        if not reactant_converged or not product_converged:
            return _ended("relaxation_failed", images, "endpoint relaxation did not converge"), None

        endpoint_status = _endpoint_status(candidate, reactant, product, setup.detector_config)
        if endpoint_status is not None:
            status, message = endpoint_status
            return _ended(status, images, message), None

        _align_periodic(product, reactant, variable_cell=variable_cell)
        end = product
        images = [reactant]
        images.extend(reactant.copy() for _ in range(options.images - 2))
        images.append(product)
        if setup.pressure_GPa is None:
            band = NEB(images, climb=False, allow_shared_calculator=True, method="improvedtangent")
            band.interpolate(method="idpp", mic=True)
        else:
            band = SSNEB(images, pressure_GPa=setup.pressure_GPa)
            band.interpolate()
        with setup.calculator_provider("neb") as calculator:
            for image in images:
                image.calc = calculator
            try:
                # The endpoints never move in the band, but ASE asks for their energies and
                # forces (plus stress for SSNEB) on every step; evaluate each once with this
                # lease instead.
                for endpoint in (images[0], images[-1]):
                    cached: dict[str, Any] = {}
                    if setup.pressure_GPa is not None:
                        cached["stress"] = endpoint.get_stress()
                    cached["forces"] = endpoint.get_forces()
                    cached["energy"] = endpoint.get_potential_energy()
                    endpoint.calc = SinglePointCalculator(endpoint, **cached)
                neb_converged = FIRE(band, logfile=None).run(
                    fmax=options.neb_fmax, steps=options.neb_steps
                )
                if not neb_converged:
                    return _ended("neb_failed", images, "initial NEB did not converge"), end
                band.climb = True
                ci_neb_converged = FIRE(band, logfile=None).run(
                    fmax=options.neb_fmax, steps=options.ci_neb_steps
                )
                if not ci_neb_converged:
                    return _ended(
                        "ci_neb_failed", images, "climbing-image NEB did not converge"
                    ), end
                return check_saddle(
                    images,
                    calculator,
                    detector_config=setup.detector_config,
                    config=options,
                    pressure_GPa=setup.pressure_GPa,
                ), end
            finally:
                for image in images:
                    image.calc = None
    except BarrierTimeLimit as exc:
        return _ended("time_limit", images, exc), None
    except Exception as exc:
        return _ended("failed", images, exc), end


__all__ = [
    "CONVERGED_STATUSES",
    "CalculatorProvider",
    "ConnectivityCheck",
    "FrequencyValidation",
    "PathwayConfig",
    "PathwayOutcome",
    "PathwayStep",
    "check_saddle",
    "refine_pathway",
]
