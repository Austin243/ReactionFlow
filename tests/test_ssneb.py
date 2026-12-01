from __future__ import annotations

from contextlib import contextmanager
from typing import ClassVar

import numpy as np
import pytest
from ase import Atoms, units
from ase.build import bulk
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.lj import LennardJones
from ase.constraints import FixAtoms

from reactionflow import BondDetectorConfig, PathwayConfig, ReactionCandidate, refine_pathway
from reactionflow.pathway import _prepare_frames, check_saddle
from reactionflow.ssneb import cell_filter


class VolumeDoubleWell(Calculator):
    """E = (q² - 1/4)² + K/2 (V - V0 - alpha*q)², with fractional-coordinate q."""

    implemented_properties: ClassVar[list[str]] = ["energy", "forces", "stress"]
    stiffness = 0.02
    reference_volume = 216.0
    coupling = 12.0

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        scaled = self.atoms.get_scaled_positions(wrap=False)
        q = 6 * (scaled[1, 0] - scaled[0, 0]) - 1.1
        volume_offset = self.atoms.get_volume() - self.reference_volume - self.coupling * q
        volume_derivative = self.stiffness * volume_offset
        derivative = 4 * q * (q * q - 0.25) - self.coupling * volume_derivative
        forces = np.zeros((len(self.atoms), 3))
        forces[0] = derivative * 6 * np.linalg.inv(self.atoms.cell)[:, 0]
        forces[1] = -forces[0]
        self.results = {
            "energy": (q * q - 0.25) ** 2 + 0.5 * self.stiffness * volume_offset**2,
            "forces": forces,
            "stress": np.diag([volume_derivative] * 3),
        }


@pytest.mark.parametrize("pressure_eV_A3", [0.0, 0.005])
def test_ssneb_finds_pressure_dependent_enthalpy_barrier(pressure_eV_A3):
    reactant = Atoms("H2He", cell=[6, 6, 6], pbc=True)
    reactant.set_array("atom_id", np.arange(3))
    reactant.set_scaled_positions([[0.2, 0.2, 0.2], [0.3, 0.2, 0.2], [0.7, 0.7, 0.7]])
    product = reactant.copy()
    product.positions[0, 0] -= 0.5
    product.positions[1, 0] += 0.5
    # Exercise equal initial cells and drift beyond the old fixed-cell limit.
    if pressure_eV_A3:
        product.set_cell([6.2, 6.2, 6.2], scale_atoms=True)
    candidate = ReactionCandidate(
        reactant=reactant,
        product=product,
        atom_ids=(0, 1),
        reactant_bonds=frozenset({(0, 1)}),
        product_bonds=frozenset(),
        reactant_frame=0,
        product_frame=1,
        observed_frame=2,
        resolved=True,
    )

    @contextmanager
    def volume_calculator(_stage):
        yield VolumeDoubleWell()

    outcome = refine_pathway(
        candidate,
        calculator_provider=volume_calculator,
        pressure_GPa=pressure_eV_A3 / units.GPa,
        detector_config=BondDetectorConfig(pair_thresholds={"H-H": (0.8, 1.2)}),
        config=PathwayConfig(
            relax_fmax=0.001,
            images=5,
            neb_fmax=0.002,
        ),
    )
    assert outcome.converged, outcome.message
    assert outcome.method == "ssneb" and outcome.barrier_quantity == "enthalpy"
    # This saddle is mostly a change of cell. At fixed cell the well curves upward along q, since
    # K alpha² = 2.88 outweighs the double well's curvature of -1, so the fixed-cell Hessian finds
    # no mode and the gate records no barrier. The band itself still holds the enthalpy barrier.
    assert outcome.status == "no_saddle" and outcome.barrier is None
    barrier = max(outcome.enthalpies) - outcome.enthalpies[0]
    # Stationary points satisfy dH/dq = 4q(q² - 1/4) + p*alpha = 0.
    roots = np.sort(np.roots([4, 0, -1, pressure_eV_A3 * VolumeDoubleWell.coupling]))
    expected_volumes = (
        VolumeDoubleWell.reference_volume
        + VolumeDoubleWell.coupling * roots
        - pressure_eV_A3 / VolumeDoubleWell.stiffness
    )
    expected_enthalpies = (
        (roots * roots - 0.25) ** 2
        + pressure_eV_A3 * (VolumeDoubleWell.reference_volume + VolumeDoubleWell.coupling * roots)
        - pressure_eV_A3**2 / (2 * VolumeDoubleWell.stiffness)
    )
    assert barrier == pytest.approx(expected_enthalpies[1] - expected_enthalpies[0], abs=2e-4)
    saddle = outcome.frequency_validation.transition_state_index
    assert saddle == 1 + int(np.argmax(outcome.enthalpies[1:-1]))
    np.testing.assert_allclose(
        np.asarray(outcome.volumes)[[0, saddle, -1]], expected_volumes, atol=0.03
    )
    np.testing.assert_allclose(
        outcome.enthalpies,
        np.asarray(outcome.energies) + pressure_eV_A3 * np.asarray(outcome.volumes),
    )
    assert np.ptp(outcome.volumes) > 10
    for image in outcome.images:
        np.testing.assert_allclose(image.get_scaled_positions(wrap=False)[2], [0.7, 0.7, 0.7])


def test_cell_and_atomic_forces_are_enthalpy_derivatives_in_a_sheared_cell():
    atoms = bulk("Ar", "fcc", a=5.2, cubic=True)
    reference = atoms.cell.copy()
    atoms.set_cell([[5.0, 0, 0], [0.5, 5.3, 0], [0.15, 0.2, 4.9]], scale_atoms=True)
    atoms.positions[0] += [0.1, -0.08, 0.03]
    atoms.set_constraint(FixAtoms(indices=[3]))
    atoms.calc = LennardJones(sigma=3.4, epsilon=0.01, smooth=True)
    filtered = cell_filter(atoms, 0.4, reference)
    positions = filtered.get_positions()
    forces = filtered.get_forces()
    delta = 1e-5
    coordinates = [(i, j) for i in range(3) for j in range(3)]
    coordinates += [(len(atoms) + i, j) for i in range(3) for j in range(i, 3)]
    for index in coordinates:
        plus, minus = positions.copy(), positions.copy()
        plus[index] += delta
        minus[index] -= delta
        filtered.set_positions(plus)
        eplus = filtered.get_potential_energy(force_consistent=False)
        filtered.set_positions(minus)
        eminus = filtered.get_potential_energy(force_consistent=False)
        assert forces[index] == pytest.approx(-(eplus - eminus) / (2 * delta), abs=1e-8)
    filtered.set_positions(positions)
    np.testing.assert_allclose(filtered.get_forces()[3], 0)


class VariableCellSaddle(Calculator):
    """Atoms 0..5 move together in fractional x; far spectators 6..11 sit on soft ridges."""

    implemented_properties: ClassVar[list[str]] = ["energy", "forces", "stress"]

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        scaled = self.atoms.get_scaled_positions(wrap=False)
        cell = np.asarray(self.atoms.cell)
        inv_cell = np.linalg.inv(cell)
        energy = 0.0
        forces = np.zeros((len(self.atoms), 3))
        # Atoms 0..5 move along x through a shared reaction coordinate centered at s_x = 0.15.
        q = 20.0 * (scaled[0, 0] - 0.15)
        energy += (q * q - 1.0) ** 2
        d_dq = 4.0 * q * (q * q - 1.0)
        forces[0] += -d_dq * 20.0 * inv_cell[:, 0]
        # Keep atoms 1..5 harmonically coupled to atom 0's x coordinate so all 6 move together.
        for index in range(1, 6):
            target = np.array([scaled[0, 0], 0.15 + 0.05 * index, 0.15])
            offset = (scaled[index] - target) @ cell
            energy += 2.0 * float(offset @ offset)
            force = -4.0 * offset
            forces[index] += force
            forces[0, 0] -= force[0]
        # Atoms 6..11 are stationary spectators near the far corner with negative curvature if
        # mistakenly included in the active Hessian set.
        for index in range(6, len(self.atoms)):
            anchor = np.array([0.85, 0.80 + 0.02 * (index - 6), 0.90])
            diff = (scaled[index] - anchor) @ cell
            diff -= np.rint(scaled[index] - anchor) @ cell
            energy += -0.5 * float(diff @ diff)
            forces[index] += diff
        self.results = {"energy": float(energy), "forces": forces, "stress": np.zeros(6)}


def test_variable_cell_saddle_hessian_ignores_uniform_cell_strain_on_spectators() -> None:
    # A 2% cell expansion across before/saddle/after shifts far spectators by ~0.7 A in Cartesian
    # coordinates even though their fractional coordinates do not move at all.
    def make_image(cell_length: float, q: float, *, wrap_spectator: bool = False) -> Atoms:
        scaled = [
            [0.15 + q / 20.0, 0.15, 0.15],
            *[[0.15 + q / 20.0, 0.15 + 0.05 * i, 0.15] for i in range(1, 6)],
            *[[0.85, 0.80 + 0.02 * i, 0.90] for i in range(6)],
        ]
        if wrap_spectator:
            scaled[6][0] -= 1.0
        atoms = Atoms("He12", cell=[cell_length] * 3, pbc=True)
        atoms.set_scaled_positions(scaled)
        atoms.set_array("atom_id", np.arange(12))
        return atoms

    before = make_image(19.6, -1.0)
    saddle = make_image(20.0, 0.0)
    after = make_image(20.4, 1.0, wrap_spectator=True)
    # Only the 6 reacting atoms move internally; the 6 spectators have zero fractional motion.
    outcome = check_saddle(
        [before, saddle, after],
        VariableCellSaddle(),
        detector_config=BondDetectorConfig(pair_thresholds={"He-He": (0.2, 0.3)}),
        pressure_GPa=0.0,
        config=PathwayConfig(relax_fmax=0.01, relax_steps=200),
    )

    validation = outcome.frequency_validation
    assert outcome.status == "saddle_validated", outcome.message
    assert validation is not None
    assert validation.active_atom_ids == (0, 1, 2, 3, 4, 5)
    assert validation.status == "one_imaginary_mode", validation.message
    assert validation.tangent_overlap is not None and validation.tangent_overlap > 0.99


def test_prepare_frames_unwraps_variable_cell_steps_sequentially() -> None:
    cells = [
        [[10.0, 0.0, 0.0], [2.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
        [[10.3, 0.0, 0.0], [2.1, 10.3, 0.0], [0.0, 0.0, 10.3]],
        [[10.6, 0.0, 0.0], [2.2, 10.6, 0.0], [0.0, 0.0, 10.6]],
    ]
    # Atom 0 moves +0.35 per step (+0.70 total, wrapped to 0.10 in frame 2).
    # Aligning frame 2 to frame 0 would wrap it to -0.30 instead of +0.70.
    raw = {}
    for number, (cell, sx) in enumerate(zip(cells, (0.40, 0.75, 0.10), strict=True)):
        atoms = Atoms("He2", cell=cell, pbc=True)
        atoms.set_scaled_positions([[sx, 0.2, 0.2], [0.85, 0.85, 0.85]])
        atoms.set_array("atom_id", np.arange(2))
        raw[number] = atoms

    prepared = _prepare_frames(raw, PathwayConfig(), variable_cell=True)

    s0 = prepared[0].get_scaled_positions(wrap=False)
    s1 = prepared[1].get_scaled_positions(wrap=False)
    s2 = prepared[2].get_scaled_positions(wrap=False)
    np.testing.assert_allclose(s1[0] - s0[0], [0.35, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(s2[0] - s1[0], [0.35, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(s2[1] - s0[1], [0.0, 0.0, 0.0], atol=1e-12)


def test_ssneb_realigns_product_across_periodic_boundary_after_relaxation() -> None:
    # Reactant starts at s_x = 0.08 (relaxes to 0.0515) and product starts at s_x = 0.52 (0.44
    # apart, so initial alignment stays forward). During relaxation the product settles at
    # s_x = 0.6485 (+0.597 from reactant), so post-relaxation periodic alignment wraps it to
    # -0.3515 (-0.403 apart) across the lower 0.49 eV barrier instead of the 1.69 eV long path.
    class PeriodicDrift(Calculator):
        implemented_properties: ClassVar[list[str]] = ["energy", "forces", "stress"]

        def calculate(
            self, atoms=None, properties=("energy", "forces"), system_changes=all_changes
        ):
            super().calculate(atoms, properties, system_changes)
            scaled = self.atoms.get_scaled_positions(wrap=False)
            cell = np.asarray(self.atoms.cell)
            inv_cell = np.linalg.inv(cell)
            s = (scaled[1, 0] - scaled[0, 0]) % 1.0
            angle = 2.0 * np.pi * (s - 0.10)
            energy = 0.5 * (1.0 - np.cos(2.0 * angle)) + 0.6 * np.sin(angle)
            d_ds = 2.0 * np.pi * (np.sin(2.0 * angle) + 0.6 * np.cos(angle))
            forces = np.zeros((len(self.atoms), 3))
            forces[1] = -d_ds * inv_cell[:, 0]
            forces[0] = -forces[1]
            for axis in (1, 2):
                dy = (scaled[1, axis] - scaled[0, axis]) * cell[axis, axis]
                energy += dy * dy
                forces[1, axis] -= 2.0 * dy
                forces[0, axis] += 2.0 * dy
            dv = self.atoms.get_volume() - 1000.0
            energy += 1e-4 * dv * dv
            self.results = {
                "energy": float(energy),
                "forces": forces,
                "stress": np.diag([2e-4 * dv] * 3),
            }

    reactant = Atoms("He2", cell=[10, 10, 10], pbc=True)
    reactant.set_scaled_positions([[0.0, 0.5, 0.5], [0.08, 0.5, 0.5]])
    reactant.set_array("atom_id", np.arange(2))
    product = reactant.copy()
    product.set_scaled_positions([[0.0, 0.5, 0.5], [0.52, 0.5, 0.5]])
    candidate = ReactionCandidate(
        reactant=reactant,
        product=product,
        atom_ids=(0, 1),
        reactant_bonds=frozenset({(0, 1)}),
        product_bonds=frozenset(),
        reactant_frame=0,
        product_frame=1,
        observed_frame=2,
        resolved=True,
    )

    @contextmanager
    def provider(_stage: str):
        yield PeriodicDrift()

    outcome = refine_pathway(
        candidate,
        calculator_provider=provider,
        pressure_GPa=0.0,
        detector_config=BondDetectorConfig(pair_thresholds={"He-He": (1.0, 1.5)}),
        config=PathwayConfig(relax_fmax=0.01, images=7, neb_fmax=0.02),
    )

    assert outcome.status == "saddle_validated", outcome.message
    assert outcome.barrier == pytest.approx(0.49, abs=0.02)
    s_first = outcome.images[0].get_scaled_positions(wrap=False)
    s_last = outcome.images[-1].get_scaled_positions(wrap=False)
    assert s_last[1, 0] < s_first[1, 0]
    assert np.max(np.abs(s_last - s_first)) < 0.5
