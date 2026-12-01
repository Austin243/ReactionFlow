"""Generic exact MD adapter for deterministic, stateless ASE calculators."""

from __future__ import annotations

import platform
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from copy import deepcopy
from importlib import import_module
from importlib.metadata import PackageNotFoundError, packages_distributions, version
from pathlib import Path
from typing import Any

import ase
import numpy as np
from ase import Atoms, units
from ase.calculators.calculator import Calculator
from ase.md.langevinbaoab import LangevinBAOAB
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from .._durable import file_digest
from ..ase_npt import restore_langevin_baoab, snapshot_langevin_baoab
from ..campaign import TrajectorySpec, _reject_unknown
from ..restart import ComponentState, ExactRestartSnapshot

_ALLOWED_OPTIONS = {
    "calculator_factory",
    "calculator_kwargs",
    "model_files",
    "packages",
    "torch_device",
}
_ALLOWED_CONDITIONS = {
    "barostat_mass",
    "barostat_tau_fs",
    "disable_cell_langevin",
    "hydrostatic",
    "thermostat_tau_fs",
    "zero_total_momentum",
}


def _positive_float(value: object, name: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a positive number")
    result = float(value)
    if not np.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return result


def _optional_positive_float(value: object, name: str) -> float | None:
    return None if value is None else _positive_float(value, name)


def _bool_option(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a boolean")
    return value


# Calculator fields that describe the software and hardware rather than the potential. A restore
# continues when only these differ, and the run records the change; any other difference refuses.
ENVIRONMENT_FIELDS = frozenset(
    {
        "package_versions",
        "python_version",
        "ase_version",
        "numpy_version",
        "factory_source",
        "factory_source_sha256",
        "adapter_source_sha256",
        "torch_adapter_source_sha256",
        "ase_runtime_source_sha256",
        "integrator_source_sha256",
        "torch_version",
        "num_threads",
        "num_interop_threads",
        "cublas_workspace_config",
        "platform",
        "cuda_version",
        "device_name",
        "compute_capability",
    }
)


def _model_file_digests(value: object) -> object:
    """Compare recorded model files by content hash so path relocation alone does not refuse."""

    if not isinstance(value, Mapping):
        return value
    if not value:
        return {}
    if all(
        isinstance(entry, Mapping) and set(entry.keys()) == {"path", "sha256"}
        for entry in value.values()
    ):
        return {role: entry["sha256"] for role, entry in value.items()}
    if all(isinstance(entry, str) for entry in value.values()):
        return Counter(value.values())
    return value


def _differences(recorded: ComponentState, current: ComponentState) -> str:
    """Name each calculator field that differs, as checkpoint value -> installed value."""

    changed = [
        f"{key} {recorded.metadata.get(key)!r} -> {current.metadata.get(key)!r}"
        for key in sorted(recorded.metadata.keys() | current.metadata.keys())
        if recorded.metadata.get(key) != current.metadata.get(key)
    ]
    return "; ".join(changed) or f"component {recorded.kind!r} -> {current.kind!r}"


def _same_potential(recorded: ComponentState, current: ComponentState) -> bool:
    """Whether two calculator states differ, if at all, only in their environment fields."""

    if (recorded.kind, recorded.version, recorded.exact) != (
        current.kind,
        current.version,
        current.exact,
    ):
        return False
    keys = (recorded.metadata.keys() | current.metadata.keys()) - ENVIRONMENT_FIELDS
    for key in keys:
        before, after = recorded.metadata.get(key), current.metadata.get(key)
        if key == "model_files":
            before, after = _model_file_digests(before), _model_file_digests(after)
        if before != after:
            return False
    return True


def _string_sequence(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError(f"{name} must be an array of strings")
    result = tuple(value)
    if any(not isinstance(item, str) or not item for item in result):
        raise TypeError(f"{name} must be an array of non-empty strings")
    return result


class _ASERuntime:
    def __init__(self, dynamics: LangevinBAOAB, calculator_state: ComponentState) -> None:
        self._dynamics = dynamics
        self._calculator_state = calculator_state

    @property
    def atoms(self) -> Atoms:
        return self._dynamics.atoms

    @property
    def nsteps(self) -> int:
        return int(self._dynamics.nsteps)

    def run(self, steps: int) -> None:
        self._dynamics.run(steps)

    def snapshot(self) -> ExactRestartSnapshot:
        return ExactRestartSnapshot(
            atoms=self.atoms,
            dynamics=snapshot_langevin_baoab(self._dynamics),
            calculator=self._calculator_state,
        )


class ASELangevinBAOABAdapter:
    """Shared exact NVT/NPT runtime for adapters that lease ASE calculators."""

    def __init__(self, *, trajectory: TrajectorySpec) -> None:
        _reject_unknown(trajectory.conditions, _ALLOWED_CONDITIONS, "ASE trajectory conditions")
        self.trajectory = trajectory

    def _lease(self) -> AbstractContextManager[tuple[Calculator, ComponentState]]:
        raise NotImplementedError

    def external_field(self, atoms: Atoms) -> np.ndarray:
        """The laboratory-frame electric field the model sees, in V/Å."""

        return np.zeros(3)

    def _dynamics(self, atoms: Atoms, calculator: Calculator) -> LangevinBAOAB:
        conditions = self.trajectory.conditions
        hydrostatic = _bool_option(conditions.get("hydrostatic", True), "hydrostatic")
        zero_total_momentum = _bool_option(
            conditions.get("zero_total_momentum", True), "zero_total_momentum"
        )
        disable_cell_langevin = _bool_option(
            conditions.get("disable_cell_langevin", False), "disable_cell_langevin"
        )
        if self.trajectory.pressure_GPa is not None and self.external_field(atoms).any():
            # SSNEB rotates each endpoint cell into lower-triangular form but cannot rotate the
            # field with it, so the cell must start in that form and keep its shape.
            _, rotation = atoms.cell.standard_form()
            if not hydrostatic or not np.allclose(rotation, np.eye(3)):
                raise ValueError(
                    "an external field under pressure needs hydrostatic NPT and a "
                    "lower-triangular cell; rotate the structure and field together first"
                )
        rng = np.random.default_rng(self.trajectory.seed)
        atoms.calc = calculator
        if "momenta" not in atoms.arrays:
            MaxwellBoltzmannDistribution(
                atoms, temperature_K=self.trajectory.temperature_K, rng=rng
            )
            if zero_total_momentum:
                Stationary(atoms, preserve_temperature=True)
        pressure = self.trajectory.pressure_GPa
        return LangevinBAOAB(
            atoms,
            timestep=self.trajectory.timestep_fs * units.fs,
            temperature_K=self.trajectory.temperature_K,
            externalstress=None if pressure is None else -pressure * units.GPa,
            hydrostatic=hydrostatic,
            T_tau=_positive_float(conditions.get("thermostat_tau_fs", 100.0), "thermostat_tau_fs")
            * units.fs,
            P_tau=(
                None
                if pressure is None
                else _positive_float(conditions.get("barostat_tau_fs", 1000.0), "barostat_tau_fs")
                * units.fs
            ),
            P_mass=_optional_positive_float(conditions.get("barostat_mass"), "barostat_mass"),
            disable_cell_langevin=disable_cell_langevin,
            rng=rng,
            logfile=None,
        )

    @contextmanager
    def start(self, atoms: Atoms) -> Iterator[_ASERuntime]:
        with self._lease() as (calculator, state):
            try:
                dynamics = self._dynamics(atoms, calculator)
                yield _ASERuntime(dynamics, state)
            finally:
                atoms.calc = None

    @contextmanager
    def restore(self, snapshot: ExactRestartSnapshot) -> Iterator[_ASERuntime]:
        with self._lease() as (calculator, state):
            if not _same_potential(snapshot.calculator, state):
                raise ValueError(
                    "calculator differs from the checkpoint: "
                    + _differences(snapshot.calculator, state)
                )
            atoms = snapshot.atoms.copy()
            atoms.info = deepcopy(snapshot.atoms.info)
            try:
                dynamics = restore_langevin_baoab(atoms, calculator, snapshot.dynamics)
                yield _ASERuntime(dynamics, state)
            finally:
                atoms.calc = None

    @contextmanager
    def calculator(self, _stage: str) -> Iterator[Calculator]:
        with self._lease() as (calculator, _state):
            yield calculator


class ASECalculatorAdapter(ASELangevinBAOABAdapter):
    """Load one deterministic ASE calculator from a campaign configuration."""

    def __init__(self, *, trajectory: TrajectorySpec, options: Mapping[str, Any]) -> None:
        _reject_unknown(options, _ALLOWED_OPTIONS, "ASE calculator adapter options")
        factory = options.get("calculator_factory")
        if not isinstance(factory, str) or factory.count(":") != 1 or not all(factory.split(":")):
            raise ValueError("calculator_factory must be 'module:callable'")
        kwargs = options.get("calculator_kwargs", {})
        if not isinstance(kwargs, Mapping) or any(not isinstance(key, str) for key in kwargs):
            raise TypeError("calculator_kwargs must be an object with string keys")
        super().__init__(trajectory=trajectory)
        self.calculator_factory = factory
        self.calculator_kwargs = deepcopy(dict(kwargs))
        files = _string_sequence(options.get("model_files", []), "model_files")
        self.model_files = tuple(Path(item).expanduser().resolve() for item in files)
        self.packages = _string_sequence(options.get("packages", []), "packages")
        self.torch_device = options.get("torch_device")
        if self.torch_device not in {None, "cpu", "cuda"}:
            raise ValueError("torch_device must be 'cpu' or 'cuda'")
        self._model_hashes: dict[str, str] | None = None
        self._contract: ComponentState | None = None

    def _model_file_hashes(self) -> dict[str, str]:
        # Rehash before every new calculator: replacing a file mid-run must not let MD and
        # refinement use different potentials under one recorded identity.
        hashes: dict[str, str] = {}
        for path in self.model_files:
            if not path.is_file():
                raise FileNotFoundError(f"MLIP model file is missing: {path}")
            hashes[str(path)] = file_digest(path)
        if self._model_hashes is not None and hashes != self._model_hashes:
            raise ValueError("model files changed during the run")
        self._model_hashes = hashes
        return hashes

    def _package_versions(self, module_name: str) -> dict[str, str]:
        names = set(self.packages)
        names.update(packages_distributions().get(module_name.partition(".")[0], ()))
        versions: dict[str, str] = {}
        for name in sorted(names):
            try:
                versions[name] = version(name)
            except PackageNotFoundError as error:
                raise RuntimeError(
                    f"required provenance package is not installed: {name}"
                ) from error
        return versions

    def _calculator_state(
        self,
        module: Any,
        calculator: Calculator,
        hashes: Mapping[str, str],
        torch_environment: Mapping[str, object],
    ) -> ComponentState:
        calculator_type = f"{type(calculator).__module__}:{type(calculator).__qualname__}"
        if (
            self._contract is not None
            and self._contract.metadata["calculator_type"] != calculator_type
        ):
            raise TypeError("ASE calculator factory returned a different calculator type")
        module_file = getattr(module, "__file__", None)
        source_path = None if module_file is None else Path(module_file).resolve()
        source_sha256 = (
            None if source_path is None or not source_path.is_file() else file_digest(source_path)
        )
        state = ComponentState(
            kind="reactionflow.ase-calculator",
            metadata={
                "factory": self.calculator_factory,
                "calculator_type": calculator_type,
                "calculator_kwargs": deepcopy(self.calculator_kwargs),
                "model_files": dict(hashes),
                "package_versions": self._package_versions(module.__name__),
                "factory_source": None if source_path is None else str(source_path),
                "factory_source_sha256": source_sha256,
                "python_version": platform.python_version(),
                "ase_version": ase.__version__,
                "numpy_version": np.__version__,
                **torch_environment,
            },
        )
        if self._contract is not None and state != self._contract:
            raise ValueError("model or inference environment changed during the run")
        self._contract = state
        return state

    @contextmanager
    def _lease(self) -> Iterator[tuple[Calculator, ComponentState]]:
        hashes = self._model_file_hashes()
        module_name, factory_name = self.calculator_factory.split(":", 1)
        module = import_module(module_name)
        factory = getattr(module, factory_name, None)
        if not callable(factory):
            raise TypeError(f"ASE calculator factory {self.calculator_factory!r} is not callable")
        torch = None
        kwargs = deepcopy(self.calculator_kwargs)
        if self.torch_device is None:
            calculator = factory(**kwargs)
        else:
            from ._torch import _load_torch, _preserve_rng, _torch_environment

            torch = _load_torch(self.torch_device)
            with _preserve_rng(torch):
                calculator = factory(**kwargs)
        try:
            if not isinstance(calculator, Calculator):
                raise TypeError(
                    f"ASE calculator factory {self.calculator_factory!r} returned "
                    f"{type(calculator).__name__}, not an ASE Calculator"
                )
            torch_environment: Mapping[str, object] = (
                {} if torch is None else _torch_environment(torch, self.torch_device)
            )
            if any(
                not path.is_file() or file_digest(path) != hashes[str(path)]
                for path in self.model_files
            ):
                raise ValueError("model files changed while the calculator was being constructed")
            state = self._calculator_state(module, calculator, hashes, torch_environment)
            yield calculator, state
        finally:
            close = getattr(calculator, "close", None)
            if callable(close):
                close()


def create_adapter(
    *, trajectory: TrajectorySpec, options: Mapping[str, Any]
) -> ASECalculatorAdapter:
    """Campaign factory for a configured deterministic ASE calculator."""

    return ASECalculatorAdapter(trajectory=trajectory, options=options)


__all__ = ["ASECalculatorAdapter", "ASELangevinBAOABAdapter", "create_adapter"]
