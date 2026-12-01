"""Adaptive kinetic Monte Carlo over EON process searches, committed after each search and step.

States, processes, searches, and steps are immutable records. `search-state.json` holds the
progress that changes: the current state, the clock, and each state's search counters.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.io.jsonio import encode

from .._durable import ensure_directory, file_digest, publish, sync_directory
from ..detection import BondDetectorConfig, canonical_copy
from .akmc import AKMCConfig, basin_escape, confidence, in_window, kmc_step_from_weights, rate
from .eon import NOT_CONNECTED, ProcessResult, _detector_contract, validate_start
from .labels import bond_changes, reversed_changes
from .records import SearchStore

# Distinct reasons for a failed search that `run` prints, so that a model failing in a new way each
# time cannot flood a job's log. `status` counts them all.
_PRINTED_REASONS = 10


def _save_state(root: Path, state: dict[str, Any]) -> None:
    temporary = root / ".search-state.json.tmp"
    temporary.write_text(json.dumps(state, indent=2, sort_keys=True, allow_nan=False) + "\n")
    publish(temporary, root / "search-state.json")


def read_search_state(root: str | Path) -> dict[str, Any]:
    """Read progress without loading a calculator or changing the run."""

    state = json.loads((Path(root) / "search-state.json").read_text())
    if state.get("schema_version") != 1:
        raise ValueError("unsupported exploration state version")
    return state


def _bind_contract(root: Path, expected: dict[str, Any]) -> None:
    """Bind the model and settings before even the initial minimum can be published."""

    path = root / "search-contract.json"
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError("exploration structure, settings, model, or code changed")
        sync_directory(root)
        return
    if (root / "search-state.json").exists() or any(
        (root / kind).is_dir() and any((root / kind).iterdir())
        for kind in ("states", "processes", "attempts", "steps")
    ):
        raise ValueError("existing exploration records have no bound model contract")
    temporary = root / ".search-contract.json.tmp"
    temporary.write_text(json.dumps(expected, indent=2, sort_keys=True, allow_nan=False) + "\n")
    publish(temporary, path)


def _find_state_id(store: SearchStore, backend: Any, atoms: Atoms, energy: float) -> str | None:
    """Return the known state ID these atoms match, or None."""

    for identifier in store.ids("states"):
        known = store.read("states", identifier)
        if backend.same(known.structures["atoms"], known.data["energy_eV"], atoms, energy):
            return identifier
    return None


def _state_id(store: SearchStore, backend: Any, atoms: Atoms, energy: float) -> str:
    """Return the known state these atoms are in, or record a new one."""

    existing = _find_state_id(store, backend, atoms, energy)
    if existing is not None:
        return existing
    identifier = f"state-{len(store.ids('states')):06d}"
    store.write("states", identifier, {"energy_eV": energy}, structures={"atoms": atoms})
    return identifier


def _processes(store: SearchStore, identifiers: list[str]) -> list[dict[str, Any]]:
    return [{**store.read("processes", pid).data, "id": pid} for pid in identifiers]


def is_internal(process: dict[str, Any]) -> bool:
    """A process that forms and breaks no bond stays inside its chemical basin."""

    return not process["bonds"]["formed"] and not process["bonds"]["broken"]


def kept_processes(processes: list[dict[str, Any]], config: AKMCConfig) -> list[dict[str, Any]]:
    """Processes in the rate table, inside the thermal window above the lowest barrier. With
    basins, the window compares chemical exits only, so a fast conformational change does not push
    the chemistry out of the window."""

    if config.basins == "none":
        internal, compared = [], processes
    else:
        internal = [p for p in processes if is_internal(p)]
        compared = [p for p in processes if not is_internal(p)]
    lowest = min((p["barrier_eV"] for p in compared), default=0.0)
    return internal + [p for p in compared if in_window(p["barrier_eV"], lowest, config)]


def _repeat(store: SearchStore, backend: Any, known: list[dict], saddle: Atoms, energy: float):
    for process in known:
        stored = store.read("processes", process["id"])
        if backend.same(stored.structures["saddle"], process["saddle_energy_eV"], saddle, energy):
            return process
    return None


def _basin_component(store: SearchStore, state: dict[str, Any], start_id: str) -> set[str]:
    """Every known state reachable from `start_id` through bond-preserving processes."""

    seen, queue = {start_id}, [start_id]
    while queue:
        name = queue.pop()
        counters = state["states"].get(name)
        if counters is None:
            continue
        for process in _processes(store, counters["processes"]):
            product = process["product"]
            if is_internal(process) and product in state["states"] and product not in seen:
                seen.add(product)
                queue.append(product)
    return seen


def _reverse(
    store: SearchStore,
    backend: Any,
    state: dict[str, Any],
    forward_id: str,
    forward,
    config: AKMCConfig,
) -> tuple[str | None, bool]:
    """Give the product state the same saddle in reverse, unless it already knows it.

    Returns ``(reverse_id, in_window)``, where ``in_window`` says whether the reverse exit enters
    the product state's kept rate table and should therefore reset its confidence.
    """

    reverse_id = f"{forward_id}r"
    data, structures = forward.data, forward.structures
    product = state["states"].get(data["product"], {"processes": []})
    known = _processes(store, product["processes"])
    if reverse_id in store.ids("processes"):
        existing = {**store.read("processes", reverse_id).data, "id": reverse_id}
        kept = kept_processes([*known, existing], config)
        return reverse_id, any(process["id"] == reverse_id for process in kept)
    if _repeat(store, backend, known, structures["saddle"], data["saddle_energy_eV"]):
        return None, False
    reactant = store.read("states", data["state"])
    process = {
        "state": data["product"],
        "product": data["state"],
        "barrier_eV": data["saddle_energy_eV"] - data["product_energy_eV"],
        "saddle_energy_eV": data["saddle_energy_eV"],
        "product_energy_eV": reactant.data["energy_eV"],
        "prefactor_s": data["reverse_prefactor_s"],
        "reverse_prefactor_s": data["prefactor_s"],
        "bonds": reversed_changes(data["bonds"]),
        "source": f"reverse of {forward_id}",
    }
    keep = {"saddle": structures["saddle"], "product": reactant.structures["atoms"]}
    store.write("processes", reverse_id, process, structures=keep)
    kept = kept_processes([*known, {**process, "id": reverse_id}], config)
    return reverse_id, any(item["id"] == reverse_id for item in kept)


def _not_connected_sides(
    result: ProcessResult, start: Atoms, detector: BondDetectorConfig
) -> tuple[Atoms, float, Atoms, float] | None:
    """A search EON rejects because neither minimum matches the start still leaves the start's
    chemical basin when one minimum keeps the start's bonds and the other changes them: on its way
    to the saddle the start settled into another conformer. Return the kept minimum and its energy
    alongside the changed minimum and its energy."""

    if result.metadata.get("termination_reason") != NOT_CONNECTED:
        return None
    kept, changed = [], []
    for minimum, value in result.minima:
        internal = is_internal({"bonds": bond_changes(start, minimum, detector)})
        (kept if internal else changed).append((minimum, value))
    if len(kept) != 1 or len(changed) != 1:
        return None
    (side, side_energy), (product, product_energy) = kept[0], changed[0]
    return side, side_energy, product, product_energy


def _in_search_window(
    barrier: float, bonds: dict[str, Any], known: list[dict[str, Any]], config: AKMCConfig
) -> bool:
    if config.basins == "none":
        return in_window(barrier, min([barrier, *(p["barrier_eV"] for p in known)]), config)
    lowest = min([barrier, *(p["barrier_eV"] for p in known if not is_internal(p))])
    return is_internal({"bonds": bonds}) or in_window(barrier, lowest, config)


def _attempt(
    store: SearchStore,
    state: dict[str, Any],
    active: dict[str, Any],
    backend: Any,
    config,
    detector: BondDetectorConfig,
) -> tuple[dict[str, Any], dict[str, Atoms]]:
    """Run one search and classify it; return the attempt record and the structures it keeps."""

    origin_id = active["state"]
    forward_id = active["id"].replace("attempt-", "process-", 1)
    if forward_id in store.ids("processes"):
        # The search finished and its process was published before an interruption.
        forward = store.read("processes", forward_id)
        reverse, reverse_in_window = _reverse(store, backend, state, forward_id, forward, config)
        search = forward.data["search"]
        return (
            {
                **search,
                "status": "new",
                "process": forward_id,
                "reverse": reverse,
                "reverse_in_window": reverse_in_window,
            },
            {},
        )
    origin = store.read("states", origin_id)
    energy = origin.data["energy_eV"]
    result = backend.search(origin.structures["atoms"].copy(), seed=active["seed"])
    data = {**active, "backend": result.metadata, "message": result.message}
    if result.status == "no_push":
        return {**data, "status": "no_push"}, {}
    owner_id, reference, extra = origin_id, energy, {}
    known = _processes(store, state["states"][origin_id]["processes"])
    if config.basins == "bonds" and result.status != "good" and result.minima:
        sides = _not_connected_sides(result, origin.structures["atoms"], detector)
        if sides is not None:
            start_side, side_energy, product, product_energy = sides
            matched_side = _find_state_id(store, backend, start_side, side_energy)
            in_basin = matched_side is not None and matched_side in _basin_component(
                store, state, origin_id
            )
            if in_basin:
                assert matched_side is not None
                owner_id = matched_side
                reference = side_energy
                known = _processes(store, state["states"][owner_id]["processes"])
            else:
                # A better conformer must not make the barrier look lower than it is.
                reference = min(energy, side_energy)
                extra = {"start_side": start_side}
            barrier = result.saddle_energy - reference
            bonds = bond_changes(origin.structures["atoms"], product, detector)
            if not _in_search_window(barrier, bonds, known, config):
                return {**data, "barrier_eV": barrier, "status": "outside_window"}, {}
            repeated = _repeat(store, backend, known, result.saddle, result.saddle_energy)
            if repeated is not None:
                relevant = repeated in kept_processes(known, config)
                return (
                    {
                        **data,
                        "barrier_eV": barrier,
                        "status": "repeat",
                        "process": repeated["id"],
                        "relevant": relevant,
                    },
                    {},
                )
            prefactors = backend.prefactors(start_side, result.saddle, product)
            if prefactors is not None:
                result = replace(
                    result,
                    status="good",
                    product=product,
                    product_energy=product_energy,
                    prefactor=prefactors[0],
                    reverse_prefactor=prefactors[1],
                )
                data["start_side_energy_eV"] = side_energy
                if owner_id != origin_id:
                    data["process_state"] = owner_id
    if result.status != "good":
        if not result.minima:
            return {**data, "status": "failed"}, {}
        # EON rejected the search after its saddle converged, most often because neither minimum
        # matches the start. Keep what it reached, and the bonds each minimum forms and breaks.
        data["barrier_eV"] = result.saddle_energy - energy
        data["minima"] = [
            {
                "energy_eV": value,
                "bonds": bond_changes(origin.structures["atoms"], minimum, detector),
            }
            for minimum, value in result.minima
        ]
        structures = {"saddle": result.saddle}
        for number, (minimum, _) in enumerate(result.minima, 1):
            structures[f"minimum_{number}"] = minimum
        return {**data, "status": "failed"}, structures
    barrier = result.saddle_energy - reference
    data["barrier_eV"] = barrier
    bonds = bond_changes(origin.structures["atoms"], result.product, detector)
    if not _in_search_window(barrier, bonds, known, config):
        return {**data, "status": "outside_window"}, {}
    repeated = _repeat(store, backend, known, result.saddle, result.saddle_energy)
    if repeated is not None:
        relevant = repeated in kept_processes(known, config)
        return {**data, "status": "repeat", "process": repeated["id"], "relevant": relevant}, {}
    data["product"] = _state_id(store, backend, result.product, result.product_energy)
    if data["product"] == owner_id:
        # Equivalent atoms exchanged places: no state change, so no part of the kinetics.
        return {**data, "status": "same_state"}, {}
    data["status"] = "new"
    process = {
        "state": owner_id,
        "product": data["product"],
        "barrier_eV": barrier,
        "saddle_energy_eV": result.saddle_energy,
        "product_energy_eV": result.product_energy,
        "prefactor_s": result.prefactor,
        "reverse_prefactor_s": result.reverse_prefactor,
        "bonds": bonds,
        "source": active["id"],
        "search": data,
    }
    keep = {"saddle": result.saddle, "product": result.product, **extra}
    store.write("processes", forward_id, process, structures=keep)
    reverse, reverse_in_window = _reverse(
        store, backend, state, forward_id, store.read("processes", forward_id), config
    )
    return (
        {
            **data,
            "process": forward_id,
            "reverse": reverse,
            "reverse_in_window": reverse_in_window,
        },
        {},
    )


def _new_counters() -> dict[str, Any]:
    return {"searches": 0, "repeats": 0, "processes": []}


def _commit_attempt(state: dict[str, Any], result: dict[str, Any]) -> None:
    counters = state["states"][result["state"]]
    counters["searches"] += 1
    if result["status"] == "new":
        owner = state["states"].setdefault(
            result.get("process_state", result["state"]), _new_counters()
        )
        owner["processes"].append(result["process"])
        owner["repeats"] = 0
        counters["repeats"] = 0
        product = state["states"].setdefault(result["product"], _new_counters())
        if result["reverse"]:
            # A new exit from the product counts against its confidence only when inside its window.
            product["processes"].append(result["reverse"])
            if result.get("reverse_in_window", True):
                product["repeats"] = 0
    elif result["status"] == "repeat" and result["relevant"]:
        counters["repeats"] += 1
    state["attempts"] += 1
    state["active"] = None


def _redundant_joined_exits(
    store: SearchStore, backend: Any, kept: dict[str, list[dict[str, Any]]], basin: set[str]
) -> set[str]:
    """Process IDs of joined exits whose saddle is already represented in the basin."""

    direct: list[tuple[Atoms, float]] = []
    joined: list[tuple[str, Atoms, float]] = []
    for name in sorted(basin):
        for process in kept[name]:
            if is_internal(process) and process["product"] in basin:
                continue
            stored = store.read("processes", process["id"])
            saddle = stored.structures["saddle"]
            energy = process["saddle_energy_eV"]
            if "start_side" in stored.structures:
                joined.append((process["id"], saddle, energy))
            else:
                direct.append((saddle, energy))
    if not joined:
        return set()
    drop: set[str] = set()
    seen = list(direct)
    for pid, saddle, energy in joined:
        if any(backend.same(other, other_energy, saddle, energy) for other, other_energy in seen):
            drop.add(pid)
        else:
            seen.append((saddle, energy))
    return drop


def _basin_exit(
    store: SearchStore, state: dict[str, Any], backend: Any, config: AKMCConfig
) -> tuple[dict[str, Any], float, dict[str, Any]] | str:
    """Pick the exit from the explored part of the current chemical basin, its time, and what the
    step records about the basin, or return a stop reason when the basin is closed or its escape
    rate underflows float64.

    The basin holds every state reached from the current one through processes that form and
    break no bond and that has been searched to the confidence target. Its exits are chemical
    processes and bond-preserving processes into states not yet searched to confidence.
    """

    current = state["current"]
    explored = {
        name
        for name, counters in state["states"].items()
        if confidence(counters["repeats"]) >= config.confidence
    }
    kept, basin, queue = {}, {current}, [current]
    while queue:
        name = queue.pop()
        kept[name] = kept_processes(_processes(store, state["states"][name]["processes"]), config)
        for process in kept[name]:
            product = process["product"]
            if is_internal(process) and product in explored and product not in basin:
                basin.add(product)
                queue.append(product)
    redundant = _redundant_joined_exits(store, backend, kept, basin)
    rates, exits = {}, {}
    for name in sorted(basin):
        rates[name] = []
        for process in kept[name]:
            if process["id"] in redundant:
                continue
            value = rate(process["prefactor_s"], process["barrier_eV"], config.kT)
            if is_internal(process) and process["product"] in basin:
                rates[name].append((process["product"], value))
            else:
                rates[name].append((process["id"], value))
                exits[process["id"]] = process
    if not exits:
        return "no_chemical_exit"
    try:
        probabilities, mean = basin_escape(rates, current)
        order = sorted(probabilities)
        weights = [probabilities[e] for e in order]
        pick, dt = kmc_step_from_weights(weights, mean, [config.seed, 1, state["steps"]])
    except (ValueError, OverflowError):
        return "rate_underflow"
    total_rate = 1.0 / mean
    if not (
        total_rate > 0
        and math.isfinite(total_rate)
        and math.isfinite(dt)
        and math.isfinite(state["time_s"] + dt)
    ):
        return "rate_underflow"
    chosen = exits[order[pick]]
    details = {
        "exit_state": chosen["state"],
        "chemical": not is_internal(chosen),
        "total_rate_s": total_rate,
        "mean_escape_time_s": mean,
        "escape_probability": probabilities[chosen["id"]],
        "basin_states": len(basin),
        "processes_in_window": len(order),
    }
    return chosen, dt, details


def _step(
    store: SearchStore, state: dict[str, Any], backend: Any, config: AKMCConfig
) -> dict[str, Any] | str:
    identifier = f"step-{state['steps']:06d}"
    if identifier in store.ids("steps"):
        return store.read("steps", identifier).data
    current = state["current"]
    counters = state["states"][current]
    if config.basins == "bonds":
        found = _basin_exit(store, state, backend, config)
        if isinstance(found, str):
            return found
        chosen, dt, details = found
    else:
        window = kept_processes(_processes(store, counters["processes"]), config)
        if not window:
            return "no_chemical_exit"
        lowest = min(process["barrier_eV"] for process in window)
        weights = [
            process["prefactor_s"] * math.exp(-(process["barrier_eV"] - lowest) / config.kT)
            for process in window
        ]
        shifted_total = math.fsum(weights)
        if not math.isfinite(shifted_total) or not shifted_total > 0:
            return "rate_underflow"
        log_total = math.log(shifted_total) - lowest / config.kT
        try:
            total_rate = math.exp(log_total)
            mean = math.exp(-log_total)
            pick, dt = kmc_step_from_weights(weights, mean, [config.seed, 1, state["steps"]])
        except (ValueError, OverflowError):
            return "rate_underflow"
        if not (
            total_rate > 0
            and math.isfinite(total_rate)
            and math.isfinite(dt)
            and math.isfinite(state["time_s"] + dt)
        ):
            return "rate_underflow"
        chosen = window[pick]
        details = {"total_rate_s": total_rate, "processes_in_window": len(window)}
    data = {
        "from": current,
        "to": chosen["product"],
        "process": chosen["id"],
        "dt_s": dt,
        "time_s": state["time_s"] + dt,
        "confidence": confidence(counters["repeats"]),
        "searches": counters["searches"],
        **details,
    }
    store.write("steps", identifier, data)
    return data


def run_exploration(
    root: str | Path,
    atoms: Atoms,
    *,
    backend: Any,
    contract: dict[str, Any],
    config: AKMCConfig | None = None,
    detector: BondDetectorConfig | None = None,
) -> dict[str, Any]:
    """Run or resume one AKMC trajectory. The caller owns the backend and its calculator.

    The backend relaxes, searches (`search(atoms, seed=...)` returns an EON process result), and
    compares structures; with basins it also gives the prefactors of searches joined by their
    bonds. `detector` sets the bond distances of every label, by default those of MD reaction
    detection. Resume reuses every published search and step exactly once; an interrupted search
    is retried with its saved seed.
    """

    config = config or AKMCConfig()
    detector = detector or BondDetectorConfig()
    detector_contract = _detector_contract(detector)
    backend_detector = getattr(backend, "detector", None)
    if (
        isinstance(backend_detector, BondDetectorConfig)
        and _detector_contract(backend_detector) != detector_contract
    ):
        raise ValueError("backend detector settings do not match run_exploration detector")
    root = Path(root).resolve()
    ensure_directory(root)
    with (root / ".search.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("another process is already writing this exploration") from None
        atoms = canonical_copy(atoms)
        validate_start(atoms)
        encoded = json.dumps(json.loads(encode(atoms)), sort_keys=True, allow_nan=False)
        expected = {
            "initial_sha256": hashlib.sha256(encoded.encode()).hexdigest(),
            "model_and_backend": contract,
            "akmc": asdict(config),
            "search_code": {
                name: file_digest(Path(__file__).with_name(name))
                for name in ("runner.py", "akmc.py", "labels.py", "records.py")
            },
        }
        if detector_contract != _detector_contract(BondDetectorConfig()):
            # Left out at the defaults, which a contract with no such entry has always meant.
            expected["detector"] = detector_contract
        # Normalize JSON-shaped contracts before comparing a freshly loaded checkpoint.
        expected = json.loads(encode(expected))
        _bind_contract(root, expected)
        store = SearchStore(root)
        if (root / "search-state.json").exists():
            state = read_search_state(root)
            if state.get("stop_reason") is not None:
                return state
        else:
            relaxed, energy = backend.relax(atoms)
            initial = _state_id(store, backend, relaxed, energy)
            state = {
                "schema_version": 1,
                "current": initial,
                "time_s": 0.0,
                "steps": 0,
                "attempts": 0,
                "states": {initial: _new_counters()},
                "active": None,
                "stop_reason": None,
            }
            if config.basins == "bonds":
                # Only chemical steps count toward `steps`; moves into unexplored conformers do not.
                state["chemical_steps"] = 0
            _save_state(root, state)
        counted = "chemical_steps" if config.basins == "bonds" else "steps"
        stop_reason = "steps_completed"
        printed: set[str] = set()
        while state[counted] < config.steps:
            if state["active"] is None:
                counters = state["states"][state["current"]]
                if confidence(counters["repeats"]) >= config.confidence:
                    step = _step(store, state, backend, config)
                    if isinstance(step, str):
                        stop_reason = step
                        break
                    state.update(current=step["to"], time_s=step["time_s"])
                    state["steps"] += 1
                    if step.get("chemical"):
                        state["chemical_steps"] += 1
                    _save_state(root, state)
                    continue
                index = state["attempts"]
                seed = int(np.random.SeedSequence([config.seed, 0, index]).generate_state(1)[0])
                state["active"] = {
                    "id": f"attempt-{index:06d}",
                    "state": state["current"],
                    "seed": seed,
                }
                _save_state(root, state)
            active = state["active"]
            if active["id"] in store.ids("attempts"):
                result = store.read("attempts", active["id"]).data
            else:
                result, structures = _attempt(store, state, active, backend, config, detector)
                store.write("attempts", active["id"], result, structures=structures)
                if (
                    result["status"] == "failed"
                    and result["message"] not in printed
                    and len(printed) < _PRINTED_REASONS
                ):
                    printed.add(result["message"])
                    print(f"{active['id']} failed: {result['message']}", file=sys.stderr)
            _commit_attempt(state, result)
            if result["status"] == "no_push":
                # Every later search from this state would select nothing as well.
                stop_reason = "no_push"
                break
            _save_state(root, state)
        state["stop_reason"] = stop_reason
        _save_state(root, state)
        return state
