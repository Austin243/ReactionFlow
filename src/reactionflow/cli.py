"""Command-line entry point for independent trajectory campaigns."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import socket
import sys
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, replace
from numbers import Integral
from pathlib import Path
from uuid import uuid4

from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import read
from ase.io.formats import filetype, open_with_compression

from ._durable import ensure_directory, file_digest, publish, sync_directory
from ._version import __version__
from .campaign import CampaignConfig
from .candidates import ReactionTracker
from .detection import _is_count, _symbols_by_id, canonical_copy, classify_bonds
from .electrace_export import export_band
from .mlip import load_mlip_adapter
from .model_setup import install_and_prepare, model_catalog, prepare_adapter, prepare_campaign
from .pathway import check_saddle, largest_forces, refine_pathway
from .run import (
    ReactionRun,
    ReactionRunConfig,
    RunSummary,
    frame_ranges,
    missing_frames,
    publish_outcome,
)
from .scan import ScanResult, file_frames, recorded_occurrences, run_frames, scan_frames
from .status import campaign_status, format_status
from .store import OccurrenceStore
from .wizard import create_campaign

# The one occurrence in the folder that reactionflow band writes.
_BAND = "band"


def _trajectory_contract(campaign: CampaignConfig, index: int) -> dict[str, object]:
    trajectory = campaign.trajectory(index)
    adapter = campaign.adapter_for(index)
    scientific_config = {
        "adapter": {"factory": adapter.factory, "options": dict(adapter.options)},
        "reaction_run": campaign.reaction_run.to_dict(),
        "trajectory": asdict(trajectory),
    }
    encoded = json.dumps(
        scientific_config,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    return {
        "schema_version": 1,
        "trajectory_id": trajectory.id,
        "configuration_sha256": hashlib.sha256(encoded).hexdigest(),
        "structure_sha256": file_digest(campaign.structure_for(index)),
    }


def _json_safe(value: object) -> object:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _publish_json(value: dict[str, object], temporary: Path, path: Path) -> None:
    text = json.dumps(_json_safe(value), indent=2, sort_keys=True, allow_nan=False) + "\n"
    temporary.write_text(text, encoding="utf-8")
    publish(temporary, path)


def _bind_trajectory_contract(root: Path, contract: dict[str, object]) -> None:
    path = root / "trajectory-contract.json"
    if path.is_file():
        if json.loads(path.read_text(encoding="utf-8")) == contract:
            sync_directory(root)
            return
        if (root / "state.json").exists():
            raise ValueError(
                "campaign structure or scientific configuration changed for an existing trajectory"
            )
    if (root / "state.json").exists():
        raise ValueError("existing trajectory is missing its campaign contract")
    ensure_directory(root)
    temporary = root / f".trajectory-contract-{uuid4().hex}.tmp"
    try:
        _publish_json(contract, temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _environment_integer(environment: Mapping[str, str], name: str) -> int | None:
    raw = environment.get(name)
    if raw is None:
        return None
    if not raw.isdigit():
        raise ValueError(f"{name} must be a non-negative integer")
    return int(raw)


def resolve_task_index(
    campaign_size: int,
    explicit_index: int | None,
    *,
    environment: Mapping[str, str] | None = None,
) -> int:
    """Map one Slurm process—or one explicit local index—to one trajectory."""

    if not _is_count(campaign_size, 1):
        raise ValueError("campaign size must be a positive integer")
    variables = os.environ if environment is None else environment
    slurm_tasks = _environment_integer(variables, "SLURM_NTASKS")
    slurm_index = _environment_integer(variables, "SLURM_PROCID")
    if slurm_tasks is not None and slurm_tasks != campaign_size:
        raise ValueError(
            f"Slurm launched {slurm_tasks} tasks for {campaign_size} trajectories; "
            "use exactly one task per trajectory"
        )
    if explicit_index is None:
        if slurm_index is not None:
            index = slurm_index
        elif campaign_size == 1:
            index = 0
        else:
            raise ValueError("use --index outside Slurm when a campaign has multiple trajectories")
    else:
        if isinstance(explicit_index, bool) or not isinstance(explicit_index, Integral):
            raise TypeError("trajectory index must be an integer")
        index = int(explicit_index)
        if slurm_index is not None and index != slurm_index:
            raise ValueError("--index conflicts with SLURM_PROCID")
    if not 0 <= index < campaign_size:
        raise IndexError(f"trajectory index {index} is outside this campaign")
    return index


def visible_gpu(environment: Mapping[str, str] | None = None) -> str:
    """Require exactly one CUDA device in a GPU worker's process environment."""

    variables = os.environ if environment is None else environment
    raw = variables.get("CUDA_VISIBLE_DEVICES")
    devices = [] if raw is None else [device.strip() for device in raw.split(",")]
    if len(devices) != 1 or not devices[0] or devices[0] in {"-1", "NoDevFiles"}:
        raise RuntimeError(
            "each GPU trajectory worker requires exactly one CUDA_VISIBLE_DEVICES entry"
        )
    return devices[0]


def _several_frames(path: Path) -> bool:
    try:
        return len(read(path, index=slice(0, 2), do_not_split_by_at_sign=True)) > 1
    except Exception:  # a format that reads one image and takes no slice
        return False


def _constrained(atoms: Atoms) -> bool:
    # ASE's .con reader attaches a FixAtoms that fixes nothing.
    return any(not isinstance(c, FixAtoms) or len(c.index) for c in atoms.constraints)


def _start_warnings(campaign: CampaignConfig, indices: Iterable[int]) -> list[str]:
    """What these trajectories' settings will silently do to their results. None of this stops them.

    Each structure is read once, since a large campaign can name one for every trajectory.
    """

    notes: dict[str, None] = {}
    structures: dict[Path, tuple[Atoms, bool]] = {}
    for index in indices:
        trajectory = campaign.trajectory(index)
        path = campaign.structure_for(index)
        if path not in structures:
            structures[path] = read(path), _several_frames(path)
        atoms, several = structures[path]
        name = os.path.relpath(path, campaign.source.parent)
        if several:
            notes[f"{name} holds several frames; a run starts from the last one"] = None
        if atoms.has("momenta"):
            notes[
                f"{name} carries momenta, which set the starting velocities in place of "
                "temperature_K; the thermostat then moves them toward it"
            ] = None
        if _constrained(atoms):
            notes[
                f"{name} has constraints, which hold in MD and are removed in refinement, so its "
                "barriers are for a system with every atom free"
            ] = None
        if trajectory.pressure_GPa is not None and (
            not atoms.pbc.all() or atoms.cell.rank < 3 or atoms.cell.handedness <= 0
        ):
            notes[
                f"{name} has no fully periodic right-handed cell, which refinement at a pressure "
                "needs, so every event would end unresolved, with no barrier"
            ] = None
        run = campaign.reaction_run
        # MD also observes the end of a last, shorter interval.
        observations = -(-trajectory.total_steps // run.observation_interval)
        needed = run.detector.persistence_frames + run.candidate_stability_frames - 1
        if observations < needed:
            notes[
                f"{trajectory.total_steps} steps at one observation per "
                f"{run.observation_interval} make {observations}, and confirming a reaction takes "
                f"at least {needed}, so such a run cannot report one"
            ] = None
    return list(notes)


def run_selected_trajectory(
    campaign: CampaignConfig,
    *,
    index: int,
    environment: Mapping[str, str] | None = None,
    download: bool = False,
) -> RunSummary:
    """Run or exactly resume one selected trajectory without spawning workers."""

    trajectory = campaign.trajectory(index)
    adapter_spec = campaign.adapter_for(index)
    if campaign.require_gpu:
        visible_gpu(environment)
    if download:
        prepare_adapter(adapter_spec)
    root = campaign.output_root / trajectory.id
    if (root / "state.json").is_file():
        _bind_trajectory_contract(root, _trajectory_contract(campaign, index))
        adapter = load_mlip_adapter(adapter_spec, trajectory)
        run = ReactionRun.open(root)
        atoms = read(campaign.structure_for(index)) if run.phase == "new" else None
    else:
        for note in _start_warnings(campaign, [index]):
            print(f"warning: {note}", file=sys.stderr)
        atoms = read(campaign.structure_for(index))
        adapter = load_mlip_adapter(adapter_spec, trajectory)
        preflight = getattr(adapter, "preflight", None)
        if callable(preflight):
            preflight(atoms)
        _bind_trajectory_contract(root, _trajectory_contract(campaign, index))
        run = ReactionRun.create(root, config=campaign.reaction_run)
    return run.run(
        atoms,
        runtime_provider=adapter,
        pathway_calculator_provider=adapter.calculator,
        max_hours_per_barrier=campaign.max_hours_per_barrier,
        total_steps=trajectory.total_steps,
        pressure_GPa=trajectory.pressure_GPa,
        refine_after_md=campaign.refine_after_md,
    )


def check_band(
    campaign: CampaignConfig,
    band: Path,
    *,
    index: int,
    pressure_GPa: float | None,
    environment: Mapping[str, str] | None = None,
) -> tuple[Path, dict[str, object]]:
    """Test a band's saddle with one trajectory's model and write the verdict beside the band."""

    images = read(band, ":")
    if campaign.require_gpu:
        visible_gpu(environment)
    trajectory = replace(campaign.trajectory(index), pressure_GPa=pressure_GPa)
    adapter = load_mlip_adapter(campaign.adapter_for(index), trajectory)
    with adapter.calculator("check") as calculator:
        outcome = check_saddle(
            images,
            calculator,
            detector_config=campaign.reaction_run.detector,
            config=campaign.reaction_run.pathway,
            pressure_GPa=pressure_GPa,
        )
        forces = largest_forces(outcome, calculator)
    safe_forces = {
        key: (
            value
            if not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(value)
            else None
        )
        for key, value in forces.items()
    }
    raw_result: dict[str, object] = {
        "band": str(band.resolve()),
        "trajectory_id": trajectory.id,
        "reactionflow_version": __version__,
        **outcome.to_dict(),
        "largest_force_eV_A": safe_forces,
    }
    del raw_result["method"]  # how the band was made is not known here
    # This reports and does not decide: the verdict rests on curvature and connectivity alone.
    if outcome.barrier is not None:
        options = campaign.reaction_run.pathway
        concerns = []
        highest = safe_forces["highest"]
        first = safe_forces["first"]
        last = safe_forces["last"]
        if highest is not None and highest > options.neb_fmax:
            concerns.append(
                f"the highest image carries a force of {highest:.3g} eV/Å, where a "
                f"stationary point would carry about neb_fmax, {options.neb_fmax:g}"
            )
        if first is not None and last is not None and max(first, last) > options.relax_fmax:
            concerns.append(
                f"the ends carry forces of {first:.3g} and {last:.3g} eV/Å, "
                f"where relaxed ends would carry about relax_fmax, {options.relax_fmax:g}, and "
                "the barrier is measured from the first image as given"
            )
        elif first is not None and last is None and first > options.relax_fmax:
            concerns.append(
                f"the first image carries a force of {first:.3g} eV/Å, where a relaxed end "
                f"would carry about relax_fmax, {options.relax_fmax:g}, and the barrier is "
                "measured from the first image as given"
            )
        elif last is not None and first is None and last > options.relax_fmax:
            concerns.append(
                f"the last image carries a force of {last:.3g} eV/Å, where a relaxed end "
                f"would carry about relax_fmax, {options.relax_fmax:g}"
            )
        if concerns:
            raw_result["message"] = "; ".join(concerns)
    result = {key: _json_safe(item) for key, item in raw_result.items()}
    path = band.with_name(f"{band.stem}.check.json")
    temporary = path.with_name(f".{path.name}-{uuid4().hex}.tmp")
    try:
        _publish_json(result, temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path, result


def refine_band(
    campaign: CampaignConfig,
    reactant: Path,
    product: Path,
    out: Path,
    *,
    index: int,
    pressure_GPa: float | None,
    environment: Mapping[str, str] | None = None,
) -> tuple[Path, dict[str, object]]:
    """Refine the step from one structure to another with one trajectory's model, as ``run`` refines
    an event, and write to ``out`` what a trajectory's folder holds for that event.

    The tracker makes the candidate, as from two observations of a trajectory. It is then stored,
    refined, and published by the code a run uses, with the campaign's settings.
    """

    if out.exists() and not out.is_dir():
        raise FileExistsError(f"{out} already exists and is not a folder")
    pathway = out / "pathways" / _BAND
    if pathway.exists():
        raise FileExistsError(f"{pathway} already holds a band, and a result is never overwritten")
    planned = {campaign.output_root / trajectory.id for trajectory in campaign.trajectories}
    if (out / "state.json").exists() or out.resolve() in planned:
        raise ValueError(f"{out} is a trajectory's folder; a band needs a folder of its own")
    ends = []
    for path in (reactant, product):
        literal = path.exists()
        atoms = read(path, do_not_split_by_at_sign=literal)  # last frame, or file@N
        if not isinstance(atoms, Atoms):
            raise ValueError(f"{path.name} names several frames, and an end is one structure")
        if literal and _several_frames(path):
            print(
                f"warning: {path.name} holds several frames; band takes the last one",
                file=sys.stderr,
            )
        if _constrained(atoms):
            print(
                f"warning: {path.name} has constraints, which refinement removes, so the barrier "
                "is for a system with every atom free",
                file=sys.stderr,
            )
        ends.append(atoms)
    if len({"atom_id" in atoms.arrays or "atom_ids" in atoms.info for atoms in ends}) > 1:
        raise ValueError(
            "one structure carries atom IDs and the other does not, so atoms cannot match"
        )
    start, end = (canonical_copy(atoms) for atoms in ends)
    if _symbols_by_id(start) != _symbols_by_id(end):
        raise ValueError("the reactant and the product do not hold the same atoms")
    settings = campaign.reaction_run
    # A structure's bonds are the pairs within their formation distance, as in the first frame of a
    # trajectory, and the tracker gives one candidate for each separate region that changes.
    tracker = ReactionTracker(stability_frames=1, region_radius=settings.candidate_region_radius)
    before, after = (classify_bonds(atoms, settings.detector)[0] for atoms in (start, end))
    tracker.process(start, frame=0, stable_bonds=before, pending_bonds=None)
    steps = tracker.process(end, frame=1, stable_bonds=after, pending_bonds=None)
    if not steps:
        raise ValueError(
            "the reactant and the product have the same bonds, so there is no step to refine"
        )
    if len(steps) > 1:
        changed = "; ".join(
            ", ".join(f"{a}-{b}" for a, b in sorted(step.reactant_bonds ^ step.product_bonds))
            for step in steps
        )
        raise ValueError(
            f"the reactant and the product differ in {len(steps)} separate regions ({changed}), "
            "which run refines as separate events; a band takes one"
        )
    if campaign.require_gpu:
        visible_gpu(environment)
    trajectory = replace(campaign.trajectory(index), pressure_GPa=pressure_GPa)
    adapter = load_mlip_adapter(campaign.adapter_for(index), trajectory)
    preflight = getattr(adapter, "preflight", None)
    if callable(preflight):
        preflight(start)
    else:
        with adapter.calculator("preflight") as calculator:
            check = getattr(calculator, "check_state", None)
            if callable(check):
                check(start)
                check(end)
    store = OccurrenceStore(out)
    record, _ = store.register(_BAND, steps[0], detector_config=settings.detector)
    ensure_directory(pathway.parent)
    outcome = refine_pathway(
        store.load(_BAND),
        calculator_provider=adapter.calculator,
        config=settings.pathway,
        detector_config=settings.detector,
        pressure_GPa=pressure_GPa,
    )
    for item in (outcome, *(step.outcome for step in outcome.steps)):
        if item.status == "failed":
            raise RuntimeError(f"band refinement failed: {item.message}")
    publish_outcome(pathway.parent, _BAND, record.class_id, outcome)
    return pathway, outcome.to_dict()


def _scan_settings(
    parser: argparse.ArgumentParser, arguments: argparse.Namespace, base: ReactionRunConfig
) -> dict[str, object]:
    """A run's detection and tracking settings, with the ones the command line changes."""

    radius = base.candidate_region_radius
    if arguments.radius == "none":
        radius = None
    elif arguments.radius is not None:
        if not arguments.radius.isdigit() or int(arguments.radius) < 1:
            parser.error("--radius takes a positive integer or none")
        radius = int(arguments.radius)
    persistence = arguments.persistence
    if persistence is None:
        persistence = base.detector.persistence_frames
    try:
        thresholds = dict(base.detector.pair_thresholds)
        for pair, form, breaking in arguments.pair:
            one = {pair: (float(form), float(breaking))}
            thresholds.update(replace(base.detector, pair_thresholds=one).pair_thresholds)
        detector = replace(
            base.detector,
            persistence_frames=persistence,
            pair_thresholds=thresholds,
        )
    except (TypeError, ValueError) as error:
        parser.error(str(error))
    stability = arguments.stability
    if stability is None:
        stability = base.candidate_stability_frames
    elif stability < 1:
        parser.error("--stability must be positive")
    if arguments.every < 1:
        parser.error("--every must be positive")
    return {
        "detector_config": detector,
        "stability_frames": stability,
        "region_radius": radius,
        "species_every": arguments.every,
    }


def _file_warnings(path: Path, first: Atoms) -> list[str]:
    """What a trajectory file's form does to a scan of it, read off its first frame, to keep with
    the scan's summary. A file with no cell is often a gas-phase run, so that note is only printed.
    """

    if not first.pbc.any():
        print(
            f"warning: {path.name} has no periodic cell, so an atom wrapped at a box boundary "
            "reads as a bond change. A gas-phase trajectory is fine; otherwise use a format "
            "that keeps it",
            file=sys.stderr,
        )
    notes = []
    try:
        dump = filetype(str(path)) == "lammps-dump-text"
    except Exception:  # the frames were read, so this only costs the note below
        dump = False
    if dump:
        with open_with_compression(str(path)) as stream:
            columns = next(
                (line.split()[2:] for line in stream if line.startswith("ITEM: ATOMS")), []
            )
        if "element" not in columns and "mass" not in columns:
            notes.append(
                f"{path.name} names atoms only by LAMMPS type, which ASE reads as atomic numbers "
                f"(type 1 as H, type 2 as He), so these results are for "
                f"{first.get_chemical_formula()}. Add an element or mass column to the dump"
            )
    return notes


def _noting_first_frame(
    path: Path, frames: Iterator[tuple[int, float | None, Atoms]], notes: list[str]
) -> Iterator[tuple[int, float | None, Atoms]]:
    for number, item in enumerate(frames):
        if number == 0:
            notes.extend(_file_warnings(path, item[2]))
        yield item


def _print_scan(path: Path, result: ScanResult, **identity: object) -> None:
    counts = {key: value for key, value in result.summary.items() if key != "settings"}
    print(json.dumps({"scan": str(path), **identity, **counts}, sort_keys=True))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="reactionflow")
    commands = parser.add_subparsers(dest="command", required=True)

    init = commands.add_parser("init", help="write a campaign file by answering questions")
    init.add_argument("campaign", type=Path, nargs="?", default=Path("campaign.json"))

    models = commands.add_parser("models", help="list built-in models, heads and tasks offline")
    models.add_argument("--backend", help="show only one backend, for example mace or uma")

    validate = commands.add_parser(
        "validate", help="validate a campaign without importing its MLIP"
    )
    validate.add_argument("campaign", type=Path)

    run = commands.add_parser("run", help="run one campaign trajectory in this process")
    run.add_argument("campaign", type=Path)
    run.add_argument("--index", type=int)
    run.add_argument(
        "--download", action="store_true", help="prepare the selected built-in model before running"
    )

    prepare = commands.add_parser(
        "prepare", help="download built-in model files without creating a trajectory"
    )
    prepare.add_argument("campaign", type=Path)
    prepare.add_argument("--index", type=int, help="prepare only this trajectory's adapter")
    prepare.add_argument(
        "--install", action="store_true", help="install the selected optional backend packages"
    )

    check = commands.add_parser(
        "check", help="test whether a band's highest image is a saddle between its two ends"
    )
    check.add_argument("campaign", type=Path)
    check.add_argument("band", type=Path, help="a band file ASE can read, both ends included")
    check.add_argument("--index", type=int, help="the trajectory whose model and pressure to use")
    check.add_argument("--pressure", type=float, help="GPa, in place of the trajectory's pressure")

    band = commands.add_parser(
        "band", help="refine the step from a reactant to a product, as run refines an event"
    )
    band.add_argument("campaign", type=Path)
    band.add_argument(
        "reactant", type=Path, help="a structure file ASE can read; file@N picks one frame"
    )
    band.add_argument("product", type=Path, help="the same atoms after the step")
    band.add_argument("--index", type=int, help="the trajectory whose model and pressure to use")
    band.add_argument("--pressure", type=float, help="GPa, in place of the trajectory's pressure")
    band.add_argument("--out", type=Path, required=True, help="a folder for this band alone")

    scan = commands.add_parser(
        "scan", help="replay saved frames through bond detection without loading the model"
    )
    scan.add_argument(
        "campaign",
        type=Path,
        metavar="source",
        help="a campaign .json file, or any trajectory file ASE can read",
    )
    scan.add_argument("--index", type=int, help="scan only this campaign trajectory")
    scan.add_argument("--radius", help="region radius in bonds, or none for whole components")
    scan.add_argument("--persistence", type=int, help="observations a bond change must last")
    scan.add_argument("--stability", type=int, help="observations a reaction region must hold")
    scan.add_argument(
        "--pair",
        nargs=3,
        action="append",
        default=[],
        metavar=("A-B", "FORM", "BREAK"),
        help="formation and break distances in Å for one element pair",
    )
    scan.add_argument("--every", type=int, default=10, help="frames between species counts")
    scan.add_argument("--frame-ps", type=float, help="ps between the frames of a trajectory file")
    scan.add_argument("--out", type=Path, help="output directory")

    export = commands.add_parser(
        "export-electrace", help="lay out one refined band as VASP frame folders for ElecTrace"
    )
    export.add_argument(
        "pathway",
        type=Path,
        help="a band's folder: <trajectory>/pathways/<occurrence>, or one of its step-N folders",
    )
    export.add_argument("--out", type=Path, required=True, help="a new or empty folder")

    status = commands.add_parser(
        "status", help="summarize trajectories and reactions without changing any run"
    )
    status.add_argument("campaign", type=Path)
    status.add_argument("--json", action="store_true", help="print the report as JSON")
    status.add_argument(
        "--radius",
        type=int,
        default=2,
        help="bonds around a bond change that define its reaction class (default 2)",
    )
    return parser


def _run_and_record(campaign: CampaignConfig, arguments: argparse.Namespace) -> None:
    index = resolve_task_index(len(campaign.trajectories), arguments.index)
    trajectory_id = campaign.trajectory(index).id
    payload: dict[str, object] = {
        "trajectory_id": trajectory_id,
        "trajectory_index": index,
        "hostname": socket.gethostname(),
    }
    # Every Slurm task shares one log, so each worker also records its own error by trajectory.
    error_path = campaign.output_root / trajectory_id / "last-error.json"
    with suppress(OSError):
        error_path.unlink()
    try:
        summary = run_selected_trajectory(campaign, index=index, download=arguments.download)
    except Exception as error:
        payload["error"] = f"{type(error).__name__}: {error}"
        print(json.dumps(payload, sort_keys=True))
        temporary = error_path.with_name(f".last-error-{uuid4().hex}.tmp")
        with suppress(OSError):
            try:
                error_path.parent.mkdir(parents=True, exist_ok=True)
                _publish_json(payload, temporary, error_path)
            finally:
                temporary.unlink(missing_ok=True)
        raise
    lost = missing_frames(campaign.output_root / trajectory_id, summary.global_frame)
    if lost:
        payload["missing_frames"] = lost
    print(json.dumps({**payload, **asdict(summary)}, sort_keys=True))


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    arguments = parser.parse_args(argv)
    if arguments.command == "init":
        return create_campaign(arguments.campaign)
    if arguments.command == "models":
        try:
            catalog = model_catalog(arguments.backend)
        except ValueError as error:
            parser.error(str(error))
        print(json.dumps({"backends": catalog}, indent=2, sort_keys=True))
        return 0
    if arguments.command == "export-electrace":
        print(json.dumps(export_band(arguments.pathway, arguments.out), sort_keys=True))
        return 0
    if arguments.command == "scan" and arguments.campaign.suffix != ".json":
        if arguments.index is not None:
            parser.error("--index picks a campaign trajectory")
        frame_ps = arguments.frame_ps
        if frame_ps is not None and not (math.isfinite(frame_ps) and frame_ps > 0):
            parser.error("--frame-ps must be a positive number")
        settings = _scan_settings(parser, arguments, ReactionRunConfig())
        source = arguments.campaign
        notes: list[str] = []
        frames = _noting_first_frame(source, file_frames(source, frame_ps=frame_ps), notes)
        result = scan_frames(frames, **settings)
        if notes:
            result.summary["warnings"] = notes
        _print_scan(result.write(arguments.out or source.with_name(f"{source.name}-scan")), result)
        for note in notes:
            print(f"warning: {note}", file=sys.stderr)
        return 0
    raw = json.loads(arguments.campaign.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("campaign must be a JSON object")
    mode = raw.get("mode", "md")
    if arguments.command in {"check", "band"} and mode != "md":
        parser.error(
            f"{arguments.command} takes an MD campaign file; it supplies the model and bond "
            "thresholds"
        )
    if arguments.command == "scan" and mode != "md":
        parser.error("scan reads the frames an MD campaign saves; an EON campaign saves none")
    if mode == "eon":
        from .search.cli import handle_command

        return handle_command(arguments)
    if mode != "md":
        raise ValueError("campaign.mode must be 'md' or 'eon'")
    campaign = CampaignConfig.load(arguments.campaign)
    if arguments.command == "prepare":
        if arguments.install:
            return install_and_prepare(campaign, index=arguments.index)
        models = prepare_campaign(campaign, index=arguments.index)
        print(json.dumps({"campaign": str(campaign.source), "models": models}, sort_keys=True))
    elif arguments.command == "status":
        if arguments.radius < 0:
            parser.error("--radius must not be negative")
        report = campaign_status(campaign, radius=arguments.radius)
        if arguments.json:
            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            print(format_status(report))
    elif arguments.command == "scan":
        if arguments.frame_ps is not None:
            parser.error("--frame-ps is for a trajectory file; a run records its own times")
        _scan_settings(parser, arguments, campaign.reaction_run)
        count = len(campaign.trajectories)
        indices = range(count) if arguments.index is None else (arguments.index,)
        for index in indices:
            trajectory = campaign.trajectory(index)
            root = campaign.output_root / trajectory.id
            state_path = root / "state.json"
            if not (root / "segments").is_dir():
                message = "no saved frames" if state_path.is_file() else "not started"
                missing = {"scan": None, "trajectory_id": trajectory.id, "message": message}
                print(json.dumps(missing))
                continue
            # A copy of the frames alone still scans, under the campaign's settings.
            state = (
                json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else None
            )
            base = (
                campaign.reaction_run
                if state is None
                else ReactionRunConfig.from_dict(state["config"])
            )
            settings = _scan_settings(parser, arguments, base)
            result = scan_frames(
                run_frames(root, timestep_fs=trajectory.timestep_fs),
                occurrences=recorded_occurrences(root),
                last_frame=0 if state is None else state["global_frame"],
                **settings,
            )
            out = root / "scan" if arguments.out is None else arguments.out / trajectory.id
            _print_scan(result.write(out), result, trajectory_id=trajectory.id)
            if "missing_frames" in result.summary:
                print(
                    f"warning: {trajectory.id} lacks saved frames "
                    f"{frame_ranges(result.summary['missing_frames'])}, so these tables leave them "
                    "out, and the timing of any change across a gap is not known",
                    file=sys.stderr,
                )
    elif arguments.command == "validate":
        count = len(campaign.trajectories)
        payload = {
            "campaign": str(campaign.source),
            "trajectories": len(campaign.trajectories),
            "require_gpu": campaign.require_gpu,
            "structure_atoms": {
                os.path.relpath(path, campaign.source.parent): len(read(path))
                for path in dict.fromkeys(campaign.trajectory_structures)
            },
            "adapter_profile_counts": dict(Counter(campaign.trajectory_profiles)),
        }
        if warnings := _start_warnings(campaign, range(count)):
            payload["warnings"] = warnings
        print(json.dumps(payload, sort_keys=True))
    elif arguments.command in {"check", "band"}:
        if arguments.index is None and len(campaign.trajectories) > 1:
            parser.error("--index picks the trajectory when a campaign has several")
        # Slurm tasks pick trajectories for run only, so a check or a band inside any job reads
        # --index.
        index = resolve_task_index(len(campaign.trajectories), arguments.index, environment={})
        pressure = arguments.pressure
        if pressure is None:
            pressure = campaign.trajectory(index).pressure_GPa
        elif not math.isfinite(pressure):
            parser.error("--pressure must be a finite number")
        if arguments.command == "check":
            path, result = check_band(campaign, arguments.band, index=index, pressure_GPa=pressure)
            keys = ("status", "barrier_eV", "message", "largest_force_eV_A")
        else:
            path, result = refine_band(
                campaign,
                arguments.reactant,
                arguments.product,
                arguments.out,
                index=index,
                pressure_GPa=pressure,
            )
            keys = ("status", "barrier_eV", "barrier_quantity", "pressure_GPa", "message")
        summary = {key: result[key] for key in keys}
        print(
            json.dumps({arguments.command: str(path), **summary}, sort_keys=True, allow_nan=False)
        )
    else:
        _run_and_record(campaign, arguments)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "check_band",
    "main",
    "refine_band",
    "resolve_task_index",
    "run_selected_trajectory",
    "visible_gpu",
]
