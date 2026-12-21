"""Default model stack (profile ``default-stack-v1``): the settings of a default launch."""

from pathlib import Path

from cardioforger.core import main_model

STACK_MODEL = "default-stack-v1"
TRUNK_SUFFIX = "+gv1-pulmonary-trunk-v1"
ROOT8_ANATOMY = getattr(
    main_model,
    "ROOT8_ANATOMY",
    main_model.ROOT7_ANATOMY + TRUNK_SUFFIX + main_model.TISSUE_LABELS_SUFFIX,
)
ROOT9_ANATOMY = ROOT8_ANATOMY + "+la-apposition-v1"
ROOT10_ANATOMY = ROOT9_ANATOMY + "+fibre-q32-v1"
ROOT11_ANATOMY = ROOT10_ANATOMY + "+ep-canonical-v1"
ROOT12_ANATOMY = ROOT11_ANATOMY + "+hand-mesh-v1"
STACK_ANATOMY = ROOT12_ANATOMY
EXPERIMENTAL_CLEARANCE_ANATOMY = ROOT11_ANATOMY + "+trunk-ra-clearance-experimental-v1"
STACK_ANATOMIES = (STACK_ANATOMY, ROOT11_ANATOMY)
RING_DIRECTORY = "prepared/ring-valves"
RING_FILES = ("mitral.npz", "aortic.npz", "tricuspid.npz", "pulmonary.npz")
AORTIC_LUMEN, TRUNK_LUMEN = 175, 178
TOKEN = "@stack/ring-valves"


def ring_identity(data):
    """Checked identity of ``<data>/prepared/ring-valves``: hashes and both root bindings."""
    from cardioforger.core.main_model_stack_gate import validate_ring_root_bindings
    from cardioforger.core.right_valves_prepare import identity, load_right_valves

    directory = Path(data) / RING_DIRECTORY
    if not (directory / "right-valves.json").is_file():
        raise ValueError(
            f"Default stack needs the ring-fit shells: prepare-right-valves --data {data} "
            "--all-valves (writes prepared/ring-valves)"
        )
    arrays, manifest = load_right_valves(
        directory, case_path=Path(data) / "prepared/mechanics/case.npz"
    )
    missing = [name for name in RING_FILES if name not in manifest["files_sha256"]]
    if missing:
        raise ValueError(f"Ring-valve preparation lacks {missing} (needs --all-valves)")
    root_bindings = validate_ring_root_bindings(
        Path(data) / "prepared/mechanics/case.npz",
        arrays,
        manifest,
        expected={"aortic": AORTIC_LUMEN, "pulmonary": TRUNK_LUMEN},
    )
    record = identity(directory)
    record["directory"] = str(directory)
    record["root_bindings"] = root_bindings
    return record


def resolve_stack_options(data, record, options):
    """Stack run options on a prepared main-root12: checked anatomy, root design, AV definition and
    ring-fit shells; the ring directory token resolved."""
    from cardioforger.core.main_preparation import strip_shape_variant

    anatomy = None if record is None else strip_shape_variant(str(record.get("anatomy")))
    if anatomy != (None if record is None else record.get("anatomy")) and (
        record.get("shape_variant", {}).get("status") != "unqualified"
    ):
        raise ValueError("A shape variant must declare its unqualified status")
    if anatomy not in (
        *STACK_ANATOMIES,
        EXPERIMENTAL_CLEARANCE_ANATOMY,
    ):
        raise ValueError(
            f"Default stack requires the main-root12 anatomy {STACK_ANATOMY} (unpack it with "
            "scripts/data_package.py); root5-root7 keep their own profiles "
            "(main_simulation_full_rounded_v4.json)"
        )
    if (
        record.get("anatomy") == EXPERIMENTAL_CLEARANCE_ANATOMY
        and record.get("experimental_trunk_ra_clearance", {}).get("status") != "unqualified"
    ):
        raise ValueError("Experimental trunk clearance data must declare its unqualified status")
    if record.get("aortic_root_design") != main_model.ROOT_DESIGN:
        raise ValueError("The stack anatomy must carry the accepted main-root5 root design recipe")
    main_model._root6_definition_check(data, record)
    ring = ring_identity(data)
    resolved = {
        key: ring["directory"] if value == TOKEN else value for key, value in options.items()
    }
    if resolved.get("shell-right-valves") != ring["directory"]:
        raise ValueError("Default stack runs the prepared ring-fit shells")
    return resolved, ring


def stack_record(profile, prepared_model, ring):
    """``plan["stack"]``: the one identity of a default-stack launch."""
    return {
        "model": STACK_MODEL,
        "profile": profile["name"],
        "steps": list(profile.get("stack", [])),
        "prepared_model": prepared_model["model"],
        "anatomy": prepared_model["anatomy"],
        "ring_valves": ring,
    }
