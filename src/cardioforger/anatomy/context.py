"""Versioned fitted-chest input contract shared by anatomical consumers.

No scanner pixels, solver changes or implicit analytic-thorax fallback. Geometry
is native world metres at the boundary; the source chest/label frame is CT mm.
"""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cardioforger.anatomy import chest_labels, chest_mesh
from cardioforger.core.hashing import file_sha256

FORMAT = "fitted-anatomy-context-v1"
OWNERSHIP = {
    "native_heart": "Saved native tissue, cavities and accepted shell valves own cardiac space.",
    "numerical_surround": "Labels 60/61 are numerical padding, never scanner chest tissue.",
    "chest": "Connected label volume replaces mesh organs/vessels inside its domain.",
    "outside_labels": "Fitted chest mesh supplies anatomy outside the label-volume domain.",
    "construction_heart": "Fitted-heart construction labels are not donor myocardium.",
    "procedural": "Explicit attached layers only; no implicit analytic thorax.",
}


def _path(value, base):
    p = Path(value)
    return (base / p).resolve() if not p.is_absolute() else p.resolve()


@dataclass
class AnatomyContext:
    spec: dict
    path: Path
    chest: chest_mesh.ChestMesh
    labels: chest_labels.ChestLabels
    case: dict
    identity: str

    def input_path(self, name):
        return _path(self.spec[name], self.path.parent)

    def scanner_spec(self, **options):
        raise ValueError(
            "Export a fitted AnatomicalModel and select ct_mr/us; "
            "a raw context cannot build an independent scanner anatomy"
        )

    @staticmethod
    def declared_identity(spec):
        """Identity carried by the preparation manifest; no payload revalidation."""
        return hashlib.sha256(
            json.dumps(
                {"format": FORMAT, "inputs": spec["identities"], "ownership": OWNERSHIP},
                sort_keys=True,
            ).encode()
        ).hexdigest()

    @staticmethod
    def specification(path):
        path = Path(path).resolve()
        spec = json.loads(path.read_text())
        required = {"format", "name", "chest", "labels", "case", "provenance", "identities"}
        if set(spec) != required or spec.get("format") != FORMAT:
            raise ValueError("Expected a fitted-anatomy-context-v1 contract with explicit inputs")
        if not spec["name"] or not spec["provenance"]:
            raise ValueError("Anatomy context requires a name and provenance")
        return spec

    @classmethod
    def load(cls, path):
        path = Path(path).resolve()
        spec = cls.specification(path)
        inputs = {k: _path(spec[k], path.parent) for k in ("chest", "labels", "case")}
        with np.load(inputs["case"], allow_pickle=False) as z:
            case = {k: z[k] for k in z.files}
        chest = chest_mesh.load(inputs["chest"])
        reference = case["initial_position"]
        if reference.shape != (chest.n_heart, 3) or not np.allclose(
            chest.placement.heart_to_ct(reference),
            chest.vessel_v_ct[: chest.n_heart],
            rtol=0,
            atol=1e-9,
        ):
            raise ValueError("the mechanics case is not the heart this chest was fitted to")
        labels = chest_labels.DeferredChestLabels(inputs["labels"])
        # Compare declarations between fitted packages; input bytes are not hashed.
        declared = {
            "case_fingerprint": chest.manifest["heart_case_fingerprint"],
            "chest_decoded_sha256": chest.manifest["decoded_sha256"],
            "labels_decoded_sha256": labels.manifest["decoded_sha256"],
            "label_table_sha256": labels.manifest["table_sha256"],
        }
        if any(spec["identities"].get(key) != value for key, value in declared.items()):
            raise ValueError("Anatomy packages differ from their pinned identities")
        unknown = (
            set(labels.parts.values())
            - set(chest.names)
            - {
                chest_labels.HEART,
                chest_labels.LEFT_BLOOD,
                chest_labels.RIGHT_BLOOD,
            }
        )
        if unknown:
            raise ValueError(f"Unknown chest label meanings: {sorted(unknown)}")
        identity = cls.declared_identity(spec)
        return cls(spec, path, chest, labels, case, identity)

    def to_ct_mm(self, points_m):
        return self.chest.placement.heart_to_ct(points_m)

    def to_native_m(self, points_ct_mm):
        p = self.chest.placement
        return (p.ct_to_scene(points_ct_mm) - p.heart_translation_mm) @ p.heart_rotation.T / 1000

    def sample_labels(self, points_ct_mm):
        """Categorical source labels and coverage; outside is UNKNOWN, never edge-clamped tissue."""
        ix, inside = self.labels.index(points_ct_mm)
        values = self.labels.labels[tuple(ix.T)]
        return values, inside

    def metadata(self):
        return {
            "format": FORMAT,
            "name": self.spec["name"],
            "identity": self.identity,
            "contract": str(self.path),
            "identities": self.spec["identities"],
            "input_validation": (
                "structure_and_declared_provenance; input_file_checksums_not_revalidated"
            ),
            "ownership": OWNERSHIP,
            "coordinates": "native heart metres; CADS CT RAS millimetres; row-vector transforms",
            "position_state": "reference (0); no positioning deformation applied",
            "label_binding": "Pinned source provenance; dynamic fit requires geometric review.",
            "provenance": self.spec["provenance"],
        }


def create_contract(path, *, name, chest, labels, case, provenance):
    """Pin existing inputs without copying or altering any source geometry."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Context versions are immutable: {path}")
    chest, labels, case = (Path(p).resolve() for p in (chest, labels, case))
    fitted, volume = chest_mesh.load(chest, case), chest_labels.load(labels)
    spec = {
        "format": FORMAT,
        "name": name,
        "chest": str(chest),
        "labels": str(labels),
        "case": str(case),
        "provenance": provenance,
        "identities": {
            "case_fingerprint": fitted.manifest["heart_case_fingerprint"],
            "chest_decoded_sha256": fitted.sha256(),
            "labels_decoded_sha256": volume.sha256(),
            "label_table_sha256": volume.manifest["table_sha256"],
            "chest_manifest_sha256": file_sha256(chest / "manifest.json"),
            "labels_manifest_sha256": file_sha256(labels / "manifest.json"),
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec, indent=2) + "\n")
    return AnatomyContext.load(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chest", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--provenance", required=True)
    args = parser.parse_args(argv)
    result = create_contract(
        args.output,
        name=args.name,
        chest=args.chest,
        labels=args.labels,
        case=args.case,
        provenance=args.provenance,
    )
    print(result.identity)


if __name__ == "__main__":
    main()
