"""Target side of the template-morphing route: label map -> wall model -> cached target arrays.

The target is the same object the from-scratch mesher meshes: the blood pools per chamber, the
synthesised tissue image, the orifice planes and the vessel/vein cuts of ``walls.synthesize`` on
the 0.7 mm working grid. It is built once per case (``build_target``) and stored as ``target.npz``
(arrays) plus ``target.json`` (everything else). ``Target`` loads them, converts geometry to the
mesh frame (LPS, metres) and builds the signed-distance fields the registration samples.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi

from . import labels as L
from . import walls as W

LPS = np.array([-1.0, -1.0, 1.0])  # RAS mm -> LPS (diag(-1,-1,1)); scaled by 1e-3 to metres
TARGET_VERSION = "morph-target-v1"


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def source_of(case: str, schema: str):
    if schema == "canonical_native":
        raise ValueError("canonical_native requires an explicit segmentation source")
    if L.SCHEMAS[schema].files:
        return L.totalseg_dir(case)
    return L.stacom_paths(case)["segmentation"]


def build_target(
    case: str,
    schema: str,
    out: Path,
    h_mm: float = 0.7,
    aorta_max_length_mm: float | None = None,
    caval_dir: str | Path | None = None,
    cut_vein_mm: float | None = None,
    min_vein_stub_mm: float = 0.0,
    wall_settings: dict | None = None,
    *,
    segmentation_source: Path | None = None,
    edt_device: str = "cpu",
) -> dict:
    """Run label adapter, coverage QC (recorded, not enforced), cleaning and wall synthesis.

    ``aorta_max_length_mm``: the ascending aorta follows the scan as in ``build.py --aorta-extent
    scan``: a planar cut at the longest length whose section (lumen plus wall) stays inside the
    border margin, at most this length from the valve plane (default: the wall model's 40 mm).
    ``caval_dir``: TotalSegmentator ``total`` output of the case; its superior and inferior vena
    cava fill the voxels that the (STACOM) label map leaves empty, so that a label map without
    caval classes gets real caval stubs (recorded in ``caval_labels``)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rec: dict = {"version": TARGET_VERSION, "case": str(case), "schema": schema, "timing_s": {}}
    source = segmentation_source if segmentation_source is not None else source_of(case, schema)
    vol, info = L.load_segmentation(source, schema)
    rec["files"] = info["files"]
    rec["native_spacing_mm"] = info["spacing_mm"]
    sch = L.SCHEMAS[schema]
    rec["missing_classes"] = [c.name for c in sch.missing]
    cov = L.input_coverage(vol, L.CoverageRules(), missing=sch.missing)
    rec["coverage"] = {
        "rejected": cov["rejected"],
        "reasons": cov["reasons"],
        "adaptations": cov["adaptations"],
        "structures": {
            k: {
                kk: v.get(kk)
                for kk in (
                    "present",
                    "volume_ml",
                    "min_clearance_mm",
                    "limiting_face",
                    "touches_border",
                    "stub_extent_mm",
                    "border_surface_fraction",
                )
            }
            for k, v in cov["structures"].items()
        },
    }
    if caval_dir is not None:
        vol, rec["caval_labels"] = add_cavae(vol, Path(caval_dir))
        rec["missing_classes"] = [m for m in rec["missing_classes"] if m not in ("SVC", "IVC")]
    rec["native_class_ml"] = {c.name: vol.class_volume_ml(c) for c in L.Canon if c != 0}
    rules = L.CoverageRules()
    if "laa_clip" in cov["adaptations"]:
        vol, rec["laa_clip"] = L.clip_appendage_tip(vol, rules.body_margin_mm)
    wall_params = W.WallParams(h_mm=h_mm)
    for key, value in (wall_settings or {}).items():
        if not hasattr(wall_params, key):
            raise ValueError(f"unknown wall setting {key!r}")
        setattr(wall_params, key, value)
    rec["wall_settings"] = dict(wall_settings or {})
    if cut_vein_mm:
        wall_params.cut_vein = float(cut_vein_mm)
    keep = None
    if aorta_max_length_mm:
        from . import aorta as AO

        margin = wall_params.border_margin_mm + wall_params.vessel_wall + 1.0
        measure, _ = AO.analyse_label_aorta(
            vol.data == int(L.Canon.AORTA),
            vol.data == int(L.Canon.LV),
            vol.spacing,
            vol.origin,
            vol.shape,
            h=1.0,
            margin_mm=margin,
            profile_to_mm=float(aorta_max_length_mm),
        )
        ext = measure.get("extent", {})
        info = {"max_length_mm": aorta_max_length_mm, "margin_mm": margin}
        if "length_disk_to_margin_mm" in ext:
            cut = min(float(aorta_max_length_mm), ext["length_disk_to_margin_mm"] + 2.5)
            wall_params.cut_aorta = max(cut, 20.0)
            wall_params.cut_cava = max(wall_params.cut_cava, wall_params.cut_aorta)
            keep = L.aorta_path_mask(vol, wall_params.cut_aorta + 15.0)
            info.update(
                cut_aorta_mm=wall_params.cut_aorta,
                length_disk_to_margin_mm=ext["length_disk_to_margin_mm"],
                centreline_length_mm=ext.get("length_total_mm"),
            )
        else:
            info["fallback"] = "aorta not measurable: " + str(measure.get("error"))
        rec["aorta_extent"] = info
    vol = L.crop_to_heart(vol, keep=keep)
    vol = L.resample_isotropic(vol, h_mm)
    vol, removed = L.clean_canonical(vol, edt_device=edt_device)
    rec["cleaning_removed_ml"] = removed
    rec["canonical_ml"] = {c.name: vol.class_volume_ml(c) for c in L.Canon if c != 0}
    rec["timing_s"]["labels"] = round(time.time() - t0, 1)
    t = time.time()
    model = W.synthesize(vol, wall_params, edt_device=edt_device)
    rec["timing_s"]["walls"] = round(time.time() - t, 1)
    orifices = {}
    for name, o in model.orifices.items():
        orifices[name] = {
            "centre": o.centre,
            "normal": o.normal,
            "u": o.u,
            "v": o.v,
            "hull2d": o.hull2d,
            "area_mm2": o.area_mm2,
            "contact_faces": o.contact_faces,
            "upstream": o.upstream,
            "downstream": o.downstream,
            "ring_label": o.ring_label,
        }
    rec.update(
        {
            "origin_ras_mm": vol.origin,
            "h_mm": h_mm,
            "shape": list(vol.shape),
            "orifices": orifices,
            "cuts": model.cuts,
            "stubs": model.stubs,
            "warnings": model.warnings,
            "walls_report": {
                k: v for k, v in model.report.items() if k not in ("cuts", "orifices", "stubs")
            },
            "blood_ml": model.report["blood_ml_by_chamber"],
            "tissue_ml": model.report["tissue_ml_by_label"],
        }
    )
    if min_vein_stub_mm > 0:
        rec["vein_extension"] = extend_vein_cuts(
            model.cuts,
            model.blood,
            model.tissue,
            vol.origin,
            h_mm,
            min_vein_stub_mm,
            wall_params.pv_wall,
            wall_params.border_margin_mm,
        )
    np.savez_compressed(
        out / "target.npz",
        canon=vol.data,
        blood=model.blood,
        tissue=model.tissue,
        stub_zone=model.stub_zone if model.stub_zone is not None else np.zeros(1, np.int16),
    )
    rec["timing_s"]["total"] = round(time.time() - t0, 1)
    with open(out / "target.json", "w") as fh:
        json.dump(_jsonable(rec), fh, indent=1)
    return rec


def extend_vein_cuts(
    cuts: list,
    blood: np.ndarray,
    tissue: np.ndarray,
    origin: np.ndarray,
    h: float,
    min_stub_mm: float,
    wall_mm: float,
    margin_mm: float,
) -> list:
    """Extend every pulmonary-vein cut whose labeled vessel ends earlier than ``min_stub_mm``
    beyond the atrial blood (``cut_distance_mm``) straight along the cut normal at the mouth's
    equivalent radius: blood voxels (left atrial channel) and a wall shell where the voxel is
    empty. The extension stays ``margin_mm`` inside the grid; it never overwrites other blood or
    tissue. ``cuts`` is updated in place (center moved, ``supported_mm``/``extrapolated_mm``)."""
    from . import walls as W

    shape = np.asarray(blood.shape)
    rec = []
    for cut in cuts:
        if cut.get("name") != "pulmonary_vein":
            continue
        have = float(cut.get("cut_distance_mm", 0.0))
        cut["supported_mm"] = have
        cut["extrapolated_mm"] = 0.0
        want = float(min_stub_mm) - have
        r = float(cut.get("equivalent_radius_mm", cut.get("lumen_radius_mm", 0.0)))
        entry = {
            "centre_mm": list(map(float, cut["centre_mm"])),
            "supported_mm": have,
            "stopped_by": cut.get("stopped_by"),
            "radius_mm": r,
            "extrapolated_mm": 0.0,
        }
        rec.append(entry)
        if want <= 0.5 or r <= 0:
            continue
        n = np.asarray(cut["normal"], float)
        n /= np.linalg.norm(n)
        c0 = np.asarray(cut["centre_mm"], float)
        # longest extension that keeps the end plane (radius plus wall) inside the border margin
        lim = margin_mm + wall_mm + 1.0
        ext = want
        while ext > 0:
            end = c0 + ext * n
            lo = (end - (r + wall_mm)) / h
            hi = (end + (r + wall_mm)) / h
            if (lo >= lim / h).all() and (hi <= shape - lim / h).all():
                break
            ext -= 1.0
        if ext < 1.0:
            entry["note"] = "no room inside the scan margin"
            continue
        # voxel centers of a box around the axis segment
        pts = np.stack([c0 + t * n for t in np.arange(0.0, ext + h, h)])
        lo = np.floor((pts.min(0) - (r + wall_mm)) / h).astype(int).clip(0)
        hi = np.ceil((pts.max(0) + (r + wall_mm)) / h).astype(int).clip(max=shape - 1)
        ii = np.stack(
            np.meshgrid(*[np.arange(a, b + 1) for a, b in zip(lo, hi, strict=True)], indexing="ij"),
            -1,
        ).reshape(-1, 3)
        rel = ii * h - c0
        s = rel @ n
        lat = np.linalg.norm(rel - s[:, None] * n, axis=1)
        ok = (s >= -0.5 * h) & (s <= ext)
        idx = tuple(ii[ok].T)
        free = (blood[idx] == 0) & (tissue[idx] == 0)
        lum = ok.copy()
        lum[ok] = free & (lat[ok] <= r)
        shell = ok.copy()
        shell[ok] = free & (lat[ok] > r) & (lat[ok] <= r + wall_mm)
        blood[tuple(ii[lum].T)] = W.CH_LA
        tissue[tuple(ii[shell].T)] = W.LAB_LA
        cut["centre_mm"] = list(map(float, c0 + ext * n))
        cut["cut_distance_mm"] = have + ext
        cut["extrapolated_mm"] = float(ext)
        entry["extrapolated_mm"] = float(ext)
        entry["new_centre_mm"] = cut["centre_mm"]
        entry["filled_blood_ml"] = float(lum.sum() * h**3 * 1e-3)
    return rec


def add_cavae(vol: L.LabelVolume, directory: Path):
    """Add TotalSegmentator's superior (62) and inferior (63) vena cava (``total.nii.gz`` of the
    case, same grid as the label volume) to the voxels of ``vol`` that are background."""
    nii = L.read_nifti(directory / "total.nii.gz")
    data, _sp, origin = L.reorient_ras(np.asarray(nii.data), nii.affine)
    if data.shape != vol.data.shape or not np.allclose(origin, vol.origin, atol=1e-3):
        raise ValueError("TotalSegmentator grid differs from the label grid")
    out = vol.data.copy()
    rec = {"source": str(directory / "total.nii.gz")}
    for value, canon in ((62, L.Canon.SVC), (63, L.Canon.IVC)):
        fill = (data == value) & (out == 0)
        out[fill] = int(canon)
        rec[canon.name + "_ml"] = float(fill.sum() * vol.voxel_volume_mm3() * 1e-3)
    return L.LabelVolume(out, vol.spacing.copy(), vol.origin.copy(), dict(vol.info)), rec


def mm_to_mesh(p_mm_ras: np.ndarray) -> np.ndarray:
    """RAS millimetres -> mesh frame (LPS, metres)."""
    return np.asarray(p_mm_ras, float) * LPS * 1e-3


def mesh_to_mm(p_m: np.ndarray) -> np.ndarray:
    return np.asarray(p_m, float) / (LPS * 1e-3)


def _fit_distance(mask, h, device, cuda):
    if not cuda or not mask.any() or mask.all():
        return signed_distance(mask, h)
    from . import edt_cuda

    # Exceed the box diagonal so no distances can be truncated.
    return edt_cuda.banded_signed_distance(mask, h, sum(mask.shape) * h, device=device)


def signed_distance(mask: np.ndarray, h: float) -> np.ndarray:
    """Signed distance (mm, negative inside) to the voxel-face surface of ``mask``."""
    if not mask.any():
        return np.full(mask.shape, 1e3, np.float32)
    d_out = ndi.distance_transform_edt(~mask, sampling=h)
    d_in = ndi.distance_transform_edt(mask, sampling=h)
    sd = np.where(mask, -(d_in - 0.5 * h), d_out - 0.5 * h)
    return sd.astype(np.float32)


# structure -> mask recipe on the cached arrays
STRUCTURES = ("LV", "RV", "LA", "RA", "AO", "PA", "LVMYO")


@dataclass
class Target:
    case: str
    meta: dict
    canon: np.ndarray
    blood: np.ndarray
    tissue: np.ndarray
    stub_zone: np.ndarray
    origin: np.ndarray  # RAS mm
    h: float
    _sdf: dict = field(default_factory=dict)

    @classmethod
    def load(cls, directory: Path) -> Target:
        directory = Path(directory)
        return cls.load_files(directory / "target.npz", directory / "target.json")

    @classmethod
    def load_files(cls, arrays_path: Path, metadata_path: Path) -> Target:
        """Read the matching cached array and metadata files."""
        meta = json.loads(Path(metadata_path).read_text())
        with np.load(arrays_path, allow_pickle=False) as z:
            return cls(
                str(meta["case"]),
                meta,
                z["canon"],
                z["blood"],
                z["tissue"],
                z["stub_zone"],
                np.asarray(meta["origin_ras_mm"], float),
                float(meta["h_mm"]),
            )

    # ---- grid <-> mesh frame --------------------------------------------------------
    def voxel_to_mesh(self, idx: np.ndarray) -> np.ndarray:
        """Voxel index (float) -> mesh frame (LPS, metres)."""
        return mm_to_mesh(np.asarray(idx, float) * self.h + self.origin)

    def mesh_to_voxel(self, p_m: np.ndarray) -> np.ndarray:
        return (mesh_to_mm(p_m) - self.origin) / self.h

    # ---- masks -----------------------------------------------------------------------
    def mask(self, name: str) -> np.ndarray:
        ch = {
            "LV": W.CH_LV,
            "RV": W.CH_RV,
            "LA": W.CH_LA,
            "RA": W.CH_RA,
            "AO": W.CH_AO,
            "PA": W.CH_PA,
        }
        if name in ch:
            return self.blood == ch[name]
        if name == "LVMYO":  # CT myocardium plus the LV blood: the LV complex inside the epicardium
            return (self.canon == int(L.Canon.LV_MYO)) | (self.blood == W.CH_LV)
        if name == "BODY":
            return (self.blood > 0) | (self.tissue > 0)
        if name == "LV_TISSUE_OWNER":
            return self.tissue == W.LAB_LV
        if name == "TISSUE_LV":
            return (self.tissue == W.LAB_LV) | (self.blood == W.CH_LV)
        raise KeyError(name)

    def fill_thin_cavity(self, name: str, min_mm: float, max_fraction: float = 0.06) -> dict:
        """Turn the parts of a blood pool thinner than ``min_mm`` into wall tissue (morphological
        opening with a ball of radius ``min_mm / 2``), in place, for the registration only. The
        surface walk of the conduction setup cannot cross a cavity sheet a few millimetres thick
        (the greedy walk stops at the point of the opposite sheet nearest to its target), so the
        template is not asked to reproduce one. Parts that touch another pool (orifice planes,
        vessel mouths) stay; the new tissue takes the label of the nearest tissue voxel. A radius
        that would remove more than ``max_fraction`` of the pool is reduced in steps of 0.5 mm.
        Returns the record (removed millilitres, radius used)."""
        m = self.mask(name)
        other = (self.blood > 0) & ~m
        near_other = ndi.binary_dilation(other, structure=np.ones((3, 3, 3), bool), iterations=2)
        vol = float(m.sum() * self.h**3 * 1e-3)
        r = 0.5 * float(min_mm)
        rec = {"pool": name, "requested_mm": float(min_mm), "pool_ml": vol, "removed_ml": 0.0}
        while r >= 1.0:
            rr = int(np.ceil(r / self.h))
            g = np.mgrid[-rr : rr + 1, -rr : rr + 1, -rr : rr + 1]
            ball = (g**2).sum(0) <= (r / self.h) ** 2
            thin = m & ~ndi.binary_opening(m, structure=ball) & ~near_other
            if thin.sum() * self.h**3 * 1e-3 <= max_fraction * vol:
                break
            r -= 0.5
        else:
            return rec | {"opening_radius_mm": 0.0}
        if r < 1.0 or not thin.any():
            return rec | {"opening_radius_mm": r if r >= 1.0 else 0.0}
        has_tissue = self.tissue > 0
        idx = ndi.distance_transform_edt(~has_tissue, return_distances=False, return_indices=True)
        lab = self.tissue[tuple(i[thin] for i in idx)]
        self.tissue[thin] = lab
        self.blood[thin] = 0
        self._sdf.clear()
        return rec | {"opening_radius_mm": r, "removed_ml": float(thin.sum() * self.h**3 * 1e-3)}

    def prepare_fit_distances(self, working: Target, device):
        """Compute the seven fit fields once. The RV opening changes some masks.

        Cache on the original grid only after checking equality. On CUDA use
        the existing exact transform before the optimizer starts, so its
        per-call memory statistics cannot reset the optimizer peak.
        """
        from . import edt_cuda

        cuda = str(device).startswith("cuda") and edt_cuda.cuda_available()
        for name in ("LV", "RV", "LA", "RA", "AO", "PA", "BODY"):
            mask = working.mask(name)
            same = self is working or np.array_equal(self.mask(name), mask)
            if same and name in self._sdf:
                working._sdf[name] = self._sdf[name]
            if name not in working._sdf:
                working._sdf[name] = _fit_distance(mask, self.h, device, cuda)
            if same:
                self._sdf[name] = working._sdf[name]
            elif name not in self._sdf:
                self._sdf[name] = _fit_distance(self.mask(name), self.h, device, cuda)

    def sdf(self, name: str) -> np.ndarray:
        if name not in self._sdf:
            self._sdf[name] = signed_distance(self.mask(name), self.h)
        return self._sdf[name]

    # ---- geometry --------------------------------------------------------------------
    def orifice(self, name: str) -> dict | None:
        o = self.meta["orifices"].get(name)
        if o is None:
            return None
        c = np.asarray(o["centre"], float) + self.origin
        n = np.asarray(o["normal"], float)
        u = np.asarray(o["u"], float)
        v = np.asarray(o["v"], float)
        return {
            "centre_m": mm_to_mesh(c),
            "normal": n * LPS,  # direction: component-wise flip (rotation by 180 deg about z)
            "u": u * LPS,
            "v": v * LPS,
            "hull2d_mm": np.asarray(o["hull2d"], float),
            "area_mm2": o["area_mm2"],
        }

    def centroid_m(self, name: str) -> np.ndarray:
        idx = np.argwhere(self.mask(name))
        return self.voxel_to_mesh(idx.mean(0))

    def wall_surface_points(self, name: str, stride: int = 1) -> np.ndarray:
        """Voxel centers (mesh frame, m) of the pool ``name`` that touch tissue (the walls)."""
        m = self.mask(name)
        tissue = (self.tissue > 0) & ~m
        near = ndi.binary_dilation(tissue, structure=ndi.generate_binary_structure(3, 1)) & m
        idx = np.argwhere(near)
        if stride > 1:
            idx = idx[:: int(stride)]
        return self.voxel_to_mesh(idx)


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description="Build the cached morph target of one case.")
    ap.add_argument("--case", required=True)
    ap.add_argument("--schema", choices=sorted(L.SCHEMAS), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--aorta-max-length-mm", type=float, default=None)
    ap.add_argument("--caval-dir", default=None)
    ap.add_argument("--segmentation-source", type=Path, default=None)
    ap.add_argument("--cut-vein-mm", type=float, default=None)
    ap.add_argument("--min-vein-stub-mm", type=float, default=0.0)
    ap.add_argument(
        "--wall-set",
        nargs="*",
        default=[],
        help="WallParams overrides, name=value (Python literal), e.g. the end-tube settings",
    )
    a = ap.parse_args(argv)
    import ast

    settings = {k: ast.literal_eval(v) for k, v in (kv.split("=", 1) for kv in a.wall_set)}
    rec = build_target(
        a.case,
        a.schema,
        Path(a.out),
        aorta_max_length_mm=a.aorta_max_length_mm,
        caval_dir=a.caval_dir,
        cut_vein_mm=a.cut_vein_mm,
        min_vein_stub_mm=a.min_vein_stub_mm,
        wall_settings=settings,
        segmentation_source=a.segmentation_source,
    )
    print(json.dumps({k: rec[k] for k in ("case", "timing_s", "blood_ml")}))


if __name__ == "__main__":
    main()
