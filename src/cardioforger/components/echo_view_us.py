"""Per-pixel records of an echo-view plane for the ultrasound property layers.

``plane_record`` saves, per view, small arrays that the layers (``echo_view_us_layers``) read:

- ``classes`` (T, H, W) uint16: the part id of the scene on every pixel of the fan image (the
  painted plane, ``echo_view_slab``) at every cine frame;
- ``fibre_angle_deg`` (T, H, W) float16: the angle between the myocardial fiber and the beam
  (0 to 90 degrees; the beam is the line from the point to the probe apex, the direction the
  simulator's anisotropy uses) on myocardium pixels, NaN elsewhere;
- ``fibre_inplane`` (T, H, W) float16: the length of the fiber's component in the image plane over
  its length (1: in the plane, 0: normal to it), NaN where there is no fiber;
- ``lead_in_ids`` (T, 0) uint16 and ``lead_in_length_m`` 0: there is no beam before the picture
  (the pressed probe rests on the deformed skin, ``echo_view_press``); kept empty for the reader.

The fiber is that of the mesh element at the pixel (nearest myocardial element centroid within
``REACH_M``), carried to the frame by the element deformation gradient with the simulator's own
transport (``cardioforger.imaging.us.anisotropy.transport_fibre`` from ``parts.fibre_reference`` and
``parts.reference_gradient``).
"""

import numpy as np

from cardioforger.components import echo_view_planes as ev

REACH_M = 0.004
MYOCARDIUM = ("ventricular myocardium", "atrial myocardium", "papillary muscle, trabeculae")


class FibreField:
    """Unit fibers of the myocardial elements carried to a frame."""

    def __init__(self, query):
        import torch

        parts = query.prepared.parts
        self.query = query
        self.torch = torch
        classes = [ev.CLASS_INDEX[n] for n in MYOCARDIUM]
        pids = [int(p) for p in query.parts if int(query.lut[int(p)]) in classes]
        labels = parts.labels.cpu().numpy()
        select = np.flatnonzero(np.isin(labels, pids))
        if parts.fibre_reference is None or parts.reference_gradient is None:
            raise ValueError("the scene's parts carry no reference fibre and gradient")
        self.cells = parts.cells.cpu()[select].long()
        self.fibre0 = parts.fibre_reference.cpu()[select].double()
        self.gradient = parts.reference_gradient.cpu()[select].double()
        self.cache = {}

    def tree(self, phase):
        from scipy.spatial import cKDTree

        from cardioforger.imaging.us import anisotropy

        if phase not in self.cache:
            torch = self.torch
            positions = torch.as_tensor(np.asarray(self.query.frames[phase].positions_m, float))
            fibre = anisotropy.transport_fibre(positions, self.cells, self.gradient, self.fibre0)
            centre = positions[self.cells].mean(1).numpy()
            self.cache[phase] = (cKDTree(centre), fibre.numpy())
        return self.cache[phase]

    def at(self, phase, points):
        """``(unit fiber (n, 3), found (n,))`` at world ``points`` for cine frame ``phase``."""
        tree, fibre = self.tree(phase)
        distance, index = tree.query(points, distance_upper_bound=REACH_M)
        found = np.isfinite(distance)
        out = np.zeros((len(points), 3))
        out[found] = fibre[index[found]]
        return out, found & (np.linalg.norm(out, axis=1) > 0.5)


def fibre_maps(vol, probe, field, X, Z, phase, ids):
    """``(angle deg, in-plane fraction)`` per pixel of ``ids`` (part ids on the pixels)."""
    classes = [ev.CLASS_INDEX[n] for n in MYOCARDIUM]
    myo = np.isin(vol.lut[ids], classes)
    angle = np.full(ids.shape, np.nan, np.float32)
    inplane = np.full(ids.shape, np.nan, np.float32)
    if myo.any():
        points = probe.point(X, Z)[myo]
        fibre, found = field.at(phase, points)
        beam = probe.origin - points
        beam /= np.linalg.norm(beam, axis=1, keepdims=True)
        a = np.degrees(np.arccos(np.clip(np.abs((fibre * beam).sum(1)), 0, 1)))
        plane = np.hypot(fibre @ probe.lateral, fibre @ probe.axis)
        a[~found] = np.nan
        plane[~found] = np.nan
        angle[myo], inplane[myo] = a, plane
    return angle, inplane


def plane_record(vol, probes, field, X, Z, path, query, info, arrays_out=None):
    """Save the per-pixel part ids and fiber maps of every frame of a view to ``path`` (npz) and
    return the record of what was saved; ``arrays_out`` (a dict) also receives the arrays."""
    ids, angle, inplane = [], [], []
    for t in range(vol.phases):
        i = vol.ids(t, probes[t].point(X, Z)).astype(np.uint16)
        a, f = fibre_maps(vol, probes[t], field, X, Z, t, i)
        ids.append(i)
        angle.append(a.astype(np.float16))
        inplane.append(f.astype(np.float16))
    arrays = dict(
        lead_in_ids=np.zeros((vol.phases, 0), np.uint16),
        lead_in_length_m=np.float32(0.0),
        classes=np.stack(ids),
        fibre_angle_deg=np.stack(angle),
        fibre_inplane=np.stack(inplane),
        pixel_m=np.float32(X[0, 1] - X[0, 0]),
        x_m=X[0].astype(np.float32),
        z_m=Z[:, 0].astype(np.float32),
        times_s=np.asarray(vol.times, np.float32),
    )
    np.savez_compressed(path, **arrays)
    if arrays_out is not None:
        arrays_out.update(arrays)
    return {
        "file": path.name,
        "arrays": [
            "classes",
            "fibre_angle_deg",
            "fibre_inplane",
            "lead_in_ids",
            "lead_in_length_m",
            "pixel_m",
            "x_m",
            "z_m",
            "times_s",
        ],
        "fibre": "nearest myocardial element centroid within "
        f"{1000 * REACH_M:g} mm, transported by us.anisotropy.transport_fibre",
        "beam": "from the pixel to the probe apex",
    }
