"""Exact saved shell closeups with optional native attachment neighborhoods.

Only normals and actor visibility change: no smoothing, registration, annulus
fit, interpolation or geometry transformation beyond metres to millimetres.
"""

import numpy as np

# Earlier render_shell_valves.py leaflet palette.
LEAFLET_PALETTE = np.rint(
    np.array([[0.86, 0.62, 0.45], [0.55, 0.72, 0.58], [0.50, 0.62, 0.80]]) * 255
).astype(np.uint8)
LUMEN_PROXY_COLORS = {
    34: "#8293a3",
    35: "#768fa7",
    36: "#899caa",
    37: "#8c9eaf",
    39: "#9daab5",
}


def _connectivity(indices):
    return np.column_stack((np.full(len(indices), indices.shape[1]), indices)).ravel()


def _normals(mesh, triangles):
    """Refresh normals on unchanged points/topology, without a mesh filter."""
    corners = mesh.points[triangles]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    length = np.linalg.norm(normal, axis=1)
    np.divide(normal, length[:, None], out=normal, where=length[:, None] > 0)
    mesh.cell_data["Normals"] = normal
    mesh.cell_data.active_normals_name = "Normals"
    points = np.zeros_like(mesh.points)
    for column in range(3):
        np.add.at(points, triangles[:, column], normal)
    length = np.linalg.norm(points, axis=1)
    np.divide(points, length[:, None], out=points, where=length[:, None] > 0)
    mesh.point_data["Normals"] = points
    mesh.point_data.active_normals_name = "Normals"


def top_camera(metadata, arrays, valve):
    """Look down the saved support plane; move only the camera, never geometry."""
    index = metadata["valve_context"].get("camera_reference_frame", 0)
    points = arrays[f"frame/{index}/valve_{valve}_position_m"] * 1000
    fixed = points[arrays[f"valve_context/{valve}/fixed_indices"]]
    center = fixed.mean(axis=0)
    plane = fixed if len(fixed) >= 3 and np.linalg.matrix_rank(fixed - center) >= 2 else points
    _, _, basis = np.linalg.svd(plane - plane.mean(axis=0), full_matrices=False)
    normal = basis[-1]
    # Aortic: look from the outflow side; mitral: from the atrial side.
    toward = points.mean(axis=0) - center
    if valve == "mitral":
        toward = -toward
    if np.dot(normal, toward) < 0:
        normal = -normal
    up = basis[0]
    up -= normal * np.dot(up, normal)
    up /= np.linalg.norm(up)
    side = metadata["valve_context"]["cameras"][valve]
    return {
        "position": (center + normal * 100).tolist(),
        "focal_point": center.tolist(),
        "up": up.tolist(),
        "parallel_scale": side["parallel_scale"],
        "parallel_projection": True,
    }


class ValveCloseupPanel:
    """Persistent actors in the caller-selected viewport; one fixed metric camera.

    ``update(index)`` uses the native bundle frame index and toggles only the
    prepared native anatomy neighborhood with ``valve_attachment_context``.
    Fixed vertices are model supports, not a measured native annulus contour.
    """

    def __init__(self, plotter, metadata, arrays, recipe, valve, *, view="side"):
        if valve not in ("aortic", "mitral"):
            raise ValueError("Valve closeups support aortic or mitral")
        if view not in ("side", "top"):
            raise ValueError("Valve closeup view must be side or top")
        import pyvista as pv

        self.view = view
        self.plotter, self.arrays, self.recipe, self.valve = plotter, arrays, recipe, valve
        if hasattr(plotter, "renderer"):
            plotter.renderer.SetTwoSidedLighting(True)
        key = f"valve_context/{valve}"
        self.rounded_root = valve == "aortic" and bool(
            metadata["valve_context"].get("rounded_aortic_root")
        )
        self.fixed_indices = arrays[f"{key}/fixed_indices"]
        self.triangles = arrays[f"frame/0/valve_{valve}_triangles"].copy()
        points = arrays[f"frame/0/valve_{valve}_position_m"] * 1000
        self.mesh = pv.PolyData(points.copy(), _connectivity(self.triangles))
        self.mesh.cell_data["leaflet_rgb"] = LEAFLET_PALETTE[arrays[f"{key}/leaflet_ids"]]
        _normals(self.mesh, self.triangles)
        self.valve_actor = plotter.add_mesh(
            self.mesh,
            scalars="leaflet_rgb",
            rgb=True,
            show_scalar_bar=False,
            show_edges=not self.rounded_root,
            edge_color="#39434b",
            line_width=0.35,
            lighting=True,
            culling=False,
            smooth_shading=False,
            ambient=0.3,
            diffuse=0.7,
        )
        self.fixed_mesh = pv.PolyData(points[self.fixed_indices].copy())
        self.fixed_actor = plotter.add_mesh(
            self.fixed_mesh, color="#00dce5", point_size=5, render_points_as_spheres=True
        )
        self.root_mesh = self.root_actor = self.root_ring_mesh = self.root_ring_actor = None
        if self.rounded_root:
            self.root_triangles = arrays[f"{key}/root_triangles"].copy()
            self.root_inlet_ids = arrays[f"{key}/root_inlet_vertex_ids"].copy()
            root_points = arrays["frame/0/valve_context_aortic_root_position_mm"]
            self.root_mesh = pv.PolyData(root_points.copy(), _connectivity(self.root_triangles))
            _normals(self.root_mesh, self.root_triangles)
            self.root_actor = plotter.add_mesh(
                self.root_mesh,
                color="#9ab4ca",
                opacity=0.35,
                lighting=True,
                culling=False,
                smooth_shading=False,
                ambient=0.5,
                diffuse=0.5,
            )
            ring_edges = np.column_stack(
                (
                    np.arange(len(self.root_inlet_ids)),
                    np.roll(np.arange(len(self.root_inlet_ids)), -1),
                )
            )
            self.root_ring_mesh = pv.PolyData(
                root_points[self.root_inlet_ids].copy(), lines=_connectivity(ring_edges)
            )
            self.root_ring_actor = plotter.add_mesh(
                self.root_ring_mesh, color="#f0ca79", line_width=2, lighting=False
            )
            # Use saved normals for rounded presentation; never move/smooth nodes.
            for actor in (self.valve_actor, self.root_actor):
                actor.GetProperty().SetInterpolationToPhong()
        self.native_wall_mesh = self.native_wall_actor = None
        if f"{key}/native_wall_triangles" in arrays:
            self.native_wall_triangles = arrays[f"{key}/native_wall_triangles"].copy()
            if len(self.native_wall_triangles):
                self.native_wall_mesh = pv.PolyData(
                    arrays[f"frame/0/native_wall_{valve}_position_m"].copy() * 1000,
                    _connectivity(self.native_wall_triangles),
                )
                _normals(self.native_wall_mesh, self.native_wall_triangles)
                self.native_wall_actor = plotter.add_mesh(
                    self.native_wall_mesh,
                    color="#9ab4ca",
                    opacity=0.35,
                    lighting=True,
                    culling=False,
                    smooth_shading=False,
                )
        self.context_parts = []
        triangles, labels = arrays[f"{key}/context_triangles"], arrays[f"{key}/context_labels"]
        proxy = np.isin(labels, list(LUMEN_PROXY_COLORS))
        regions = metadata.get("region_colors", {})
        for is_proxy, opacity in ((False, 0.25), (True, 0.15)):
            keep = proxy == is_proxy
            if not np.any(keep):
                continue
            global_ids, inverse = np.unique(triangles[keep], return_inverse=True)
            local_triangles = inverse.reshape(-1, 3)
            mesh = pv.PolyData(
                arrays["frame/0/position_mm"][global_ids].copy(),
                _connectivity(local_triangles),
            )
            colors = [
                pv.Color(
                    LUMEN_PROXY_COLORS[int(label)]
                    if is_proxy
                    else regions.get(str(int(label)), "#bd9d9d")
                ).int_rgb
                for label in labels[keep]
            ]
            mesh.cell_data["context_rgb"] = np.asarray(colors, dtype=np.uint8)
            _normals(mesh, local_triangles)
            actor = plotter.add_mesh(
                mesh,
                scalars="context_rgb",
                rgb=True,
                show_scalar_bar=False,
                opacity=opacity,
                lighting=True,
                culling=False,
            )
            self.context_parts.append((global_ids, local_triangles, mesh, actor))
        self.chord_mesh, self.chord_actor = None, None
        if f"{key}/chord_edges" in arrays and len(arrays[f"{key}/chord_edges"]):
            endpoints = arrays[f"frame/0/valve_context_{valve}_chord_points_mm"]
            self.chord_mesh = pv.PolyData(
                endpoints.copy(), lines=_connectivity(arrays[f"{key}/chord_edges"])
            )
            self.chord_actor = plotter.add_mesh(
                self.chord_mesh, color="#c0cad5", line_width=1.5, lighting=False
            )
        plotter.add_text(
            f"{valve.upper()} · {view.upper()}",
            position="upper_left",
            font_size=10,
            color="#e0e7ee",
        )
        camera = (
            top_camera(metadata, arrays, valve)
            if view == "top"
            else metadata["valve_context"]["cameras"][valve]
        )
        plotter.camera_position = (camera["position"], camera["focal_point"], camera["up"])
        plotter.camera.parallel_projection = True
        plotter.camera.parallel_scale = camera["parallel_scale"]
        plotter.reset_camera_clipping_range()
        self.update(0)

    @property
    def context_actors(self):
        """Only native neighborhood actors, for UI visibility inspection."""
        native = tuple(part[3] for part in self.context_parts)
        wall = () if self.native_wall_actor is None else (self.native_wall_actor,)
        return (
            native
            + wall
            + (() if self.root_actor is None else (self.root_actor, self.root_ring_actor))
        )

    def update(self, index):
        """Move existing actors to the exact saved frame; keep the camera fixed."""
        if not isinstance(index, (int, np.integer)) or not 0 <= index < len(
            self.arrays["frame_times_s"]
        ):
            raise ValueError("Valve closeup needs a native frame index")
        prefix = f"frame/{index}"
        triangles = self.arrays[f"{prefix}/valve_{self.valve}_triangles"]
        if not np.array_equal(triangles, self.triangles):
            raise ValueError("Saved valve topology changed between frames")
        points = self.arrays[f"{prefix}/valve_{self.valve}_position_m"] * 1000
        self.mesh.points = points.copy()
        _normals(self.mesh, self.triangles)
        self.fixed_mesh.points = points[self.fixed_indices].copy()
        for global_ids, local_triangles, mesh, actor in self.context_parts:
            mesh.points = self.arrays[f"{prefix}/position_mm"][global_ids].copy()
            _normals(mesh, local_triangles)
            actor.SetVisibility(bool(self.recipe.get("valve_attachment_context", True)))
        if self.native_wall_mesh is not None:
            self.native_wall_mesh.points = (
                self.arrays[f"{prefix}/native_wall_{self.valve}_position_m"].copy() * 1000
            )
            _normals(self.native_wall_mesh, self.native_wall_triangles)
            self.native_wall_actor.SetVisibility(
                bool(self.recipe.get("valve_attachment_context", True))
            )
        if self.root_mesh is not None:
            root_points = self.arrays[f"{prefix}/valve_context_aortic_root_position_mm"]
            self.root_mesh.points = root_points.copy()
            _normals(self.root_mesh, self.root_triangles)
            self.root_ring_mesh.points = root_points[self.root_inlet_ids].copy()
            visible = bool(self.recipe.get("valve_attachment_context", True))
            self.root_actor.SetVisibility(visible)
            self.root_ring_actor.SetVisibility(visible)
        if self.chord_mesh is not None:
            self.chord_mesh.points = self.arrays[
                f"{prefix}/valve_context_{self.valve}_chord_points_mm"
            ].copy()
        self.index = int(index)
        self.time_s = float(self.arrays["frame_times_s"][index])
        return {"time_s": self.time_s, "index": self.index}
