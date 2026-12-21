"""Generate an anatomical His-Purkinje network and write a prepared EP copy.

The network is built from a versioned JSON config (``electrical/configs/conduction_*.json``)
and the prepared mechanics case, never from node numbers, so the same config applies to
another prepared heart:

* **Anatomical points** use the LV frame of :class:`VentricularCoordinates` (height 0 apex
  .. 1 mitral centroid, angle from the septal direction, positive anterior), the chamber
  and the wall (septal/free), and are snapped to that chamber's endocardial surface.
* **Branches** (His bundle, bundle branches, fascicles, moderator band) follow anatomical
  waypoints along the endocardium; a branch that starts in the other chamber crosses the
  septum as an insulated intramural segment, and ``free_running`` branches (moderator
  band, false tendons) cross the cavity in a straight line.
* **Distal network**: junction sites spread evenly over the allowed endocardium (up to a
  maximum height; bases and outflow tracts excluded) are joined to seeds along the
  fascicles and RV branches by endocardial shortest paths, each seed starting with its
  own His-to-seed time (after Camps et al. 2023). The union of the paths is a forest, so
  every site is reached geodesically from its earliest seed at the distal velocity.
* **Junctions** (PMJs) sit at those sites; each couples its cable node through ``1/R`` to
  the endocardial tissue nodes within a radius.

Segment classes carry their own radius, conduction velocity and junction policy. A
class conductivity follows from its target velocity through a measured bench
calibration of velocity against ``sigma * a`` recorded in the config, so a velocity or
a radius is a config change. Branches can be disabled (bundle-branch or
fascicular block). The prepared copy removes the ventricular rows of the stimulus table
(the network now activates the ventricles; atrial rows are unchanged), stores the network
in ``conduction-system.npz`` and records the config in the manifest's
``activation_sequence`` block, so checkpoint forks need ``--allow-activation-sequence-change``.
"""

import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from cardioforger.core.hashing import file_sha256
from cardioforger.electrical.activation import (
    CAVITY_SURFACES,
    VentricularCoordinates,
)
from cardioforger.electrical.purkinje import CLASS_NAMES, NETWORK_FILE

SCHEMA = 1


def class_conductivity(segment, calibration):
    """Intracellular conductivity (S/m) giving the class velocity at its radius.

    For an isolated cable the velocity depends on ``sigma * a`` only (bench: identical
    for 0.05-0.2 mm radii). ``calibration["points"]`` holds measured
    ``[sigma * a (S/m * mm), CV (m/s)]`` pairs at the network spacing; the velocity is
    interpolated in log-log (no extrapolation).
    """
    table = np.array(sorted(calibration["points"]), dtype=np.float64)
    target = segment["conduction_velocity_m_s"]
    if not table[0, 1] <= target <= table[-1, 1]:
        raise ValueError(f"Velocity {target} m/s outside the calibrated range {table[[0, -1], 1]}")
    product = np.exp(np.interp(np.log(target), np.log(table[:, 1]), np.log(table[:, 0])))
    return float(product / segment["radius_mm"])


def assemble_network(points_mm, edges, edge_radius_mm, edge_conductivity, membrane_capacitance):
    """Edge axial conductances (S) and nodal membrane capacitances (F) of a cable graph."""
    points_mm = np.asarray(points_mm, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.int64)
    length_m = np.linalg.norm(points_mm[edges[:, 0]] - points_mm[edges[:, 1]], axis=1) * 1e-3
    if (length_m <= 0).any():
        raise ValueError("Purkinje edges need positive length")
    radius_m = np.asarray(edge_radius_mm, dtype=np.float64) * 1e-3
    conductance = np.asarray(edge_conductivity) * math.pi * radius_m**2 / length_m
    half_area = math.pi * radius_m * length_m  # half the lateral area 2 pi a L per end
    capacitance = membrane_capacitance * (
        np.bincount(edges[:, 0], half_area, minlength=len(points_mm))
        + np.bincount(edges[:, 1], half_area, minlength=len(points_mm))
    )
    if (capacitance <= 0).any():
        raise ValueError("Every Purkinje node must belong to an edge")
    return conductance, capacitance, length_m


def write_network(
    output,
    *,
    points_mm,
    edges,
    edge_class,
    node_class,
    classes,
    calibration,
    membrane_capacitance,
    links,
    stimulus_nodes,
    junction_nodes,
):
    """Write ``conduction-system.npz``; returns its sha256 and summary counts."""
    edge_class = np.asarray(edge_class)
    radius = np.array([classes[CLASS_NAMES[c]]["radius_mm"] for c in edge_class])
    sigma = np.array([class_conductivity(classes[CLASS_NAMES[c]], calibration) for c in edge_class])
    conductance, capacitance, length_m = assemble_network(
        points_mm, edges, radius, sigma, membrane_capacitance
    )
    link_purkinje, link_tissue, link_conductance = links
    path = Path(output) / NETWORK_FILE
    np.savez(
        path,
        points_mm=np.asarray(points_mm, dtype=np.float64),
        edges=np.asarray(edges, dtype=np.int64),
        edge_class=edge_class.astype(np.int8),
        node_class=np.asarray(node_class, dtype=np.int8),
        edge_conductance_s=conductance,
        capacitance_f=capacitance,
        link_purkinje=np.asarray(link_purkinje, dtype=np.int64),
        link_tissue=np.asarray(link_tissue, dtype=np.int64),
        link_conductance_s=np.asarray(link_conductance, dtype=np.float64),
        stimulus_nodes=np.asarray(stimulus_nodes, dtype=np.int64),
        junction_nodes=np.asarray(junction_nodes, dtype=np.int64),
    )
    lengths = {
        CLASS_NAMES[c]: round(float(length_m[edge_class == c].sum() * 1e3), 1)
        for c in np.unique(edge_class)
    }
    return file_sha256(path), {
        "nodes": len(points_mm),
        "edges": len(edges),
        "junctions": len(junction_nodes),
        "junction_tissue_links": len(link_tissue),
        "length_mm_by_class": lengths,
        "conductivity_s_per_m_by_class": {
            name: round(class_conductivity(spec, calibration), 6) for name, spec in classes.items()
        },
    }


def junction_links(
    junction_nodes, junction_points_mm, tissue_points_mm, candidates, radius_mm, resistance_ohm
):
    """Each junction couples to the candidate tissue nodes within ``radius_mm`` (else nearest).

    The junction conductance ``1/R`` is split equally over its tissue nodes.
    """
    candidates = np.asarray(candidates)
    tree = cKDTree(np.asarray(tissue_points_mm)[candidates])
    purkinje, tissue, conductance = [], [], []
    for node, point in zip(junction_nodes, junction_points_mm, strict=True):
        near = tree.query_ball_point(point, radius_mm)
        if not near:
            near = [int(tree.query(point)[1])]
        purkinje.extend([int(node)] * len(near))
        tissue.extend(candidates[near].tolist())
        conductance.extend([1.0 / resistance_ohm / len(near)] * len(near))
    return np.array(purkinje), np.array(tissue), np.array(conductance)


CLASS_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
CHAMBER_SURFACE_SAMPLES = 8
SURFACE_GAP_MM = 2.0


def _unit(vector):
    norm = np.linalg.norm(vector)
    if norm == 0:
        raise ValueError("Zero direction in network geometry")
    return vector / norm


def resample(points, spacing_mm):
    """Uniform arc-length resampling of a polyline, keeping both ends."""
    points = np.asarray(points, dtype=np.float64)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if arc[-1] == 0:
        return points[:1]
    count = max(int(np.ceil(arc[-1] / spacing_mm)), 1)
    target = np.linspace(0, arc[-1], count + 1)
    return np.column_stack([np.interp(target, arc, points[:, k]) for k in range(3)])


class EndocardialSurface:
    """Dense samples of one ventricular cavity surface where it lines myocardium.

    Samples farther than ``contact_mm`` from ventricular EP nodes (valve orifice caps,
    open boundaries) are dropped. ``project`` moves a point onto the plane of the
    nearest sample's triangle, so walks are smooth below the sample spacing.
    """

    def __init__(self, case_npz, coordinates, chamber, contact_mm, septal_mm, seed=0):
        case = np.load(case_npz)
        nodes = case["original_nodes"] * 1000.0
        triangles = case["triangles"][case["surface_ids"] == CAVITY_SURFACES[chamber]]
        corners = nodes[triangles]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        weights = np.random.default_rng(seed).dirichlet(
            [1, 1, 1], (len(triangles), CHAMBER_SURFACE_SAMPLES)
        )
        samples = (weights[..., None] * corners[:, None]).sum(2).reshape(-1, 3)
        owner = np.repeat(np.arange(len(triangles)), CHAMBER_SURFACE_SAMPLES)
        tissue = cKDTree(coordinates.points)
        keep = tissue.query(samples)[0] <= contact_mm
        self.chamber = chamber
        self.coordinates = coordinates
        self.points = samples[keep]
        self.normals = normals[owner[keep]]
        self.tree = cKDTree(self.points)
        self.height = coordinates.height_of(self.points)
        self.angle_deg = self.angle_of(self.points)
        other = "RV" if chamber == "LV" else "LV"
        self.septal = coordinates.cavity_trees[other].query(self.points)[0] <= septal_mm

    def angle_of(self, points):
        c = self.coordinates
        relative = np.asarray(points) - c.apex
        radial = relative - np.outer(relative @ c.axis, c.axis)
        return np.degrees(np.arctan2(radial @ c.across, radial @ c.septal))

    def project(self, point):
        index = self.tree.query(point)[1]
        normal = self.normals[index]
        return point - ((point - self.points[index]) @ normal) * normal, normal, index

    def locate(self, wall, height, angle_deg):
        """Surface sample nearest to an anatomical (height, angle) on the given wall."""
        mask = self.septal if wall == "septal" else ~self.septal
        candidates = np.flatnonzero(mask)
        if not len(candidates):
            raise ValueError(f"No {self.chamber} {wall} endocardium")
        dh = (self.height[candidates] - height) * self.coordinates.length_mm
        da = np.radians((self.angle_deg[candidates] - angle_deg + 180) % 360 - 180) * 25.0
        return self.points[candidates[np.argmin(np.hypot(dh, da))]]

    def walk(self, start, target, spacing_mm):
        """Step along the surface toward ``target`` (greedy geodesic), then resample."""
        points, current = [np.asarray(start, float)], np.asarray(start, float)
        limit = int(4 * np.linalg.norm(target - start) / spacing_mm) + 10
        for _ in range(limit):
            if np.linalg.norm(target - current) <= spacing_mm:
                break
            _, normal, _ = self.project(current)
            direction = target - current
            direction = _unit(direction - (direction @ normal) * normal)
            current = self.project(current + spacing_mm * direction)[0]
            points.append(current)
        else:
            raise ValueError(f"Surface walk on the {self.chamber} did not reach its target")
        points.append(np.asarray(target, float))
        return resample(points, spacing_mm)


class NetworkBuilder:
    """Cable nodes, edges and per-node labels grown branch by branch."""

    def __init__(self, spacing_mm):
        self.spacing_mm = spacing_mm
        self.points, self.node_class, self.edges, self.edge_class = [], [], [], []
        self.branch_of = []
        self.branches = {}

    def add_polyline(self, name, points, cls, parent_node=None):
        """Append points (excluding the parent's node) and chain them with edges."""
        ids = []
        previous = parent_node
        for point in points:
            ids.append(len(self.points))
            self.points.append(np.asarray(point, float))
            self.node_class.append(CLASS_INDEX[cls])
            self.branch_of.append(name)
            if previous is not None:
                self.edges.append((previous, ids[-1]))
                self.edge_class.append(CLASS_INDEX[cls])
            previous = ids[-1]
        self.branches.setdefault(name, []).extend(ids)
        return ids

    def arrays(self):
        return (
            np.array(self.points),
            np.array(self.edges, dtype=np.int64),
            np.array(self.edge_class, dtype=np.int8),
            np.array(self.node_class, dtype=np.int8),
        )


def _anatomical(point, surfaces):
    return surfaces[point["chamber"]].locate(point["wall"], point["height"], point["angle_deg"])


def build_branch(builder, branch, surfaces, spacing_mm):
    """Waypoints along the endocardium; chamber changes cross the septum straight."""
    parent = branch.get("parent")
    if parent is None:
        start = _anatomical(branch["waypoints"][0], surfaces)
        chamber = branch["waypoints"][0]["chamber"]
        waypoints = branch["waypoints"][1:]
        parent_node = None
        path = [start]
    else:
        ids = builder.branches[parent]
        fraction = branch.get("attach", 1.0)
        parent_node = ids[min(round(fraction * (len(ids) - 1)), len(ids) - 1)]
        start = builder.points[parent_node]
        chamber = None
        waypoints = branch["waypoints"]
        path = [start]
    for waypoint in waypoints:
        target = _anatomical(waypoint, surfaces)
        straight = branch.get("route") == "straight" or waypoint["chamber"] != chamber
        if straight:
            segment = resample([path[-1], target], spacing_mm)
        else:
            segment = surfaces[chamber].walk(path[-1], target, spacing_mm)
        path.extend(segment[1:])
        chamber = waypoint["chamber"]
    path = np.array(path)
    if parent_node is not None:
        path = path[1:]
    return builder.add_polyline(branch["name"], path, branch["class"], parent_node)


def surface_graph(surface, spacing_mm, max_height, walls):
    """Endocardial nodes about ``spacing_mm`` apart in the allowed region, with edges."""
    from scipy.sparse import coo_matrix

    wall = np.where(surface.septal, "septal", "free")
    keep = np.flatnonzero((surface.height <= max_height) & np.isin(wall, list(walls)))
    keys = np.floor(surface.points[keep] / spacing_mm).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    nodes = surface.points[keep[np.sort(first)]]
    pairs = cKDTree(nodes).query_pairs(1.8 * spacing_mm, output_type="ndarray")
    length = np.linalg.norm(nodes[pairs[:, 0]] - nodes[pairs[:, 1]], axis=1)
    graph = coo_matrix((length, (pairs[:, 0], pairs[:, 1])), shape=(len(nodes),) * 2)
    return nodes, (graph + graph.T).tocsr()


def _smooth(points, surface, iterations=3):
    """Light Laplacian smoothing of a graph path (ends fixed), kept on the surface."""
    points = np.array(points, dtype=np.float64)
    for _ in range(iterations):
        if len(points) < 3:
            break
        points[1:-1] = 0.25 * points[:-2] + 0.5 * points[1:-1] + 0.25 * points[2:]
        points[1:-1] = [surface.project(p)[0] for p in points[1:-1]]
    return points


def distal_network(builder, block, surface, config, proximal_times):
    """Shortest-path Purkinje network on one endocardium (after Camps et al. 2023).

    Junction sites are spread ``junction_spacing_mm`` apart over the allowed endocardium
    (``max_height``, ``walls``). Every site is reached from the seeds (points along the
    named proximal branches) by the endocardial shortest path, where a seed starts with
    its own His-to-seed conduction time; the union of these paths is the distal network
    (a forest rooted at the seeds), so each site is activated by its geodesically
    nearest seed at the distal velocity. Returns the junction node ids and a summary.
    """
    from scipy.sparse import bmat, coo_matrix
    from scipy.sparse.csgraph import dijkstra

    spacing = config["spacing_mm"]
    walls = block.get("walls", ("septal", "free"))
    nodes, graph = surface_graph(surface, block["graph_spacing_mm"], block["max_height"], walls)
    speed = config["classes"]["distal"]["conduction_velocity_m_s"]  # mm per ms
    tree = cKDTree(nodes)
    seeds, offsets, attach = [], [], []
    for seed in block["seeds"]:
        ids = builder.branches[seed["branch"]]
        for at in seed["at"]:
            network_node = ids[min(round(at * (len(ids) - 1)), len(ids) - 1)]
            gap, graph_node = tree.query(builder.points[network_node])
            seeds.append(graph_node)
            # Arrival at the graph node: proximal network time plus the short bridge.
            offsets.append(proximal_times[network_node] * speed + gap)
            attach.append(network_node)
    # A virtual source joined to each seed by its offset gives a single-source search.
    source = coo_matrix(
        (np.asarray(offsets) + 1e-9, (np.zeros(len(seeds), int), seeds)), shape=(1, len(nodes))
    )
    augmented = bmat([[None, source], [source.T, graph]]).tocsr()
    distance, predecessor = dijkstra(augmented, indices=0, return_predecessors=True)
    distance, predecessor = distance[1:], predecessor[1:] - 1  # -1: the virtual source

    keys = np.floor(nodes / block["junction_spacing_mm"]).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    sites = np.sort(first)
    sites = sites[np.isfinite(distance[sites])]
    used = np.zeros(len(nodes), bool)
    for site in sites:
        node = site
        while node >= 0 and not used[node]:
            used[node] = True
            node = predecessor[node]
    children = {}
    for node in np.flatnonzero(used):
        children.setdefault(predecessor[node], []).append(node)
    seed_attach = {}
    for graph_node, network_node in zip(seeds, attach, strict=True):
        seed_attach.setdefault(graph_node, network_node)  # earliest-listed seed wins ties

    # Walk the forest from each root: unbranched runs become polylines.
    graph_to_network = {}
    stack = [(root, seed_attach[root]) for root in children.get(-1, [])]
    while stack:
        start, parent_node = stack.pop()
        run = [start]
        while len(children.get(run[-1], [])) == 1:
            run.append(children[run[-1]][0])
        points = resample(_smooth(nodes[run], surface), spacing)
        anchor = builder.points[parent_node]
        if np.linalg.norm(points[0] - anchor) < 1e-9:
            points = points[1:]
        elif len(points):
            bridge = resample([anchor, points[0]], spacing)[1:-1]
            points = np.vstack([bridge, points]) if len(bridge) else points
        if not len(points):
            graph_to_network[run[-1]] = parent_node
            stack.extend((child, parent_node) for child in children.get(run[-1], []))
            continue
        ids = builder.add_polyline(
            f"distal-{surface.chamber}-{run[0]}", points, "distal", parent_node
        )
        graph_to_network[run[-1]] = ids[-1]
        stack.extend((child, ids[-1]) for child in children.get(run[-1], []))
    distal_ids = np.array(
        [i for i, c in enumerate(builder.node_class) if c == CLASS_INDEX["distal"]], dtype=np.int64
    )
    distal_tree = cKDTree(np.asarray(builder.points)[distal_ids])
    junctions = distal_ids[distal_tree.query(nodes[sites])[1]]
    summary = {
        "graph_nodes": len(nodes),
        "seeds": len(seeds),
        "junction_sites": len(sites),
        "unreached_graph_nodes": int((~np.isfinite(distance)).sum()),
        "site_arrival_ms_min_median_max": np.percentile(distance[sites] / speed, [0, 50, 100])
        .round(2)
        .tolist(),
    }
    return np.unique(junctions), summary


def load_config(path):
    config = json.loads(Path(path).read_text())
    if config.get("schema") != SCHEMA:
        raise ValueError(f"Conduction config schema must be {SCHEMA}")
    unknown = set(config["classes"]) - set(CLASS_NAMES)
    if unknown:
        raise ValueError(f"Unknown segment classes {unknown}")
    for spec in config["classes"].values():
        if spec["radius_mm"] <= 0 or spec["conduction_velocity_m_s"] <= 0:
            raise ValueError(f"Invalid segment class {spec}")
    config["branches"] = [b for b in config["branches"] if b.get("enabled", True)]
    config["distal"] = [d for d in config["distal"] if d.get("enabled", True)]
    names = [b["name"] for b in config["branches"]]
    if not names or config["branches"][0].get("parent") is not None:
        raise ValueError("The first enabled branch must be the root (His bundle)")
    for branch in config["branches"][1:]:
        if branch.get("parent") not in names[: names.index(branch["name"])]:
            raise ValueError(f"Branch {branch['name']!r} needs an earlier enabled parent")
    for block in config["distal"]:
        for seed in block["seeds"]:
            if seed["branch"] not in names:
                raise ValueError(f"Distal seed on a missing or disabled branch: {seed}")
    return config


def _path_times(points, edges, edge_class, classes, start):
    """Conduction time (ms) along the network from ``start`` at the class velocities."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    length = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    speed = np.array([classes[CLASS_NAMES[c]]["conduction_velocity_m_s"] for c in edge_class])
    graph = coo_matrix((length / speed, (edges[:, 0], edges[:, 1])), shape=(len(points),) * 2)
    return dijkstra(graph, directed=False, indices=start)  # mm / (m/s) = ms


def generate_network(config, coordinates, case_npz):
    spacing = config["spacing_mm"]
    surfaces = {
        chamber: EndocardialSurface(
            case_npz,
            coordinates,
            chamber,
            config["surface_contact_mm"],
            config["septal_distance_mm"],
            seed=config["seed"],
        )
        for chamber in CAVITY_SURFACES
    }
    builder = NetworkBuilder(spacing)
    for branch in config["branches"]:
        build_branch(builder, branch, surfaces, spacing)
    points, edges, edge_class, _ = builder.arrays()
    proximal = _path_times(points, edges, edge_class, config["classes"], 0)
    junctions, distal = [], {}
    for block in config["distal"]:
        ids, summary = distal_network(builder, block, surfaces[block["chamber"]], config, proximal)
        junctions.append(ids)
        distal[block["chamber"]] = summary
    return builder, surfaces, np.unique(np.concatenate(junctions)), distal


def prepare_conduction(electrical, case_npz, config_path, output):
    """Write a prepared EP copy driven by a generated His-Purkinje network."""
    electrical, output = Path(electrical), Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new conduction output directory")
    config = load_config(config_path)
    manifest = json.loads((electrical / "manifest.json").read_text())
    if "activation_sequence" in manifest:
        raise ValueError("Source is already an activation variant; start from upstream")
    points_ep = np.load(electrical / "points.npy")
    material = np.load(electrical / "material.npy")
    coordinates = VentricularCoordinates(case_npz, points_ep, material)
    builder, surfaces, junction, distal = generate_network(config, coordinates, case_npz)
    points, edges, edge_class, node_class = builder.arrays()

    junctions = config["junctions"]
    near = np.minimum(coordinates.distance_mm["LV"], coordinates.distance_mm["RV"])
    candidates = coordinates.nodes[near <= junctions["endocardial_mm"]]
    links = junction_links(
        junction,
        points[junction],
        points_ep,
        candidates,
        junctions["tissue_radius_mm"],
        junctions["resistance_ohm"],
    )
    root = builder.branches[config["branches"][0]["name"]]
    along_root = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points[root], axis=0), axis=1))]
    his = config["his_stimulus"]
    stimulus_nodes = np.array(root)[along_root <= his["length_mm"]]

    source = np.load(electrical / "stimulation.npy")
    ventricular = np.isin(source[:, 0].astype(np.int64), coordinates.nodes)
    if not ventricular.any():
        raise ValueError("Source table has no ventricular stimuli")
    periods = np.unique(source[ventricular, 2])
    first_ventricular = float(source[ventricular, 4].min())
    schedule = {
        "amplitude": float(his.get("amplitude", np.unique(source[ventricular, 1])[0])),
        "period_s": float(his.get("period_s", periods[0])),
        "duration_s": float(his.get("duration_s", np.unique(source[ventricular, 3])[0])),
        "offset_s": float(his["offset_s"]),
    }

    output.mkdir(parents=True, exist_ok=True)
    for path in electrical.iterdir():
        if path.name in ("stimulation.npy", "manifest.json"):
            continue
        try:
            os.link(path, output / path.name)
        except OSError:
            shutil.copyfile(path, output / path.name)
    np.save(output / "stimulation.npy", source[~ventricular])
    network_sha, summary = write_network(
        output,
        points_mm=points,
        edges=edges,
        edge_class=edge_class,
        node_class=node_class,
        classes=config["classes"],
        calibration=config["calibration"],
        membrane_capacitance=manifest["membrane_capacitance"],
        links=links,
        stimulus_nodes=stimulus_nodes,
        junction_nodes=junction,
    )
    times = _path_times(points, edges, edge_class, config["classes"], root[0])
    junction_chamber = np.where(
        coordinates.cavity_trees["LV"].query(points[junction])[0]
        <= coordinates.cavity_trees["RV"].query(points[junction])[0],
        "LV",
        "RV",
    )

    def spread(values):
        return np.percentile(values, [0, 50, 100]).round(2).tolist() if len(values) else None

    metadata = {
        "config_name": config["name"],
        "cell_model": config["cell_model"],
        "membrane_capacitance": manifest["membrane_capacitance"],
        "stimulus": schedule,
        "tissue_current_gain": float(junctions.get("tissue_current_gain", 1.0)),
        "network_sha256": network_sha,
        "nodes": summary["nodes"],
        "junctions": summary["junctions"],
    }
    manifest["activation_sequence"] = {
        "name": config["name"],
        "provenance": config["provenance"],
        "source_stimulation_sha256": file_sha256(electrical / "stimulation.npy"),
        "stimulation_sha256": file_sha256(output / "stimulation.npy"),
        "config_sha256": file_sha256(config_path),
        "conductivity": "unchanged upstream tissue operators and feedback conductivities",
        "conduction_system": metadata,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    report = {
        "name": config["name"],
        "network": summary,
        "network_sha256": network_sha,
        "removed_ventricular_rows": int(ventricular.sum()),
        "atrial_rows": int((~ventricular).sum()),
        "source_first_ventricular_offset_s": first_ventricular,
        "his_stimulus": {**schedule, "nodes": len(stimulus_nodes)},
        "junctions_by_chamber": {
            chamber: int((junction_chamber == chamber).sum()) for chamber in ("LV", "RV")
        },
        "tissue_nodes_per_junction": spread(np.bincount(links[0])[junction]),
        "coupling_tissue_candidates": len(candidates),
        "estimated_his_to_junction_ms_min_median_max": {
            chamber: spread(times[junction[junction_chamber == chamber]])
            for chamber in ("LV", "RV")
        },
        "estimate_note": "Graph shortest path at the class velocities from the first His node; "
        "excludes junction delay and electrotonic effects (the simulation decides).",
        "branches": {
            b["name"]: {
                "class": b["class"],
                "nodes": len(builder.branches[b["name"]]),
                "end_mm": points[builder.branches[b["name"]][-1]].round(2).tolist(),
                "end_height": round(
                    float(coordinates.height_of(points[builder.branches[b["name"]][-1]])), 3
                ),
            }
            for b in config["branches"]
        },
        "distal": distal,
        "surfaces": {c: len(s.points) for c, s in surfaces.items()},
    }
    (output / "conduction-report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
