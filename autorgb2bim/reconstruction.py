"""Original calibrated multi-view reconstruction and IFC replay."""

from .scene import (
    Scene,
    atomic,
    copy_file,
    digest,
    make_bundle,
    put_array,
    put_json,
    read_json,
    seal,
)
from .schema import COLORS, NAMES, REGISTRY, decode_mask, load_pixels, lookup_ifc

"""Select sequence IDs from the original clock, even when some images are absent."""


def stride_plan(available, stride=30, last=-1, neighbors=True, include_last=True):
    ids = sorted(set(available))
    if not ids or ids[0] < 0:
        raise ValueError("No non-negative RGB frame IDs were found")
    if stride not in (30, 60) or last < -1:
        raise ValueError("Use stride 30 or 60 and -1 or a non-negative frame limit")
    cap = ids[-1] if last == -1 else min(last, ids[-1])
    seen = set(i for i in ids if i <= cap)
    if not seen:
        raise ValueError("No RGB frame at or below the requested limit")
    anchors = list(range(0, cap + 1, stride))
    roles = {}
    for anchor in anchors:
        for delta in (-1, 0, 1) if neighbors else (0,):
            frame = anchor + delta
            if 0 <= frame <= cap:
                roles.setdefault(frame, []).append([anchor, delta])
    endpoint = max(seen)
    if include_last:
        roles.setdefault(endpoint, [])
    return {
        "stride": stride,
        "neighbors": neighbors,
        "source_last": ids[-1],
        "limit": cap,
        "endpoint": endpoint if include_last else None,
        "anchors": anchors,
        "missing_rgb": sorted(roles.keys() - seen),
        "frames": [
            {"id": i, "links": roles[i], "endpoint": include_last and i == endpoint}
            for i in sorted(roles.keys() & seen)
        ],
    }


"""RGB-camera metric backprojection, voxel fusion and a compact parametric IFC4 baseline."""

from pathlib import Path
import numpy as np
from PIL import Image


def lift(rgb, mask, depth_m, pose, K, native_size, step=3):
    """depth_m is positive optical Z aligned to the RGB field of view; pose is RGB camera to world."""
    pose, K = np.asarray(pose), np.asarray(K, dtype=float)[:3, :3].copy()
    if (
        pose.shape != (4, 4)
        or not np.isfinite(pose).all()
        or not np.allclose(pose[3], [0, 0, 0, 1])
    ):
        raise ValueError("Invalid camera-to-world transform")
    if (
        not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=0.025)
        or np.linalg.det(pose[:3, :3]) <= 0
    ):
        raise ValueError("Pose rotation is not rigid")
    if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError("Invalid RGB intrinsics")
    h, w = depth_m.shape
    nw, nh = native_size if native_size else (rgb.shape[1], rgb.shape[0])
    if min(nw, nh, step) <= 0:
        raise ValueError("Invalid calibration size or pixel sampling")
    K[0] *= w / nw
    K[1] *= h / nh
    K[0, 2] += (w / nw - 1) * 0.5
    K[1, 2] += (h / nh - 1) * 0.5
    color = np.asarray(Image.fromarray(rgb).resize((w, h), Image.Resampling.BILINEAR))
    label = np.asarray(Image.fromarray(mask).resize((w, h), Image.Resampling.NEAREST))
    v, u = np.mgrid[0:h:step, 0:w:step]
    z = depth_m[v, u]
    good = np.isfinite(z) & (z > 0.05) & (z < 30)
    if not np.any(good):
        raise ValueError("No usable metric depths")
    u, v, z = u[good], v[good], z[good]
    rays = np.stack([u, v, np.ones_like(v)], axis=1) @ np.linalg.inv(K).T
    pts = (rays * z[:, None]) @ pose[:3, :3].T + pose[:3, 3]
    return pts.astype(np.float32), color[v, u], label[v, u]


def fuse(samples, voxel=0.045):
    xyz, rgb, labels = [np.concatenate(x) for x in zip(*samples)]
    bins = np.floor(xyz / voxel).astype(np.int64)
    _, ids, count = np.unique(bins, axis=0, return_inverse=True, return_counts=True)
    ids = ids.reshape(-1)

    def mean(a):
        return np.column_stack([np.bincount(ids, weights=col) / count for col in a.T])

    # Majority label without allocating n_voxels × n_classes at scene scale.
    pairs, votes = np.unique(np.column_stack([ids, labels]), axis=0, return_counts=True)
    ranked = np.lexsort((pairs[:, 1], -votes, pairs[:, 0]))
    order = pairs[ranked]
    winner = order[np.r_[True, np.diff(order[:, 0]) != 0], 1]
    return (
        mean(xyz).astype(np.float32),
        np.rint(mean(rgb)).astype(np.uint8),
        winner.astype(np.uint8),
    )


def read_ply(path):
    from plyfile import PlyData

    v = PlyData.read(str(path))["vertex"].data
    xyz = np.stack([v[k] for k in ["x", "y", "z"]], axis=1).astype(np.float32)
    if not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("Invalid PLY vertices")
    channels = ("red", "green", "blue")
    rgb = (
        np.stack([v[k] for k in channels], axis=1)
        if all(k in v.dtype.names for k in channels)
        else None
    )
    if rgb is not None:
        if rgb.dtype.kind == "f" and rgb.max() <= 1:
            rgb = rgb * 255
        rgb = np.rint(rgb).clip(0, 255).astype(np.uint8)
    return xyz, rgb


def write_ply(path, xyz, color):
    from plyfile import PlyData, PlyElement

    a = np.empty(
        len(xyz),
        dtype=[(n, "<f4") for n in "xyz"]
        + [(n, "u1") for n in ("red", "green", "blue")],
    )
    for k, col in zip(a.dtype.names, [*xyz.T, *color.T]):
        a[k] = col
    return atomic(
        path,
        lambda p: PlyData([PlyElement.describe(a, "vertex")], text=False).write(str(p)),
    )


def fit_elements(cloud):
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    xyz, rgb, labels = cloud
    elements = []
    for label in np.unique(labels):
        if label == 0:
            continue
        subset = labels == label
        pts, colors = xyz[subset], rgb[subset]
        # Cluster coarse occupied voxels. A connected folded wall is split along its dominant plane.
        grid, inv = np.unique(
            np.floor(pts / 0.20).astype(int), axis=0, return_inverse=True
        )
        pairs = cKDTree(grid).query_pairs(1.75, output_type="ndarray")
        graph = coo_matrix(
            (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
            shape=(len(grid), len(grid)),
        )
        _, groups = connected_components(graph, directed=False)
        groups = groups[inv.reshape(-1)]
        for group in np.unique(groups):
            points = pts[groups == group]
            colors_g = colors[groups == group]
            if len(points) < 14:
                continue
            parts = [(points, colors_g)]
            if NAMES[label] == "wall":
                # Vertical wall planes: fit horizontal line traces one at a time.
                parts = []
                remaining = np.arange(len(points))
                rng = np.random.default_rng(42)
                for _ in range(10):
                    if len(remaining) < max(28, 0.025 * len(points)):
                        break
                    xy = points[remaining, :2]
                    probe = xy[rng.choice(len(xy), min(2200, len(xy)), replace=False)]
                    best = None
                    for a, b in rng.integers(len(xy), size=(64, 2)):
                        d = xy[b] - xy[a]
                        if np.linalg.norm(d) < 0.4:
                            continue
                        n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
                        score = int(np.sum(np.abs((probe - xy[a]) @ n) < 0.10))
                        if best is None or score > best[0]:
                            best = (score, n, xy[a])
                    if best is None:
                        break
                    use = np.abs((xy - best[2]) @ best[1]) < 0.11
                    if use.sum() < max(28, 0.025 * len(points)):
                        break
                    parts.append((points[remaining[use]], colors_g[remaining[use]]))
                    remaining = remaining[np.abs((xy - best[2]) @ best[1]) > 0.25]
            for p, c in parts:
                if len(p) < 14:
                    continue
                kind = NAMES[label]
                center = p[:, :2].mean(axis=0)
                _, vec = np.linalg.eigh(np.cov(p[:, :2].T))
                a = vec[:, -1]
                if (
                    kind in ("floor", "table", "desk", "cabinet")
                    and np.linalg.matrix_rank(p[:, :2] - center) == 2
                ):
                    from scipy.spatial import ConvexHull

                    hull = p[ConvexHull(p[:, :2]).vertices, :2]
                    edges = np.diff(np.vstack([hull, hull[0]]), axis=0)
                    angle = np.unique(
                        np.round(np.arctan2(edges[:, 1], edges[:, 0]) % (np.pi / 2), 3)
                    )

                    def footprint(t):
                        ax = np.array([np.cos(t), np.sin(t)])
                        return np.prod(
                            np.ptp(hull @ np.array([ax, [-ax[1], ax[0]]]).T, axis=0)
                        )

                    theta = min(angle, key=footprint)
                    a = np.array([np.cos(theta), np.sin(theta)])
                if a[0] < 0:
                    a = -a
                axes = np.array([a, [-a[1], a[0]]])
                flat = (p[:, :2] - center) @ axes.T
                lo, hi = np.quantile(flat, [0.005, 0.995], axis=0)
                z, zhi = np.quantile(p[:, 2], [0.005, 0.995])
                L, W = np.maximum(hi - lo, 0.035)
                H = max(0.035, zhi - z)
                if kind == "wall":
                    if L < 0.4 or H < 0.4:
                        continue
                    W, H = 0.20, 2.80
                elif kind == "floor":
                    H, z = 0.10, float(np.median(p[:, 2])) - 0.10
                elif kind in ("door", "window"):
                    W = min(max(W, 0.05), 0.10)
                mid = center + ((lo + hi) / 2) @ axes
                origin = mid - L / 2 * axes[0] - W / 2 * axes[1]
                elements.append(
                    dict(
                        name=f"{kind} {len(elements) + 1}",
                        kind=kind,
                        ifc=lookup_ifc(int(label)),
                        origin=[*map(float, origin), float(z)],
                        axis=[*map(float, a), 0.0],
                        size=list(map(float, [L, W, H])),
                        color=np.rint(c.mean(axis=0)).astype(int).tolist(),
                        points=len(p),
                    )
                )
    return elements


def write_ifc(path, elements):
    import ifcopenshell.api as api
    import ifcopenshell

    model = ifcopenshell.file(schema="IFC4")

    def entity(cls, name):
        return api.run("root.create_entity", model, ifc_class=cls, name=name)

    project = entity("IfcProject", "AutoRGB2BIM")
    unit = api.run("unit.add_si_unit", model, unit_type="LENGTHUNIT")
    area = api.run("unit.add_si_unit", model, unit_type="AREAUNIT")
    volume = api.run("unit.add_si_unit", model, unit_type="VOLUMEUNIT")
    api.run("unit.assign_unit", model, units=[unit, area, volume])
    context = api.run("context.add_context", model, context_type="Model")
    body = api.run(
        "context.add_context",
        model,
        context_type="Model",
        context_identifier="Body",
        target_view="MODEL_VIEW",
        parent=context,
    )
    parent = project
    for cls, name in [
        ("IfcSite", "Site"),
        ("IfcBuilding", "Building"),
        ("IfcBuildingStorey", "Ground floor"),
    ]:
        child = entity(cls, name)
        api.run(
            "aggregate.assign_object", model, products=[child], relating_object=parent
        )
        parent = child
    styles = {}
    fitted = []
    for e in elements:
        product = entity(e["ifc"], e["name"])
        if e["kind"] in ("table", "desk") and product.is_a("IfcFurniture"):
            product.PredefinedType = "TABLE" if e["kind"] == "table" else "DESK"
        api.run(
            "spatial.assign_container",
            model,
            products=[product],
            relating_structure=parent,
        )
        tr = np.eye(4)
        tr[:3, 0], tr[:3, 3] = e["axis"], e["origin"]
        tr[:3, 1] = np.cross([0, 0, 1], tr[:3, 0])
        api.run(
            "geometry.edit_object_placement",
            model,
            product=product,
            matrix=tr,
            is_si=True,
        )
        l, w, h = map(float, e["size"])
        rep = api.run(
            "geometry.add_wall_representation",
            model,
            context=body,
            length=l,
            thickness=w,
            height=h,
        )
        api.run(
            "geometry.assign_representation", model, product=product, representation=rep
        )
        color = tuple(e["color"])
        if color not in styles:
            style = api.run("style.add_style", model, name=e["kind"])
            api.run(
                "style.add_surface_style",
                model,
                style=style,
                ifc_class="IfcSurfaceStyleShading",
                attributes={
                    "SurfaceColour": dict(
                        zip(("Red", "Green", "Blue"), [x / 255 for x in color])
                    )
                },
            )
            styles[color] = style
        api.run(
            "style.assign_representation_styles",
            model,
            shape_representation=rep,
            styles=[styles[color]],
        )
        fitted.append((product, e, tr))
        pset = api.run(
            "pset.add_pset", model, product=product, name="DemoReconstruction"
        )
        props = {"SemanticClass": e["kind"], "Length_m": l, "Width_m": w, "Height_m": h}
        if "points" in e:
            props["SupportPoints"] = int(e["points"])
        api.run("pset.edit_pset", model, pset=pset, properties=props)
        qto = api.run("pset.add_qto", model, product=product, name="DemoBodyQuantities")
        api.run(
            "pset.edit_qto",
            model,
            qto=qto,
            properties={"Length": l, "Width": w, "Height": h, "GrossVolume": l * w * h},
        )
    # Associate infills with a parallel wall only when their extents and elevation overlap.
    walls = [(p, e, m) for p, e, m in fitted if e["kind"] == "wall"]
    for fill, e, place in fitted:
        if e["kind"] not in ("door", "window"):
            continue
        l, w, h = e["size"]
        mid = place[:3, 3] + place[:3, 0] * l / 2 + place[:3, 1] * w / 2
        candidates = []
        for host, wall, base in walls:
            L, W, H = wall["size"]
            along, across, z = base[:3, :3].T @ (mid - base[:3, 3])
            gap = abs(across - W / 2)
            if (
                abs(base[:3, 0] @ place[:3, 0]) > 0.94
                and gap <= W / 2 + 0.14
                and along - l / 2 >= -0.08
                and along + l / 2 <= L + 0.08
                and z >= -0.10
                and z + h <= H + 0.15
            ):
                candidates.append((gap, host, base, along, z, W))
        if not candidates:
            continue
        _, host, base, along, z, W = min(candidates, key=lambda c: c[0])
        feature = entity("IfcOpeningElement", "Opening for " + e["name"])
        feature.PredefinedType = "OPENING"
        width = W + 0.10
        basis = base.copy()
        basis[:3, 3] += base[:3, :3] @ np.array([along - l / 2, -0.05, z])
        api.run(
            "geometry.edit_object_placement",
            model,
            product=feature,
            matrix=basis,
            is_si=True,
        )
        form = api.run(
            "geometry.add_wall_representation",
            model,
            context=body,
            length=l,
            thickness=width,
            height=h,
        )
        api.run(
            "geometry.assign_representation",
            model,
            product=feature,
            representation=form,
        )
        api.run("feature.add_feature", model, feature=feature, element=host)
        api.run("feature.add_filling", model, opening=feature, element=fill)
    return atomic(path, lambda p: model.write(str(p)))


def inspect_ifc(path):
    import ifcopenshell
    from collections import Counter

    model = ifcopenshell.open(str(path))
    elems = model.by_type("IfcElement")
    by_guid = Counter(str(e.GlobalId) for e in elems)
    orphan_infills = [
        e
        for e in elems
        if (e.is_a("IfcDoor") or e.is_a("IfcWindow")) and not e.FillsVoids
    ]
    missing_geometry = [e for e in elems if not e.Representation]
    return {
        "duplicate_guids": sum(v - 1 for v in by_guid.values() if v > 1),
        "unhosted_doors_windows": len(orphan_infills),
        "missing_geometry": len(missing_geometry),
        "schema": model.schema,
        "products": len(elems),
        "classes": dict(sorted(Counter(e.is_a() for e in elems).items())),
        "with_geometry": sum(bool(e.Representation) for e in elems),
        "spatially_contained": sum(
            bool(getattr(e, "ContainedInStructure", ())) for e in elems
        ),
        "void_links": len(model.by_type("IfcRelVoidsElement")),
        "fill_links": len(model.by_type("IfcRelFillsElement")),
    }


def refine_pose(source, target, max_distance=0.12, steps=8):
    """Pose-initialized rigid ICP. Keep the supplied pose when there is insufficient overlap."""
    from scipy.spatial import cKDTree

    xyz, rgb, labels = source
    seeds = xyz[:: max(1, len(xyz) // 4500)].astype(float)
    reference = target[:: max(1, len(target) // 12000)]
    if min(len(seeds), len(reference)) < 40:
        return source, "insufficient points"
    tree = cKDTree(reference)
    current = seeds.copy()
    rot = np.eye(3)
    offset = np.zeros(3)

    def distances(points):
        d, idx = tree.query(points)
        score = np.mean(np.minimum(d, max_distance) ** 2)
        return d, idx, score

    d, idx, before = distances(current)
    previous = before
    for _ in range(steps):
        good = d < max_distance
        if good.sum() < max(40, 0.22 * len(seeds)):
            return source, "insufficient overlap"
        good &= d <= np.quantile(d[good], 0.85)
        a, b = current[good], reference[idx[good]]
        if len(a) < 3:
            break
        ca, cb = a.mean(0), b.mean(0)
        u, _, vh = np.linalg.svd((a - ca).T @ (b - cb))
        R = vh.T @ u.T
        if np.linalg.det(R) < 0:
            vh[-1] *= -1
            R = vh.T @ u.T
        t = cb - R @ ca
        moved = current @ R.T + t
        dnew, idxnew, score = distances(moved)
        if score >= previous:
            break
        rot, offset = R @ rot, R @ offset + t
        current, d, idx = moved, dnew, idxnew
        delta = previous - score
        previous = score
        if delta < 1e-8:
            break
    displacement = float(np.linalg.norm(current - seeds, axis=1).mean())
    if previous >= before or displacement > 0.16:
        return source, "kept supplied pose"
    return ((xyz @ rot.T + offset).astype(np.float32), rgb, labels), "refined"


"""OntoFusion palette-preserving routing adapted from the original RGB-to-BIM notebook."""

import csv
import numpy as np
from PIL import Image

_SCAN = "wall|floor|cabinet|bed|chair|sofa|table|door|window|bookshelf|picture|counter|desk|curtain|refrigerator|shower curtain|toilet|sink|bathtub|other furniture".split(
    "|"
)
_NYU = [s for s in _SCAN if s != "shower curtain"]
TARGET_LABELS = {
    "scannetv2": _SCAN,
    "s3dis": "wall|floor|ceiling|beam|column|window|door|table|chair|sofa|bookcase|board|clutter|cabinet".split(
        "|"
    ),
    "nyuv2": _NYU,
    "sunrgbd": _NYU,
}


def label_key(s):
    return "".join(str(s).lower().split())


def palette_pixels(path):
    if str(path).lower().endswith(".npy"):
        return np.load(path, allow_pickle=False)
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB")).copy()


def route_frame(
    rgb,
    original,
    ids,
    taxonomy,
    directory,
    *,
    cached_rows=None,
    cached_map=None,
    mapping=None,
    score_crop=None,
    tolerance=0,
    min_clip_pixels=1,
    require_clip_evidence=False,
):
    """Save the original palette, paper-style target IDs (-1 unknown) and IFC registry IDs (0 unknown)."""
    from scipy.spatial import cKDTree

    directory.mkdir(parents=True, exist_ok=True)
    labels = TARGET_LABELS[taxonomy]
    # Preserve original candidate order and permit labels in the author's registry beyond its starter prompt list.
    labels = list(labels) + [
        r[taxonomy + "_name"]
        for r in REGISTRY
        if label_key(r[taxonomy + "_name"]) not in {label_key(n) for n in labels}
    ]
    labels = list(dict.fromkeys(labels))
    label_index = {label_key(s): i for i, s in enumerate(labels)}
    if original is None:
        original = COLORS[ids]
    original = np.asarray(original)
    if original.ndim != 3 or original.shape[-1] != 3 or original.dtype != np.uint8:
        raise ValueError("Routing requires an RGB uint8 palette image")
    h, w = original.shape[:2]
    pixels = np.asarray(Image.fromarray(rgb).resize((w, h), Image.Resampling.BILINEAR))
    # A packed RGB integer avoids expensive row-wise grouping on large JPEGs.
    packed = original.astype(np.uint32)
    packed = (packed[:, :, 0] << 16) | (packed[:, :, 1] << 8) | packed[:, :, 2]
    unique, inv, counts = np.unique(packed, return_inverse=True, return_counts=True)
    inv = inv.reshape(h, w)
    colors = ((unique[:, None] >> [16, 8, 0]) & 255).astype(np.uint8)
    dist, near = cKDTree(COLORS[1:]).query(colors)
    exact = np.where(dist <= tolerance, near + 1, 0)
    saved = {row.get("rgb_key"): row for row in (cached_rows or [])}
    # Bounding boxes in a single pass, including compressed masks with many colours.
    from scipy.ndimage import find_objects

    boxes = find_objects(inv.astype(np.int32) + 1)
    target = np.full(len(unique), -1, np.int32)
    geom = np.zeros(len(unique), np.uint8)
    rows = []
    for i in np.argsort(-counts):
        color, count, source = colors[i], int(counts[i]), int(exact[i])
        key = "_".join(map(str, color))
        reg = REGISTRY[source - 1] if source else {}
        row = saved.get(key, {})
        evidence, confidence = row.get("clip_target", ""), row.get("clip_score", "")
        method = "unassigned"
        name = row.get("mapped_target_name", "")
        if name and not require_clip_evidence:
            method = "supplied table"
        elif mapping is not None and source in mapping and not require_clip_evidence:
            dest = int(mapping[source])
            if dest:
                name = REGISTRY[dest - 1][taxonomy + "_name"]
            method = "supplied route"
        else:
            if require_clip_evidence:
                if score_crop is None:
                    raise RuntimeError(
                        "CLIP evidence is required; configure an actual model or reuse its verified routing cache"
                    )
                evidence, confidence = score_crop(pixels[boxes[i]])
                if label_key(evidence) not in label_index:
                    raise ValueError(
                        "CLIP returned a label outside the selected taxonomy"
                    )
                name, method = evidence, "CLIP"
            elif score_crop is not None and count >= min_clip_pixels:
                evidence, confidence = score_crop(pixels[boxes[i]])
            if source and not require_clip_evidence:
                name, method = reg[taxonomy + "_name"], "registry"
            elif evidence and not require_clip_evidence:
                name, method = evidence, "CLIP"
        if name:
            target[i] = label_index.get(label_key(name), -1)
        if require_clip_evidence and name:
            matches = [
                j
                for j, entry in enumerate(REGISTRY, 1)
                if label_key(entry[taxonomy + "_name"]) == label_key(name)
            ]
            geom[i] = matches[0] if len(matches) == 1 else 0
        elif source:
            geom[i] = mapping.get(source, source) if mapping is not None else source
        rows.append(
            dict(
                rgb_key=key,
                r=int(color[0]),
                g=int(color[1]),
                b=int(color[2]),
                pixel_count=count,
                ade_name=reg.get("ade_name", "unknown"),
                clip_target=evidence,
                clip_score=confidence,
                mapped_target_name=name,
                bim_class=reg.get("bim_class", "unknown"),
                ifc_type=(
                    REGISTRY[geom[i] - 1]["ifc_type"]
                    if geom[i]
                    else "IfcBuildingElementProxy"
                ),
                source=method,
            )
        )
    target_image = target[inv]
    if cached_map is not None:
        c = np.asarray(cached_map)
        if (
            c.shape != (h, w)
            or c.dtype.kind not in "iu"
            or c.min() < -1
            or c.max() >= len(labels)
        ):
            raise ValueError("Supplied taxonomy map has incompatible shape or IDs")
        target_image = c.astype(np.int32)
    dest = directory / "remap_table.csv"

    def write_rows(p):
        with p.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    atomic(dest, write_rows)
    atomic(
        directory / "palette_preserved_seg.png",
        lambda p: Image.fromarray(original).save(p, format="PNG"),
    )
    put_array(directory / "label_map.npy", target_image)
    put_json(directory / "target_labels.json", labels)
    geom = geom[inv]
    put_array(directory / "ifc_registry_ids.npy", geom)
    return geom


"""Semantic registration of posed depth observations to an accumulating voxel map."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from PIL import Image


def camera_K(matrix, native_wh, output_hw):
    K = np.array(matrix, dtype=float)[:3, :3].copy()
    if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError("Invalid camera intrinsics")
    h, w = output_hw
    sw, sh = native_wh
    if min(sw, sh, w, h) <= 0:
        raise ValueError("Invalid camera dimensions")
    ratio = np.array([w / sw, h / sh])
    K[:2] *= ratio[:, None]
    K[:2, 2] += (ratio - 1) * 0.5
    return K


def rigid(T):
    T = np.asarray(T, float)
    if (
        T.shape != (4, 4)
        or not np.isfinite(T).all()
        or not np.allclose(T[3], [0, 0, 0, 1], atol=1e-5)
        or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=0.014)
        or np.linalg.det(T[:3, :3]) <= 0
    ):
        raise ValueError("Invalid rigid camera transform")
    return T


def transform_points(points, T):
    return points @ T[:3, :3].T + T[:3, 3]


def project_sensor(scene, frame, rgb_hw, Kc, color_to_pose):
    """Z-buffer original depth-camera Z onto RGB pixels using both calibrated cameras."""

    def get(rel):
        p = scene.asset(rel)
        if p is None:
            raise ValueError("Missing sensor depth or depth camera calibration")
        return p

    sensor = get(frame.get("sensor"))
    raw = load_pixels(sensor)
    if raw.ndim != 2:
        raise ValueError("Measured depth must be single-channel")
    unit = (
        scene.doc.get("sensor_npy_unit", "m")
        if sensor.suffix.lower() == ".npy"
        else "mm"
    )
    z = raw.astype(np.float32) / (1000 if unit == "mm" else 1)
    cal = scene.doc["calibration"]
    Kd = camera_K(
        np.loadtxt(get(cal.get("K_depth"))),
        cal.get("depth_size", [z.shape[1], z.shape[0]]),
        z.shape,
    )
    Td = camera_to_pose(scene, "depth", require=True)
    Tdc = np.linalg.inv(color_to_pose) @ Td
    y, x = np.nonzero(np.isfinite(z) & (z > 0))
    pd = (np.stack([x, y, np.ones_like(x)], 1) @ np.linalg.inv(Kd).T) * z[y, x, None]
    pc = transform_points(pd, Tdc)
    pc = pc[np.isfinite(pc).all(axis=1) & (pc[:, 2] > 0)]
    uvz = pc @ Kc.T
    uv = np.rint(uvz[:, :2] / uvz[:, 2:]).astype(np.int64)
    h, w = rgb_hw
    valid = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    out = np.full(rgb_hw, np.inf, np.float32)
    np.minimum.at(out, (uv[valid, 1], uv[valid, 0]), pc[valid, 2])
    out[~np.isfinite(out)] = 0
    return out


def camera_to_pose(scene, camera, require=False):
    c = scene.doc["calibration"]
    for key in (camera + "_to_pose", "extrinsic_" + camera):
        if c.get(key):
            path = scene.asset(c[key])
            if path is None:
                raise ValueError("Missing declared calibration: " + key)
            T = rigid(np.loadtxt(path))
            if (
                key.startswith("extrinsic")
                and scene.doc.get("extrinsic_convention") == "rig-to-camera"
            ):
                T = np.linalg.inv(T)
            return T
    if require and not scene.doc.get(camera + "_pose_is_identity"):
        raise ValueError(
            "Declare the "
            + camera
            + "-to-pose extrinsic or explicitly select coincident camera axes"
        )
    return np.eye(4)


def observed_cloud(rgb, labels, z, K, T, step):
    h, w = z.shape
    color = np.asarray(Image.fromarray(rgb).resize((w, h), Image.Resampling.BILINEAR))
    sem = np.asarray(Image.fromarray(labels).resize((w, h), Image.Resampling.NEAREST))
    v, u = np.mgrid[0:h:step, 0:w:step]
    d = z[v, u]
    p = (np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(K).T) * d[..., None]
    if min(d.shape) < 3:
        raise ValueError("Too few pixels at this sampling interval")
    dy, dx = np.gradient(p, axis=(0, 1))
    normal = np.cross(dx, dy)
    norm = np.linalg.norm(normal, axis=-1)
    normal /= np.maximum(norm[..., None], 1e-10)
    normal[
        (norm < 1e-10) | (np.maximum(np.abs(dx[..., 2]), np.abs(dy[..., 2])) > 0.08)
    ] = 0
    normal[np.sum(normal * p, axis=-1) > 0] *= -1
    ok = d > 0
    if ok.sum() < 6:
        raise ValueError("Too few valid depths in the selected interval")
    return (
        transform_points(p[ok], T),
        color[v, u][ok],
        sem[v, u][ok],
        normal[ok] @ T[:3, :3].T,
    )


def cell_observations(cloud, voxel):
    p, c, l, n = cloud
    _, ix = np.unique(np.floor(p / voxel).astype(np.int32), axis=0, return_index=True)
    return tuple(a[ix] for a in (p, c, l, n))


class SurfaceMap:
    """Spatial tiles limit registration searches to the current view. Each occupied cell retains its first observation."""

    def __init__(self, voxel):
        self.voxel = voxel
        self.tiles = {}

    def add(self, cloud):
        # A cell has exactly one owner, including at negative world coordinates.
        cell = np.floor(cloud[0] / self.voxel).astype(np.int32)
        tile, inverse = np.unique(cell // 32, axis=0, return_inverse=True)
        inverse = inverse.ravel()
        order = np.argsort(inverse, kind="stable")
        for indices in np.split(order, np.flatnonzero(np.diff(inverse[order])) + 1):
            key = tuple(tile[inverse[indices[0]]])
            batch = tuple(v[indices] for v in cloud)
            old = self.tiles.get(key)
            if old is not None:
                batch = tuple(np.concatenate(pair) for pair in zip(old, batch))
            self.tiles[key] = cell_observations(batch, self.voxel)

    def local(self, xyz, margin):
        lo = np.floor((xyz.min(0) - margin) / (32 * self.voxel))
        hi = np.floor((xyz.max(0) + margin) / (32 * self.voxel))
        blocks = [
            b
            for k, b in self.tiles.items()
            if np.all(np.asarray(k) >= lo) and np.all(np.asarray(k) <= hi)
        ]
        return tuple(np.concatenate(a) for a in zip(*blocks)) if blocks else None

    def arrays(self):
        return tuple(np.concatenate(a) for a in zip(*self.tiles.values()))


def move_observations(cloud, T):
    p, c, l, n = cloud
    return transform_points(p, T), c, l, n @ T[:3, :3].T


def register_to_map(cloud, target, voxel, colored=False):
    """Huber point-to-plane ICP with structural-class and normal gates. The returned correction is in world coordinates."""
    correction = np.eye(4)
    stages = []
    if target is None:
        return correction, [{"status": "seed / no previous overlap"}]
    stable = np.array([NAMES.index("wall"), NAMES.index("floor")])
    cos_limit = np.cos(np.deg2rad(30))
    for factor, budget in ((4, 40), (2, 30), (1, 20)):
        pass_seed = correction.copy()
        radius = factor * voxel
        src = cell_observations(cloud, max(voxel, radius / 2))
        tgt = cell_observations(target, max(voxel, radius / 2))
        tree = cKDTree(tgt[0])
        log = {
            "radius_m": radius,
            "budget": budget,
            "huber_m": 1.5 * radius,
            "iterations": 0,
            "status": "budget",
        }
        for it in range(budget):
            p, _, lab, n = move_observations(src, correction)
            dist, idx = tree.query(p, distance_upper_bound=radius)
            good = np.flatnonzero(np.isfinite(dist))
            j = idx[good]
            ok = np.abs(np.sum(n[good] * tgt[3][j], axis=1)) >= cos_limit
            structural = np.isin(lab[good], stable) | np.isin(tgt[2][j], stable)
            ok &= ~structural | (lab[good] == tgt[2][j])
            i, j = good[ok], j[ok]
            log.update(iterations=it + 1, matches=len(i))
            if len(i) < 8:
                log["status"] = "insufficient correspondences"
                break
            pp = p[i]
            nn = tgt[3][j]
            residual = np.sum((pp - tgt[0][j]) * nn, axis=1)
            center = pp.mean(axis=0)
            A = np.column_stack([np.cross(pp - center, nn), nn])
            weights = np.sqrt(
                np.minimum(1, 1.5 * radius / np.maximum(np.abs(residual), 1e-12))
            )
            delta, _, rank, _ = np.linalg.lstsq(
                A * weights[:, None], -residual * weights, rcond=1e-4
            )
            log.update(
                rank=int(rank), rmse_plane_m=float(np.sqrt(np.mean(residual**2)))
            )
            if np.linalg.norm(delta[:3]) > 0.2 or np.linalg.norm(delta[3:]) > radius:
                log["status"] = "unstable step rejected"
                break
            dT = np.eye(4)
            dT[:3, :3] = Rotation.from_rotvec(delta[:3]).as_matrix()
            dT[:3, 3] = center - dT[:3, :3] @ center + delta[3:]
            correction = dT @ correction
            if max(np.linalg.norm(delta[:3]), np.linalg.norm(delta[3:])) < 1e-6:
                log["status"] = "converged"
                break
        log["delta_this_pass_world"] = (correction @ np.linalg.inv(pass_seed)).tolist()
        log["cumulative_world"] = correction.tolist()
        stages.append(log)
    if colored:
        import open3d as o3d

        def ocloud(cl):
            cl = cell_observations(cl, voxel)
            valid = np.linalg.norm(cl[3], axis=1) > 0.9
            g = o3d.geometry.PointCloud()
            for attr, data in (
                ("points", cl[0]),
                ("colors", cl[1] / 255.0),
                ("normals", cl[3]),
            ):
                setattr(g, attr, o3d.utility.Vector3dVector(data[valid]))
            return g

        reg = o3d.pipelines.registration
        try:
            result = reg.registration_colored_icp(
                ocloud(cloud),
                ocloud(target),
                voxel,
                correction,
                reg.TransformationEstimationForColoredICP(),
                reg.ICPConvergenceCriteria(max_iteration=30),
            )
            trial = rigid(result.transformation)
            relative = trial @ np.linalg.inv(correction)
            if (
                result.fitness > 0
                and np.linalg.norm(relative[:3, 3]) < 4 * voxel
                and Rotation.from_matrix(relative[:3, :3]).magnitude() < 0.1
            ):
                correction = trial
                stages.append({"colored": "accepted", "fitness": float(result.fitness)})
            else:
                stages.append({"colored": "rejected"})
        except (RuntimeError, ValueError) as exc:
            stages.append({"colored": "unavailable", "detail": str(exc)})
    return correction, stages


"""Integrate metric optical depth after pose refinement and export the signed volume and zero isosurface."""

import numpy as np
from PIL import Image
from pathlib import Path


class SignedVolume:
    def __init__(self, voxel, trunc, zmax):
        import open3d as o3d

        self.o = o3d
        self.voxel, self.trunc, self.zmax = voxel, trunc, zmax
        f = o3d.core.Dtype.Float32
        self.grid = o3d.t.geometry.VoxelBlockGrid(
            attr_names=("tsdf", "weight", "color"),
            attr_dtypes=(f, f, f),
            attr_channels=((1,), (1,), (3,)),
            voxel_size=voxel,
            block_resolution=8,
            block_count=512,
            device=o3d.core.Device("CPU:0"),
        )
        self.count = 0

    def integrate(self, z, rgb, K, color_to_world):
        o = self.o
        depth = o.t.geometry.Image(o.core.Tensor(np.ascontiguousarray(z, np.float32)))
        h, w = z.shape
        color = (
            np.asarray(
                Image.fromarray(rgb).resize((w, h), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
            / 255.0
        )
        color = o.t.geometry.Image(o.core.Tensor(np.ascontiguousarray(color)))
        intrinsic = o.core.Tensor(np.ascontiguousarray(K, np.float64))
        world_to_color = o.core.Tensor(
            np.ascontiguousarray(np.linalg.inv(color_to_world), np.float64)
        )
        args = (1.0, self.zmax + 1e-5, self.trunc / self.voxel)
        blocks = self.grid.compute_unique_block_coordinates(
            depth, intrinsic, world_to_color, *args
        )
        if blocks.shape[0] == 0:
            raise ValueError("No visible TSDF blocks within depth bounds")
        self.grid.integrate(blocks, depth, color, intrinsic, world_to_color, *args)
        self.count += 1

    def export(self, directory):
        # Open3D selects file format from the suffix. Atomic temporary files preserve it.
        directory = Path(directory)
        atomic(directory / "tsdf_volume.npz", lambda p: self.grid.save(str(p)))
        mesh = self.grid.extract_triangle_mesh(weight_threshold=0.5)
        if "positions" not in mesh.vertex or not len(mesh.vertex.positions.numpy()):
            raise ValueError("No supported TSDF zero crossing")

        def save_mesh(path):
            if not self.o.t.io.write_triangle_mesh(str(path), mesh):
                raise OSError("Failed to write the TSDF mesh")

        atomic(directory / "tsdf_surface.ply", save_mesh)
        colors = None
        if "colors" in mesh.vertex:
            colors = np.rint(mesh.vertex.colors.numpy().clip(0, 1) * 255).astype(
                np.uint8
            )
        return mesh.vertex.positions.numpy().copy(), colors


"""Disk-backed frame preparation, optional sensor calibration, registration and metric TSDF reconstruction."""

from tqdm.auto import tqdm
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree


def compressed_arrays(path, **arrays):
    def write(p):
        with p.open("wb") as fd:
            np.savez_compressed(fd, **arrays)

    return atomic(path, write)


def read_metric(path):
    a = np.asarray(load_pixels(path) if isinstance(path, Path) else path, np.float32)
    if a.ndim != 2 or not np.any(np.isfinite(a) & (a > 0)):
        raise ValueError("Expected a 2D metric optical-depth prediction")
    return a


def record_input_files(scene, fr, folder):
    # A relative, independently readable copy of all frame and calibration inputs used by this run.
    refs = {v for v in fr.values() if isinstance(v, str) and v in scene.doc["sha256"]}
    refs.update(c["file"] for c in fr.get("pose_corrections", []))
    refs.update(
        v for v in scene.doc.get("calibration", {}).values() if isinstance(v, str)
    )
    for rel in refs:
        src = scene.asset(rel)
        if src is None:
            continue
        dst = folder / rel
        if dst.is_file() and digest(dst) == scene.doc["sha256"][rel]:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        # Keep the archive independent from subsequent in-place changes to user-owned source files.
        copy_file(src, dst)


def materialize_frame(
    scene, fr, out, providers, taxonomy, version, sensor_only=False, min_clip_pixels=1
):
    fid = fr["id"]
    where = out / "intermediates" / "frames" / f"{fid:05}"
    where.mkdir(parents=True, exist_ok=True)
    event = {"id": fid}

    def asset(key):
        return scene.asset(fr.get(key))

    record_input_files(scene, fr, out / "inputs")
    rgbpath = asset("rgb")
    if not rgbpath:
        raise ValueError("Missing RGB")
    with Image.open(rgbpath) as im:
        rgb = np.array(im.convert("RGB"))
    # A content key lets different strides or depth bounds reuse the same inference.
    cache = out.parent / "frame_cache"

    def resolve(key, filename, source_reader, provider_reader):
        dest = where / filename
        supplied = asset(key)
        if supplied:
            try:
                data = source_reader(supplied)
                put_array(dest, data)
                event[key] = "supplied"
                return data
            except (ValueError, OSError) as exc:
                scene.notes.append(f"{fid}/{key}: {exc}")
        fn = providers.get(key)
        identity = hashlib.sha256(
            json.dumps([key, scene.doc["sha256"][fr["rgb"]], version]).encode()
        ).hexdigest()
        cached = cache / key / (identity + ".npy")
        if cached.is_file():
            try:
                data = provider_reader(load_pixels(cached))
                put_array(dest, data)
                event[key] = "stage cache"
                return data
            except (ValueError, OSError):
                pass
        if fn is not None:
            try:
                data = provider_reader(fn(rgb))
                put_array(cached, data)
                put_array(dest, data)
                event[key] = "computed"
                return data
            except (ValueError, RuntimeError, ImportError, OSError) as exc:
                scene.notes.append(f"{fid}/{key}: {exc}")
        dest.unlink(missing_ok=True)
        event[key] = "unavailable"
        return None

    if not sensor_only:
        resolve("prediction", "prediction_m.npy", read_metric, read_metric)
    original_path = asset("palette_mask")
    target_path = (
        asset("target_map")
        if scene.doc.get("route_taxonomy", "scannetv2") == taxonomy
        else None
    )
    # Existing original colours or a taxonomy map already provide the segmentation stage.
    if not fr.get("mask") and original_path is not None:
        mask = decode_mask(
            palette_pixels(original_path),
            "registry-rgb",
            scene.doc.get("palette_tolerance", 0),
        )
        put_array(where / "source_mask.npy", mask)
        event["mask"] = "supplied palette"
    elif not fr.get("mask") and target_path is not None:
        mask = None
        event["mask"] = "supplied target map"
    else:
        mask = resolve(
            "mask",
            "source_mask.npy",
            lambda p: decode_mask(
                load_pixels(p),
                fr.get("mask_encoding", "registry-id"),
                scene.doc.get("palette_tolerance", 0),
            ),
            lambda a: decode_mask(a, "registry-id"),
        )
    original = original_path
    if not original and fr.get("mask_encoding") == "registry-rgb":
        original = asset("mask")
    original = palette_pixels(original) if original else None
    if original is None and mask is None:
        if target_path is not None:
            a = load_pixels(target_path)
            if a.ndim != 2 or a.dtype.kind not in "iu":
                raise ValueError("Invalid supplied taxonomy label map")
            mask = np.zeros(a.shape, np.uint8)
            for index, name in enumerate(TARGET_LABELS[taxonomy]):
                matches = [
                    i
                    for i, r in enumerate(REGISTRY, 1)
                    if label_key(r[taxonomy + "_name"]) == label_key(name)
                ]
                if len(matches) == 1:
                    mask[a == index] = matches[0]
        else:
            mask = np.zeros(rgb.shape[:2], np.uint8)
        put_array(where / "source_mask.npy", mask)
    if scene.doc.get("route_taxonomy", "scannetv2") == taxonomy:
        rp, cp, mp = [asset(k) for k in ("route", "route_csv", "target_map")]
    else:
        rp, cp, mp = None, None, None
    rows, mapping, encoded = None, None, None
    if cp:
        try:
            with cp.open(encoding="utf-8-sig", newline="") as fd:
                candidates = list(csv.DictReader(fd))
            rows = [
                row
                for row in candidates
                if row.get("rgb_key") and row.get("mapped_target_name")
            ]
            if not rows:
                raise ValueError("no colour-to-target rows")
        except (OSError, ValueError, csv.Error) as exc:
            scene.notes.append(f"{fid}/route table: {exc}")
            cp = None
            rows = None
    if rp:
        try:
            mapping = {int(k): int(v) for k, v in read_json(rp).items()}
            if not mapping or any(
                min(k, v) < 0 or max(k, v) >= len(NAMES) for k, v in mapping.items()
            ):
                raise ValueError("invalid registry route")
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            scene.notes.append(f"{fid}/route JSON: {exc}")
            rp = None
            mapping = None
    if mp:
        try:
            encoded = load_pixels(mp)
            shape = original.shape[:2] if original is not None else mask.shape
            if (
                encoded.shape != shape
                or encoded.dtype.kind not in "iu"
                or encoded.min() < -1
                or encoded.max() >= len(TARGET_LABELS[taxonomy])
            ):
                raise ValueError("invalid dimensions or target IDs")
        except (OSError, ValueError) as exc:
            scene.notes.append(f"{fid}/target map: {exc}")
            mp = None
            encoded = None
    route_cache = where / "routing"
    key_inputs = [
        taxonomy,
        version,
        min_clip_pixels,
        scene.doc.get("palette_tolerance", 0),
    ]
    for x in (rgb, mask, original):
        key_inputs.append(
            None
            if x is None
            else [list(x.shape), hashlib.sha256(x.tobytes()).hexdigest()]
        )
    key_inputs.extend(digest(p) if p else "" for p in (rp, cp, mp))
    key = hashlib.sha256(json.dumps(key_inputs).encode()).hexdigest()
    strict_clip = bool(providers.get("strict_clip"))
    if strict_clip and not providers.get("clip_crop"):
        raise RuntimeError("CLIP evidence mode requires a configured CLIP provider")

    supplied = any(p is not None for p in (rp, cp, mp))
    policy = (
        "supplied"
        if supplied
        else (
            "custom"
            if "route" in providers
            else "clip"
            if "clip_crop" in providers
            else "registry"
        )
    )
    base = cache / "routing" / key
    shared = base / policy
    names = [
        "remap_table.csv",
        "label_map.npy",
        "target_labels.json",
        "ifc_registry_ids.npy",
        "palette_preserved_seg.png",
    ]

    def marker_valid(directory):
        try:
            record = read_json(directory / "complete.json")
            return all(
                (directory / n).is_file() and digest(directory / n) == record[n]
                for n in names
            )
        except (OSError, ValueError, KeyError):
            return False

    candidates = (
        [base / "clip", base / "custom", shared] if policy == "registry" else [shared]
    )
    cached_match = next((p for p in candidates if marker_valid(p)), None)
    if cached_match:
        for n in names:
            copy_file(cached_match / n, route_cache / n)
        event["route"] = "stage cache"
    else:
        routed_by_cache = any(p is not None for p in (rp, cp, mp))
        if not routed_by_cache and "route" in providers and mask is not None:
            mapping = providers["route"](rgb, mask)
        scorer = None if routed_by_cache else providers.get("clip_crop")
        event["route"] = (
            "supplied"
            if routed_by_cache
            else (
                "CLIP + registry" if scorer else ("custom" if mapping else "registry")
            )
        )

        def run_routing(score):
            route_frame(
                rgb,
                original,
                mask,
                taxonomy,
                route_cache,
                cached_rows=rows,
                cached_map=encoded,
                mapping=mapping,
                score_crop=score,
                tolerance=scene.doc.get("palette_tolerance", 0),
                min_clip_pixels=min_clip_pixels,
                require_clip_evidence=strict_clip and not supplied,
            )

        try:
            run_routing(scorer)
        except (ImportError, RuntimeError, OSError, ValueError) as exc:
            if scorer is None:
                raise
            if strict_clip:
                raise RuntimeError(
                    f"{fid}: real CLIP inference failed; no registry result will be labelled VLM"
                ) from exc
            scene.notes.append(f"{fid}/CLIP: {exc}")
            event["route"] = "registry (CLIP unavailable)"
            run_routing(None)
        if event["route"] != "registry (CLIP unavailable)":
            for n in names:
                copy_file(route_cache / n, shared / n)
            put_json(shared / "complete.json", {n: digest(shared / n) for n in names})
    put_json(
        where / "source.json",
        {
            "frame": fr,
            "sha256": {
                s: scene.doc["sha256"][s]
                for s in fr.values()
                if isinstance(s, str) and s in scene.doc["sha256"]
            },
            "stages": event,
        },
    )
    return where, event


def calibration_fit(pairs, mode):
    if not pairs:
        return None
    x, y = np.concatenate(pairs).T
    if len(x) < 24:
        return None
    a, b = float(np.median(y / x)), 0.0
    if mode == "triplet_affine":
        if np.percentile(x, 90) - np.percentile(x, 10) < 0.10:
            return None
        for _ in range(3):
            r = a * x + b - y
            bound = max(0.015, 2.5 * 1.4826 * np.median(np.abs(r - np.median(r))))
            keep = np.abs(r - np.median(r)) <= bound
            if keep.sum() < 24:
                return None
            a, b = np.linalg.lstsq(
                np.column_stack((x[keep], np.ones(keep.sum()))), y[keep], rcond=None
            )[0]
    if not np.isfinite([a, b]).all() or a <= 0:
        return None
    return {
        "scale": float(a),
        "offset_m": float(b),
        "pairs": len(x),
        "median_abs_residual_m": float(np.median(np.abs(a * x + b - y))),
    }


def _base_reconstruct_frames(
    scene, out, providers, step, taxonomy, use_icp, version, options
):
    zmin, zmax = options["depth_range"]
    voxel, band, icpv = (
        options["tsdf_voxel"],
        options["sdf_trunc"],
        options["icp_voxel"],
    )
    mode = options["depth_mode"]
    cal = scene.doc.get("calibration", {})
    raw = {f["id"]: f for f in scene.doc["frames"]}
    if not raw:
        return None, [], False
    staged = scene.doc.get("sampling", {})
    choice = options["stride"]
    limit = options["last_frame"]
    if (
        staged
        and choice
        and (
            choice < staged["stride"]
            or (options["neighbors"] and not staged["neighbors"])
        )
    ):
        raise ValueError(
            "The staged input lacks the requested cadence or neighbors. Open the stride-30 ±1 copy."
        )
    if not choice and not staged:
        if limit >= 0:
            raw = {k: v for k, v in raw.items() if k <= limit}
        plan = {
            "frames": [
                {"id": k, "links": [[k, 0]], "endpoint": False} for k in sorted(raw)
            ],
            "missing_rgb": [],
        }
    else:
        plan = stride_plan(
            raw,
            choice or staged["stride"],
            limit,
            options["neighbors"],
            options["include_last"],
        )
        if staged:
            plan["source_last"] = staged["source_last"]
    put_json(out / "sampling.json", plan)
    selected = [raw[r["id"]] for r in plan["frames"]]
    meta = {
        k: v
        for k, v in scene.doc.items()
        if k not in ("frames", "assets", "sampling", "sha256")
    }
    refs = {
        v
        for row in [*selected, meta.get("calibration", {})]
        for v in row.values()
        if isinstance(v, str) and v in scene.doc["sha256"]
    }
    refs.update(c["file"] for row in selected for c in row.get("pose_corrections", []))
    put_json(
        out / "inputs" / "manifest.json",
        {
            **meta,
            "frames": selected,
            "assets": {},
            "sampling": plan,
            "sha256": {v: scene.doc["sha256"][v] for v in sorted(refs)},
        },
    )
    events = []
    by_frame = {}
    groups = {}
    for record in tqdm(
        plan["frames"], desc="Preparing frame intermediates", unit="frame"
    ):
        fid = record["id"]
        fr = raw[fid]
        pairs = record["links"]
        group = pairs[0][0] if pairs else fid
        try:
            folder, event = materialize_frame(
                scene,
                fr,
                out,
                providers,
                taxonomy,
                version,
                mode == "sensor",
                options["min_clip_pixels"],
            )
        except (ValueError, OSError, RuntimeError, KeyError) as exc:
            events.append({"id": fid, "fusion": "skipped", "reason": str(exc)})
            continue
        events.append(event)
        event["group"] = group
        event["endpoint"] = bool(record["endpoint"])
        by_frame[fid] = (folder, event, fr)
        groups.setdefault(group, []).append(fid)
    kp = scene.asset(cal.get("K"))
    if not kp:
        scene.notes.append(
            "RGB camera intrinsics missing; per-frame stages are available."
        )
        for event in events:
            event.update(fusion="skipped", reason="Missing RGB intrinsics")
        put_json(out / "frame_stages.json", events)
        return None, events, False
    K0 = np.loadtxt(kp)
    try:
        color_to_pose = camera_to_pose(scene, "color", require=(mode != "prediction"))
    except ValueError as exc:
        for event in events:
            event.update(fusion="skipped", reason=str(exc))
        scene.notes.append(str(exc))
        put_json(out / "frame_stages.json", events)
        return None, events, False
    gains = {}
    if mode in ("triplet_scale", "triplet_affine", "sensor"):
        for group, members in tqdm(
            groups.items(), desc="Depth calibration", unit="group"
        ):
            samples = []
            used = []
            for fid in members:
                folder, event, fr = by_frame[fid]
                try:
                    with Image.open(scene.asset(fr["rgb"])) as im:
                        w, h = im.size
                    Kc = camera_K(K0, cal.get("size", (w, h)), (h, w))
                    sensor = project_sensor(scene, fr, (h, w), Kc, color_to_pose)
                    put_array(folder / "sensor_on_rgb_m.npy", sensor)
                    if mode == "sensor" or not (folder / "prediction_m.npy").is_file():
                        continue
                    pred = np.load(folder / "prediction_m.npy", allow_pickle=False)
                    pred = np.asarray(
                        Image.fromarray(pred).resize((w, h), Image.Resampling.NEAREST)
                    )
                    valid = (
                        np.isfinite(pred)
                        & (pred > 0)
                        & (sensor >= zmin)
                        & (sensor <= zmax)
                    )
                    px = np.flatnonzero(valid)
                    if px.size:
                        px = px[:: max(1, int(np.ceil(px.size / 6000)))]
                        samples.append(
                            np.column_stack((pred.flat[px], sensor.flat[px]))
                        )
                        used.append(fid)
                except (ValueError, OSError, KeyError) as exc:
                    (folder / "sensor_on_rgb_m.npy").unlink(missing_ok=True)
                    event["sensor_calibration"] = str(exc)
            if mode != "sensor":
                fit = calibration_fit(samples, mode)
                if fit:
                    gains[group] = fit
                put_json(
                    out / "calibration_groups" / f"{group:05}.json",
                    {
                        "anchor": group,
                        "selected": members,
                        "measured_frames": used,
                        "method": mode,
                        "fit": fit,
                    },
                )
    map3 = SurfaceMap(icpv)
    vol = None
    chain = "start"
    for fid, (folder, event, fr) in tqdm(
        by_frame.items(), desc="ICP and TSDF", unit="frame"
    ):
        group = event["group"]
        if (
            options["neighbors"]
            and not options["fuse_neighbors"]
            and fid != group
            and not event.get("endpoint")
        ):
            event["fusion"] = "calibration neighbor only"
            continue
        try:
            with Image.open(scene.asset(fr["rgb"])) as im:
                rgb = np.array(im.convert("RGB"))
            path = folder / (
                "sensor_on_rgb_m.npy" if mode == "sensor" else "prediction_m.npy"
            )
            if not path.is_file():
                raise ValueError("Selected depth source unavailable")
            z = read_metric(path)
            valid = np.isfinite(z) & (z > 0)
            if mode.startswith("triplet"):
                if group not in gains:
                    raise ValueError(
                        "Insufficient sensor correspondences for group fit"
                    )
                z = z * gains[group]["scale"] + gains[group]["offset_m"]
            z = np.where(valid & (z >= zmin) & (z <= zmax), z, 0).astype(np.float32)
            put_array(folder / "depth_used_m.npy", z)
            K = camera_K(K0, cal.get("size", [rgb.shape[1], rgb.shape[0]]), z.shape)
            pp = scene.asset(fr.get("pose"))
            if pp is None:
                raise ValueError("Missing camera pose")
            T = rigid(np.loadtxt(pp)) @ color_to_pose
            originals = []
            for corr in fr.get("pose_corrections", []):
                cp = scene.asset(corr["file"])
                if cp is None:
                    raise ValueError("Missing declared research pose correction")
                Tc = rigid(np.loadtxt(cp))
                kind = corr["kind"]
                if kind == "absolute-color-to-world":
                    T = Tc
                elif kind == "left-world-delta":
                    T = Tc @ T
                else:
                    raise ValueError("Unknown pose correction convention")
                originals.append({"kind": kind, "file": corr["file"]})
            for name, matrix in (("pose_seed.txt", T), ("K_used.txt", K)):
                atomic(folder / name, lambda p: np.savetxt(p, matrix, fmt="%.12g"))
            labs = np.load(
                folder / "routing" / "ifc_registry_ids.npy", allow_pickle=False
            )
            cloud = observed_cloud(rgb, labs, z, K, T, step)
            compressed_arrays(
                folder / "backprojected.npz",
                xyz=cloud[0].astype("f4"),
                rgb=cloud[1],
                label=cloud[2],
                normal=cloud[3].astype("f4"),
            )
            key = hashlib.sha256(
                chain.encode() + z.tobytes() + T.tobytes() + labs.tobytes()
            ).hexdigest()
            cached = folder / "icp.json"
            prev = read_json(cached) if cached.is_file() else {}
            if prev.get("input_chain") == key:
                delta = rigid(prev["delta_world"])
                history = prev["passes"]
                event["registration"] = "run cache"
            elif use_icp:
                target = map3.local(cloud[0], 4 * icpv) if map3.tiles else None
                delta, history = register_to_map(
                    cloud, target, icpv, options["colored_icp"]
                )
                event["registration"] = (
                    "seed"
                    if target is None
                    else (
                        "refined"
                        if any(
                            s.get("matches", 0) >= 8
                            and s.get("status") != "unstable step rejected"
                            for s in history
                        )
                        else "seed retained (no valid update)"
                    )
                )
            else:
                delta, history = np.eye(4), [{"status": "source poses only"}]
                event["registration"] = "source"
            fixed = delta @ T
            put_json(
                cached,
                {
                    "input_chain": key,
                    "source_corrections": originals,
                    "delta_world": delta.tolist(),
                    "passes": history,
                },
            )
            atomic(
                folder / "pose_refined.txt", lambda p: np.savetxt(p, fixed, fmt="%.12g")
            )
            moved = move_observations(cloud, delta)
            if vol is None:
                vol = SignedVolume(voxel, band, zmax)
            vol.integrate(z, rgb, K, fixed)
            map3.add(moved)
            compressed_arrays(
                folder / "registered.npz",
                xyz=moved[0].astype("f4"),
                rgb=moved[1],
                label=moved[2],
                normal=moved[3].astype("f4"),
            )
            chain = hashlib.sha256(key.encode() + fixed.tobytes()).hexdigest()
            event.update(fusion="included", valid_depth_pixels=int(np.count_nonzero(z)))
        except (ValueError, OSError, KeyError, np.linalg.LinAlgError) as exc:
            event.update(fusion="skipped", reason=str(exc))
    put_json(out / "frame_stages.json", events)
    if vol is None or not vol.count:
        return None, events, False
    verts, tsdf_rgb = vol.export(out)
    points, colors, labels, _ = map3.arrays()
    dist, idx = cKDTree(points).query(verts)
    cloud = (
        verts.astype(np.float32),
        tsdf_rgb if tsdf_rgb is not None else colors[idx],
        np.where(dist <= max(icpv * 2, voxel * 2), labels[idx], 0).astype(np.uint8),
    )
    put_json(
        out / "tsdf_parameters.json",
        {
            "units": "metres",
            "depth_source": mode,
            "depth_interval": list(options["depth_range"]),
            "voxel_m": voxel,
            "sdf_trunc_m": band,
            "integrated_frames": vol.count,
            "surface_vertices": len(verts),
            "volume": "Open3D VoxelBlockGrid",
            "camera_pose": "color camera to world; TSDF input is its inverse",
        },
    )
    complete = not plan.get("missing_rgb") and all(
        e.get("fusion") in ("included", "calibration neighbor only")
        and e.get("mask") != "unavailable"
        and "unavailable" not in e.get("route", "")
        for e in events
    )
    return cloud, events, complete


reconstruct_frames = _base_reconstruct_frames


"""Resume a scene from verified frame intermediates, paired point clouds or a finished IFC."""

import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image


def usable(path, reader, notes, label):
    if path is None or not Path(path).is_file():
        return None
    try:
        return reader(path)
    except (
        OSError,
        ValueError,
        TypeError,
        RuntimeError,
        KeyError,
        IndexError,
        EOFError,
    ) as err:
        notes.append(f"{label}: {err}")
        return None


def depth_meters(array):
    d = np.asarray(array, np.float32)
    if d.ndim != 2 or not np.any(np.isfinite(d) & (d > 0.05) & (d < 30)):
        raise ValueError("Expected a 2D optical-depth map in metres")
    return d


def route_table(mapping):
    if not isinstance(mapping, dict):
        raise ValueError("Expected a source-to-target ID object")
    table = {}
    for key, value in mapping.items():
        k, v = int(key), int(value)
        if min(k, v) < 0 or max(k, v) >= len(NAMES):
            raise ValueError("Route ID outside registry")
        table[k] = v
    if not table:
        raise ValueError("Empty routing table")
    return table


def npz_cloud(path):
    with np.load(path, allow_pickle=False) as data:
        xyz, rgb, lab = [data[key] for key in ("xyz", "rgb", "label")]
    if (
        not len(xyz)
        or xyz.ndim != 2
        or xyz.shape[1] != 3
        or rgb.shape != xyz.shape
        or lab.shape != (len(xyz),)
        or rgb.dtype != np.uint8
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("Invalid cloud arrays")
    decode_mask(lab[None, :], "registry-id")
    return xyz.astype(np.float32), rgb, lab.astype(np.uint8)


def put_cloud(path, cloud):
    def write(p):
        with p.open("wb") as file:
            np.savez_compressed(file, xyz=cloud[0], rgb=cloud[1], label=cloud[2])

    return atomic(path, write)


def paired_cloud(scene, assets):
    p = scene.asset(assets.get("rgb_ply"))
    s = scene.asset(assets.get("semantic_ply"))
    if not p and not s:
        return None
    xyz, rgb = read_ply(p or s)
    labels = np.zeros(len(xyz), np.uint8)
    if not p:
        rgb = None
    if s:
        pts, colors = read_ply(s)
        if (
            colors is None
            or pts.shape != xyz.shape
            or not np.allclose(pts, xyz, atol=1e-5, rtol=0)
        ):
            scene.notes.append(
                "Semantic PLY does not align vertex for vertex; using RGB points alone."
            )
        else:
            labels = decode_mask(
                colors.reshape(-1, 1, 3),
                "registry-rgb",
                scene.doc.get("palette_tolerance", 0),
            ).ravel()
    if rgb is None:
        rgb = np.full((len(xyz), 3), 180, np.uint8)
    return xyz, rgb, labels


def replay(
    scene,
    run_root,
    providers=None,
    provider_version="",
    goal="auto",
    pixel_step=3,
    taxonomy="scannetv2",
    use_icp=True,
    stride=None,
    last_frame=-1,
    neighbors=True,
    include_last=True,
    fuse_neighbors=True,
    depth_min=0.30,
    depth_max=3.00,
    depth_mode="prediction",
    tsdf_voxel=0.02,
    sdf_trunc=0.06,
    icp_voxel=0.03,
    colored_icp=False,
    min_clip_pixels=1,
):
    providers = providers or {}
    if providers and not provider_version:
        raise ValueError("Choose a provider version for the run cache")
    if goal not in ("auto", "all", "reconstruct"):
        raise ValueError("Use auto, all or reconstruct")
    if taxonomy + "_name" not in REGISTRY[0]:
        raise ValueError("Unsupported target taxonomy")
    if not (
        0 < depth_min < depth_max
        and 0 < tsdf_voxel <= sdf_trunc
        and icp_voxel > 0
        and pixel_step >= 1
        and min_clip_pixels >= 1
    ):
        raise ValueError(
            "Check the depth interval, pixel step, voxel sizes and TSDF band"
        )
    if depth_mode not in ("prediction", "triplet_scale", "triplet_affine", "sensor"):
        raise ValueError("Unknown depth source")
    options = dict(
        stride=stride,
        last_frame=last_frame,
        neighbors=neighbors,
        include_last=include_last,
        fuse_neighbors=fuse_neighbors,
        depth_range=[depth_min, depth_max],
        depth_mode=depth_mode,
        tsdf_voxel=tsdf_voxel,
        sdf_trunc=sdf_trunc,
        icp_voxel=icp_voxel,
        colored_icp=colored_icp,
        min_clip_pixels=min_clip_pixels,
    )
    settings = [
        scene.doc,
        pixel_step,
        taxonomy,
        use_icp,
        sorted(providers),
        provider_version,
        options,
        goal,
        "replay-v2.1",
    ]
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    out = Path(run_root) / scene.id / key
    out.mkdir(parents=True, exist_ok=True)
    # Reuse the whole run only after verifying every recorded output, including per-frame intermediates.
    marker = out / "complete.json"
    if marker.is_file():
        try:
            checks = read_json(marker)
            if checks and all(
                (out / n).is_file() and digest(out / n) == sha
                for n, sha in checks.items()
            ):
                prior = read_json(out / "report.json")
                return out, prior
        except (KeyError, ValueError, OSError):
            pass
    assets = scene.doc.get("assets", {})
    report = {
        "scene": scene.id,
        "source": scene.doc.get("provenance", "User bundle"),
        "stages": {},
        "frames": [],
        "settings": {
            **options,
            "taxonomy": taxonomy,
            "pixel_step": pixel_step,
            "use_icp": use_icp,
            "provider_version": provider_version,
        },
    }
    stages = report["stages"]
    files = {}
    for role in ("enriched_ifc", "low_lod_ifc", "baseline_ifc", "reconstructed_ifc"):
        path = scene.asset(assets.get(role))
        summary = usable(path, inspect_ifc, scene.notes, role)
        if summary is not None:
            dst = out / (role + ".ifc")
            if not dst.is_file() or digest(dst) != digest(path):
                copy_file(path, dst)
            files[role] = dst
            stages[role] = "supplied"
            report[role] = summary
    derived = out / "baseline.ifc"
    if (
        goal != "reconstruct"
        and not files
        and usable(derived, inspect_ifc, scene.notes, "previous IFC") is not None
    ):
        files["baseline_ifc"] = derived
        stages["baseline_ifc"] = "run cache"
    frame_request = goal == "reconstruct" and bool(scene.doc["frames"])
    cloud = usable(
        None if frame_request else scene.asset(assets.get("cloud")),
        npz_cloud,
        scene.notes,
        "supplied cloud",
    )
    if cloud is not None:
        stages["cloud"] = "supplied"
    if (
        not frame_request
        and cloud is None
        and (assets.get("rgb_ply") or assets.get("semantic_ply"))
    ):
        try:
            cloud = paired_cloud(scene, assets)
            if cloud is not None:
                stages["cloud"] = "supplied PLY"
        except (OSError, ValueError, RuntimeError, KeyError) as err:
            scene.notes.append(f"PLY: {err}")
    cloudfile = out / "cloud.npz"
    complete = True
    if cloud is None and goal != "reconstruct":
        cloud = usable(cloudfile, npz_cloud, scene.notes, "previous cloud")
        if cloud is not None:
            stages["cloud"] = "run cache"
    from_frames = goal == "reconstruct" and bool(scene.doc["frames"])
    if from_frames or (
        cloud is None and (not files or goal == "all") and scene.doc["frames"]
    ):
        cloud, report["frames"], complete = reconstruct_frames(
            scene,
            out,
            providers,
            pixel_step,
            taxonomy,
            use_icp,
            provider_version,
            options,
        )
        stages["cloud"] = (
            ("TSDF surface" if complete else "partial TSDF surface")
            if cloud is not None
            else "unavailable"
        )
        if cloud is not None:
            for kind, n in (
                ("tsdf_volume", "tsdf_volume.npz"),
                ("tsdf_mesh", "tsdf_surface.ply"),
            ):
                files[kind] = out / n
        stages["reconstruction"] = "from frames"
    elif goal == "reconstruct" and not scene.doc["frames"]:
        stages["reconstruction"] = "results-only bundle"
    if cloud is not None:
        cloudfile = cloudfile if complete else out / "partial_cloud.npz"
        if stages["cloud"] != "run cache":
            put_cloud(cloudfile, cloud)
        files["cloud"] = cloudfile
        report["points"] = len(cloud[0])
        for role, colors in (("rgb", cloud[1]), ("semantics", COLORS[cloud[2]])):
            ply = out / (cloudfile.stem + "_" + role + ".ply")
            if not ply.is_file() or stages["cloud"] != "run cache":
                write_ply(ply, cloud[0], colors)
        if from_frames or not files.keys() & {
            "enriched_ifc",
            "low_lod_ifc",
            "baseline_ifc",
        }:
            elements = fit_elements(cloud)
            if elements:
                dest = derived if complete else out / "partial_baseline.ifc"
                write_ifc(dest, elements)
                put_json(out / (dest.stem + "_elements.json"), elements)
                role = (
                    "reconstructed_ifc"
                    if "baseline_ifc" in files and files["baseline_ifc"] != derived
                    else "baseline_ifc"
                )
                files[role] = dest
                stages[role] = "fitted public baseline"
            else:
                stages["baseline_ifc"] = "no supported labelled components"
    elif files and not from_frames:
        stages["cloud"] = "upstream skipped"
    if "baseline_ifc" in files:
        report["baseline_ifc"] = inspect_ifc(files["baseline_ifc"])
    for role in ("gsplat", "preview"):
        cached = scene.asset(assets.get(role))
        if cached:

            def media_ok(p):
                with Image.open(p) as im:
                    im.verify()
                return True

            if usable(cached, media_ok, scene.notes, role):
                dest = out / (role + cached.suffix.lower())
                copy_file(cached, dest)
                files[role] = dest
                stages[role] = "supplied render"
    report["files"] = {k: v.name for k, v in files.items()}
    report["notes"] = list(dict.fromkeys(scene.notes))
    put_json(out / "report.json", report)
    if (
        complete
        and files
        and report["frames"]
        and stages.get("reconstruction") == "from frames"
    ):
        keep = [
            p
            for p in out.rglob("*")
            if p.is_file()
            and p != marker
            and (
                p.is_relative_to(out / "inputs")
                or p.is_relative_to(out / "intermediates")
                or p.is_relative_to(out / "calibration_groups")
                or p.parent == out
            )
        ]
        put_json(marker, {p.relative_to(out).as_posix(): digest(p) for p in keep})
    return out, report


def handoff(out, dest):
    from tempfile import TemporaryDirectory

    out = Path(out)
    r = read_json(out / "report.json")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        manifest = {
            "format": "autorgb2bim.scene.v1",
            "scene": r["scene"],
            "provenance": r["source"],
            "calibration": {},
            "frames": [],
            "assets": {},
        }
        for key, name in r["files"].items():
            if key not in (
                "cloud",
                "baseline_ifc",
                "low_lod_ifc",
                "reconstructed_ifc",
                "enriched_ifc",
                "gsplat",
                "preview",
            ):
                continue
            rel = "assets/" + name
            copy_file(out / name, root / rel)
            manifest["assets"][key] = rel
        seal(root, manifest)
        return make_bundle(root, dest)


def intermediate_archive(out, dest):
    """Local analysis archive with an integrity index; the result-only handoff is separate."""
    from zipfile import ZipFile, ZIP_DEFLATED

    out = Path(out)
    report = read_json(out / "report.json")
    members = set(report["files"].values()) | {
        "report.json",
        "sampling.json",
        "frame_stages.json",
        "tsdf_parameters.json",
    }
    members.update(p.name for p in out.glob("*_elements.json"))
    members.update(p.name for p in out.glob("cloud*.ply"))
    for name in ("inputs", "intermediates", "calibration_groups"):
        members.update(
            p.relative_to(out).as_posix()
            for p in (out / name).rglob("*")
            if p.is_file()
        )
    members = sorted(n for n in members if (out / n).is_file())

    source_doc = read_json(out / "inputs" / "manifest.json")
    # Keep a single root manifest for the scene loader. The native input inventory remains inspectable.
    entries = {
        ("inputs/source_manifest.json" if n == "inputs/manifest.json" else n): n
        for n in members
    }
    checks = {rel: digest(out / n) for rel, n in entries.items()}

    def input_entry(row):
        ret = {}
        for key, value in row.items():
            if isinstance(value, str) and value in source_doc["sha256"]:
                rel = "inputs/" + value
                if rel in checks:
                    ret[key] = rel
            elif key == "pose_corrections":
                ret[key] = [
                    {**item, "file": "inputs/" + item["file"]}
                    for item in value
                    if "inputs/" + item["file"] in checks
                ]
            else:
                ret[key] = value
        return ret

    frames = []
    for original in source_doc["frames"]:
        frame = input_entry(original)
        prefix = f"intermediates/frames/{frame['id']:05}/"
        wire = {
            "prediction": "prediction_m.npy",
            "mask": "source_mask.npy",
            "route_csv": "routing/remap_table.csv",
            "target_map": "routing/label_map.npy",
            "palette_mask": "routing/palette_preserved_seg.png",
        }
        for key, name in wire.items():
            if prefix + name in checks:
                frame[key] = prefix + name
                if key == "mask":
                    frame["mask_encoding"] = "registry-id"
        frames.append(frame)
    replayable = {
        **source_doc,
        "frames": frames,
        "calibration": input_entry(source_doc.get("calibration", {})),
        "assets": {k: v for k, v in report["files"].items() if v in checks},
        "route_taxonomy": report.get("settings", {}).get("taxonomy", "scannetv2"),
        "sha256": checks,
    }

    def write(p):
        with ZipFile(p, "w", ZIP_DEFLATED, allowZip64=True) as z:
            for rel, n in entries.items():
                z.write(out / n, rel)
            z.writestr("manifest.json", json.dumps(replayable, indent=2))
            z.writestr("SHA256.json", json.dumps(checks, indent=2))

    return atomic(dest, write)
