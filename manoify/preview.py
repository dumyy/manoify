"""Headless diagnostic plots. White rings are observed landmarks."""

import itertools

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def preview(
    filename, points, result, vertices=None, faces=None, *, unit=None, input_faces=None
):
    width, height = 1248, 498
    im = Image.new("RGB", (2 * width, 2 * height), "#101927")
    draw = ImageDraw.Draw(im)
    ink, muted = "#eef5fc", "#a9bcd0"
    colors = ["#ffa46d", "#57debd", "#6bbaff", "#be9ffc", "#ff88ae"]

    def label(x, y, text, size, fill=ink):
        draw.text(
            (2 * x, 2 * y), text, font=ImageFont.load_default(size=2 * size), fill=fill
        )

    def viewport(p, center, scale, column):
        return (p - center) * scale * 2 + [2 * (214 + 410 * column), 538]

    def frame(p):
        low, high = p.min(0), p.max(0)
        return (low + high) / 2, 300 / max((high - low).max(), 1e-6)

    def dots(p, mask):
        for (x, y), visible in zip(p, mask):
            if visible:
                draw.ellipse((x - 10, y - 10, x + 10, y + 10), outline=ink, width=3)

    def bones(p, mask):
        for i, color in enumerate(colors):
            ids = [0, *range(1 + 4 * i, 5 + 4 * i)]
            for a, b in itertools.pairwise(ids):
                if mask[a] and mask[b]:
                    draw.line([tuple(p[a]), tuple(p[b])], color, 6)
                if mask[b]:
                    x, y = p[b]
                    draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=color)
        x, y = p[0]
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=ink)

    def mesh(v, col, a, b, triangles=faces):
        px = viewport(v[:, :2], a, b, col)
        tri = v[triangles]
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normals /= np.maximum(1e-10, np.linalg.norm(normals, axis=1, keepdims=True))
        intensity = np.clip(normals @ np.array([-0.38, -0.56, -0.73]), 0, 1)
        for i in tri[:, :, 2].mean(1).argsort()[::-1]:
            shade = tuple(
                (
                    np.array([44, 85, 112]) + np.array([150, 155, 135]) * intensity[i]
                ).astype(int)
            )
            draw.polygon([tuple(t) for t in px[triangles[i]]], fill=shade)

    dim = 3 if unit else 2
    src = np.asarray(points, dtype=float)
    valid = (
        src[:, dim] > 0 if src.shape[1] == dim + 1 else np.ones(len(src), dtype=bool)
    )
    src = src[:, :dim] / (1000 if unit == "mm" else 1)
    xyz = np.asarray(result.get("observation_joints_m", result["joints_m"]))
    uv = xyz[:, :2] if unit else np.asarray(result["projected_px"])
    label(32, 20, "manoify", 30)
    label(
        180,
        30,
        result["model"].upper() + "   /   " + result["side"].upper() + " HAND",
        15,
        muted,
    )
    replay = result.get("input_type") == "mano45"
    is_mesh = result.get("input_type") in ("mano_vertices", "surface", "mano45")
    label(
        933,
        26,
        "MANO parameter replay"
        if replay
        else f"Vertex Chamfer   {result['chamfer_mm']:.2f} mm"
        if input_faces is not None
        else f"Vertex error   {result['mean_error_mm']:.4f} mm"
        if is_mesh
        else f"Mean 3D error   {result['mean_error_mm']:.2f} mm"
        if unit
        else f"Mean reprojection error   {result['mean_error_px']:.2f} px",
        18,
        colors[1],
    )
    for i, title in enumerate(
        (
            "01    Decoded joints"
            if replay
            else "01    Input mesh"
            if is_mesh
            else "01    Observations",
            "02    Decoded mesh"
            if replay
            else "02    Fit in XY"
            if unit
            else "02    Reprojection",
            "03    Rotated 3D view",
        )
    ):
        x = 20 + 410 * i
        draw.rounded_rectangle(
            (2 * x, 134, 2 * (x + 388), 902), radius=24, fill="#19283b"
        )
        label(x + 18, 80, title, 18)
    if is_mesh:
        center, scale = frame(np.vstack((src[valid, :2], vertices[:, :2])))
        if replay:
            bones(viewport(uv, center, scale, 0), np.ones(21, bool))
        else:
            triangles = np.asarray(faces if input_faces is None else input_faces)
            mesh(src, 0, center, scale, triangles[valid[triangles].all(1)])
        mesh(vertices, 1, center, scale)
    else:
        center, scale = frame(np.vstack((src[valid, :2], uv)))
        dots(viewport(src[:, :2], center, scale, 0), valid)
        bones(viewport(uv, center, scale, 1), np.ones(21, bool))
        dots(viewport(src[:, :2], center, scale, 1), valid)
    angle = np.deg2rad(57)
    c, s = np.cos(angle), np.sin(angle)
    turn = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    side = ((xyz if vertices is None else vertices) - xyz[0]) @ turn
    bounds = side[:, :2]
    if unit and not is_mesh:
        rotated = ((src - xyz[0]) @ turn)[:, :2]
        bounds = np.vstack((bounds, rotated[valid]))
    center, scale = frame(bounds)
    if vertices is None:
        bones(viewport(side[:, :2], center, scale, 2), np.ones(21, bool))
    else:
        mesh(side, 2, center, scale)
    if unit and not is_mesh:
        dots(viewport(rotated, center, scale, 2), valid)
    label(
        32,
        465,
        "Decoded directly from the supplied MANO parameters. The last panel rotates the mesh by 57 degrees."
        if replay
        else "Input and reconstruction share the same scale. The last panel rotates the reconstruction by 57 degrees."
        if is_mesh
        else "White rings show measured joints in both views. Unobserved joints are inferred."
        if unit
        else "White rings show observed points. The rotated view shows one possible 3D solution.",
        16,
        muted,
    )
    im.resize((width, height), Image.Resampling.LANCZOS).save(filename)
