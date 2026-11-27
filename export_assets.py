"""Textured mill-scale assemblies and a gray-white rippled weld bead.

Bead shape follows short-circuit GMAW / MAG practice used by the process cards:
a convex fillet (or a cap on flat butts) with closely spaced freeze ripples.
Solidified carbon-steel weld metal is gray-white, not glowing and not a tube of spheres.
"""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, UsdShade, Sdf, Gf, Vt, UsdPhysics

B = Path(__file__).resolve().parent
ASSETS = B / "assets"
ASSETS.mkdir(exist_ok=True)


def _periodic_noise(rng, size, cells, octaves=4):
    image = np.zeros((size, size), np.float32)
    amplitude = 1.0
    total = 0.0
    grid = cells
    for _ in range(octaves):
        values = rng.random((grid, grid)).astype(np.float32)
        ys = np.linspace(0, grid, size, endpoint=False)
        xs = np.linspace(0, grid, size, endpoint=False)
        y0 = np.floor(ys).astype(np.int32) % grid
        x0 = np.floor(xs).astype(np.int32) % grid
        y1 = (y0 + 1) % grid
        x1 = (x0 + 1) % grid
        fy = (ys - np.floor(ys))[:, None]
        fx = (xs - np.floor(xs))[None, :]
        sample = (
            values[y0[:, None], x0[None, :]] * (1 - fx) * (1 - fy)
            + values[y0[:, None], x1[None, :]] * fx * (1 - fy)
            + values[y1[:, None], x0[None, :]] * (1 - fx) * fy
            + values[y1[:, None], x1[None, :]] * fx * fy
        )
        image += amplitude * sample
        total += amplitude
        amplitude *= 0.55
        grid *= 2
    return image / total


def plate_texture(seed, rust, darkness):
    """Hot-rolled carbon steel: dark mill scale, fine grain, small rust specks.

    Large orange blobs read as paint. Real plate in the shop photos is a
    low-contrast gray-brown with scratches and freckles of rust.
    """
    rng = np.random.default_rng(seed)
    size = 1024
    grain = _periodic_noise(rng, size, 48, 5)
    mottling = _periodic_noise(rng, size, 5, 3)
    # Pixel values are sRGB. Around 0.3 the plate falls to black in the render.
    base = np.array([0.56, 0.58, 0.60], np.float32) * darkness
    image = np.ones((size, size, 3), np.float32) * base
    image *= (0.86 + 0.14 * grain)[..., None]
    image *= (0.92 + 0.08 * mottling)[..., None]
    yy, xx = np.ogrid[0:size, 0:size]
    for _ in range(7):
        center_y = int(rng.integers(0, size))
        center_x = int(rng.integers(0, size))
        radius = float(rng.uniform(70, 220))
        mask = np.exp(-((yy - center_y) ** 2 + (xx - center_x) ** 2) / (2.0 * radius * radius))
        tint = base * float(rng.uniform(0.72, 1.18))
        image = image * (1.0 - 0.35 * mask[..., None]) + tint * 0.35 * mask[..., None]
    speck = np.zeros((size, size), np.float32)
    for _ in range(int(50 + 70 * rust)):
        center_y = int(rng.integers(0, size))
        center_x = int(rng.integers(0, size))
        radius = float(rng.uniform(1.2, 4.5))
        speck += np.exp(-((yy - center_y) ** 2 + (xx - center_x) ** 2) / (2.0 * radius * radius))
    speck = np.clip(speck, 0.0, 1.0)
    rust_color = np.array([0.55, 0.36, 0.26], np.float32)
    image = image * (1.0 - 0.42 * speck[..., None]) + rust_color * 0.42 * speck[..., None]
    scratch = np.zeros((size, size), np.float32)
    for _ in range(22):
        row = int(rng.integers(0, size))
        start = int(rng.integers(0, size - 40))
        length = int(rng.integers(30, 280))
        scratch[row, start:start + length] += rng.uniform(0.25, 0.7)
    image += scratch[..., None] * np.array([0.06, 0.055, 0.045], np.float32)
    return np.clip(image * 255.0, 0, 255).astype(np.uint8)


TEXTURES = []
for seed, rust, darkness, name in (
    (11, 0.25, 1.00, "plate_mill.png"),
    (29, 0.85, 0.86, "plate_rust.png"),
    (47, 0.45, 0.72, "plate_dark.png"),
):
    path = ASSETS / name
    Image.fromarray(plate_texture(seed, rust, darkness)).save(path)
    TEXTURES.append(path.name)


def bind_steel(stage, mesh, slot, uv):
    look = f"/Workpiece/Looks/Steel{slot}"
    material = UsdShade.Material.Define(stage, look)
    surface = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Surface"))
    surface.CreateIdAttr("UsdPreviewSurface")
    reader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("UV"))
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    texture = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Albedo"))
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(f"../../assets/{TEXTURES[slot]}"))
    texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
    # Oxidized mill scale is not a mirror. High metalness was blowing out into white disks.
    surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.58)
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.46)
    surface.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    api = UsdGeom.PrimvarsAPI(mesh)
    primvar = api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    primvar.Set(Vt.Vec2fArray.FromNumpy(uv))
    UsdShade.MaterialBindingAPI(mesh).Bind(material)


def planar_uv(points):
    span = points.max(0) - points.min(0)
    axes = np.argsort(span)[-2:]
    uv = points[:, axes] - points[:, axes].min(0)
    uv = uv / max(float(span[axes].max()), 1e-4)
    return np.clip(uv, 0.0, 1.0).astype(np.float32)


def bead_material(stage):
    material = UsdShade.Material.Define(stage, "/Workpiece/Looks/WeldBead")
    surface = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Surface"))
    surface.CreateIdAttr("UsdPreviewSurface")
    # Solidified carbon-steel weld metal: light gray, slightly cooler than the plate.
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.55, 0.57, 0.58))
    surface.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
    surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.16)
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.58)
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    return material


def _resample(points, normals, spacing):
    points = np.asarray(points, np.float64)
    normals = np.asarray(normals, np.float64)
    if len(points) < 2:
        return points, normals
    segment = np.linalg.norm(np.diff(points, axis=0), axis=1)
    length = np.concatenate([[0.0], np.cumsum(segment)])
    total = float(length[-1])
    if total < 1e-5:
        return points, normals
    samples = np.arange(0.0, total, spacing)
    if samples.size == 0 or samples[-1] < total - 1e-5:
        samples = np.append(samples, total)
    out_points = np.stack([np.interp(samples, length, points[:, axis]) for axis in range(3)], axis=1)
    out_normals = np.stack([np.interp(samples, length, normals[:, axis]) for axis in range(3)], axis=1)
    out_normals /= np.maximum(np.linalg.norm(out_normals, axis=1, keepdims=True), 1e-8)
    return out_points, out_normals


def fillet_ribbon(points, normals, spacing=0.00115):
    """Convex gray bead with freeze ripples.

    Corner joints get a fillet whose toes lie on the two faces.
    Near-vertical normals (square butts) get a cap bead on the top face.
    Ripple pitch is about 2.2 mm, in the range of short-circuit MAG at the
    travel speeds on the process cards.
    """
    points, normals = _resample(points, normals, spacing)
    cap = float(np.mean(np.abs(normals[:, 2]))) > 0.96
    rings = []
    distance = 0.0
    for index in range(len(points)):
        if index:
            distance += float(np.linalg.norm(points[index] - points[index - 1]))
        if index < len(points) - 1:
            tangent = points[index + 1] - points[index]
        else:
            tangent = points[index] - points[index - 1]
        tangent_length = float(np.linalg.norm(tangent))
        if tangent_length < 1e-8:
            tangent = np.array([0.0, 1.0, 0.0])
        else:
            tangent = tangent / tangent_length
        normal = normals[index]
        side = np.cross(tangent, normal)
        side_length = float(np.linalg.norm(side))
        if side_length < 1e-6:
            side = np.cross(tangent, np.array([0.0, 0.0, 1.0]))
            side_length = float(np.linalg.norm(side))
        side = side / max(side_length, 1e-8)
        normal = np.cross(side, tangent)
        if float(np.dot(normal, normals[index])) < 0.0:
            normal = -normal
            side = -side
        wave = float(np.sin(distance / 0.0024 * 2.0 * np.pi) ** 2)
        center = points[index] + normal * 0.0003 - tangent * 0.00035 * wave
        ring = []
        if cap:
            leg = 0.00235 * (0.78 + 0.22 * wave)
            crown = 0.00145 * (0.28 + 0.72 * wave)
            for offset in np.linspace(-1.0, 1.0, 9):
                ring.append(center + side * offset * leg + normal * crown * np.sqrt(max(0.0, 1.0 - offset * offset)))
        else:
            leg = 0.0027 * (0.80 + 0.20 * wave)
            crown = 0.00095 * (0.25 + 0.75 * wave)
            first = normal * np.cos(np.pi / 4.0) - side * np.sin(np.pi / 4.0)
            second = normal * np.cos(np.pi / 4.0) + side * np.sin(np.pi / 4.0)
            for mix in np.linspace(0.0, 1.0, 9):
                chord = (1.0 - mix) * first + mix * second
                ring.append(center + chord * leg + normal * np.sin(np.pi * mix) * crown)
        rings.append(np.asarray(ring, np.float64))
    vertices = np.concatenate(rings, axis=0)
    faces = []
    span = len(rings[0])
    for index in range(len(rings) - 1):
        base = index * span
        for corner in range(span - 1):
            faces.append([base + corner, base + span + corner, base + corner + 1])
            faces.append([base + corner + 1, base + span + corner, base + span + corner + 1])
    faces = np.asarray(faces, np.int32)
    shaded = np.zeros_like(vertices)
    triangles = vertices[faces]
    facet = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    for corner in range(3):
        np.add.at(shaded, faces[:, corner], facet)
    shaded /= np.maximum(np.linalg.norm(shaded, axis=1, keepdims=True), 1e-8)
    return vertices.astype(np.float32), faces, shaded.astype(np.float32)


def export_all():
    rows = json.loads((B / "catalog.json").read_text())
    for entry in rows:
        folder = B / "parts" / entry["id"]
        geometry = np.load(folder / "geometry.npz")
        stage = Usd.Stage.CreateNew(str(folder / "assembly.usdc"))
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        UsdGeom.SetStageUpAxis(stage, "Z")
        root = UsdGeom.Xform.Define(stage, "/Workpiece")
        stage.SetDefaultPrim(root.GetPrim())
        root.GetPrim().SetCustomData({"generated": True, "id": entry["id"], "engineeringFamily": entry["family"], "units": "metres"})
        for index, name in enumerate(entry["component_names"]):
            points = geometry[f"v{index}"]
            faces = geometry[f"f{index}"]
            mesh = UsdGeom.Mesh.Define(stage, "/Workpiece/Components/" + name.replace("-", "n"))
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel().astype(np.int32)))
            mesh.CreateSubdivisionSchemeAttr("none")
            mesh.CreateDoubleSidedAttr(True)
            bind_steel(stage, mesh, (index + entry["variant"]) % 3, planar_uv(points))
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        seam = np.load(folder / "seam.npz")
        vertices, faces, normals = fillet_ribbon(seam["points"], seam["outward"])
        bead = UsdGeom.Mesh.Define(stage, "/Workpiece/Seams/Primary")
        bead.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices))
        bead.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals))
        bead.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        bead.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
        bead.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
        bead.CreateSubdivisionSchemeAttr("none")
        bead.CreateDoubleSidedAttr(True)
        UsdShade.MaterialBindingAPI(bead).Bind(bead_material(stage))
        stage.GetRootLayer().Save()
    print("EXPORTED", len(rows), "textured assemblies", flush=True)


if __name__ == "__main__":
    export_all()
