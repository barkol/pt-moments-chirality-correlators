"""Optional: Blender scenes of figure 1 (tested with Blender 4.5, headless, Cycles on CPU). Not needed to redraw the figure:
the rendered images are stored in figures/fig1_render/.
Usage: blender -b -P figures/fig1_landscape_blender.py -- <A|B> <view> [res_x res_y samples]
Scene A: Bell-diagonal section (t1, t2, t3): tetrahedron of states, octahedron of separable states, caps |C3| > 1/36 and
|C4| > 1/27, Werner line. Scene B: correlation ellipsoids (image of the Bloch sphere under T) with triads (handedness = sign of
det T) and a shell with the same volume as the 1/36 boundary.
Input: figures/data/fig1_landscape.npz, figures/data/fig1_turbo.json (fig1_landscape_data.py).
Output: figures/fig1_render/scene_<A|B>_view<k>.png (transparent background) + .json (2D image coordinates of the labelled points).
The figure uses: A view 0 (2400 x 2400 px, 160 samples); B view 3 (2000 x 1600 px, 128 samples, env FIG1_ELL_ALPHA=0.36,
FIG1_DENOISE=1); see figures/fig1_landscape_build.sh."""
import bpy, sys, os, json, math
import numpy as np
from mathutils import Vector, Matrix
from bpy_extras.object_utils import world_to_camera_view

FIG = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
SCENE = args[0] if args else "A"
VIEW = int(args[1]) if len(args) > 1 else 0
RX = int(args[2]) if len(args) > 2 else 2400
RY = int(args[3]) if len(args) > 3 else 2000
SAMPLES = int(args[4]) if len(args) > 4 else 96
D = np.load(os.path.join(FIG, "data", "fig1_landscape.npz"), allow_pickle=True)
TURBO = json.load(open(os.path.join(FIG, "data", "fig1_turbo.json")))
OUT = os.path.join(os.environ["REPRO_OUTPUT"], "figures", "fig1_render") if os.environ.get("REPRO_OUTPUT") else os.path.join(FIG, "fig1_render")
os.makedirs(OUT, exist_ok=True)

def lin(c):
    return [(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4) for v in c]
def cat(x):
    return TURBO["cat"][str(x)]
def tab(x):
    i = int(round(min(max(x, 0), 1) * 255)); return TURBO["tab"][i]

# ---------- empty scene ----------
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

def material(name, rgb, alpha=1.0, rough=0.45, emission=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*lin(rgb), 1)
    b.inputs["Alpha"].default_value = alpha
    b.inputs["Roughness"].default_value = rough
    for nm in ("Specular IOR Level", "Specular"):
        if nm in b.inputs: b.inputs[nm].default_value = 0.05
    if emission:
        b.inputs["Emission Color"].default_value = (*lin(rgb), 1); b.inputs["Emission Strength"].default_value = emission
    m.use_backface_culling = False
    return m

def add_mesh(name, V, F, mat, smooth=True):
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(map(float, v)) for v in V], [], [tuple(map(int, f)) for f in F]); me.update()
    ob = bpy.data.objects.new(name, me); scene.collection.objects.link(ob)
    if smooth:
        for p in me.polygons: p.use_smooth = True
    ob.data.materials.append(mat); return ob

def cyl(p, q, r, mat, name="cyl"):
    p, q = Vector(p), Vector(q); d = q - p
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=d.length, location=(p + q) / 2, vertices=24)
    ob = bpy.context.active_object; ob.name = name
    ob.rotation_euler = d.to_track_quat("Z", "Y").to_euler(); ob.data.materials.append(mat)
    for pl in ob.data.polygons: pl.use_smooth = True
    return ob

def sphere(c, r, mat, name="sph", seg=40):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=c, segments=seg, ring_count=seg // 2)
    ob = bpy.context.active_object; ob.name = name; ob.data.materials.append(mat)
    for pl in ob.data.polygons: pl.use_smooth = True
    return ob

def cube(c, h, mat, name="cube"):
    bpy.ops.mesh.primitive_cube_add(size=2 * h, location=c); ob = bpy.context.active_object; ob.name = name; ob.data.materials.append(mat); return ob

def cone(p, q, r, mat, name="cone"):
    p, q = Vector(p), Vector(q); d = q - p
    bpy.ops.mesh.primitive_cone_add(radius1=r, radius2=0, depth=d.length, location=(p + q) / 2, vertices=32)
    ob = bpy.context.active_object; ob.name = name; ob.rotation_euler = d.to_track_quat("Z", "Y").to_euler(); ob.data.materials.append(mat)
    for pl in ob.data.polygons: pl.use_smooth = True
    return ob

def arrow(p, q, r, mat, head_len=0.14, head_r=None):
    p, q = Vector(p), Vector(q); d = (q - p); L = d.length; u = d / L
    h = min(head_len, 0.45 * L); head_r = head_r or 2.6 * r
    cyl(p, q - u * h, r, mat, "shaft"); cone(q - u * h, q, head_r, mat, "head")

# ---------- camera, light, render ----------
def setup_render(ortho_scale, azel, target=(0, 0, 0), dist=12.0, shift=(0, 0)):
    az, el = map(math.radians, azel)
    cam_pos = Vector(target) + dist * Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    cd = bpy.data.cameras.new("cam"); cd.type = "ORTHO"; cd.ortho_scale = ortho_scale; cd.shift_x, cd.shift_y = shift
    co = bpy.data.objects.new("cam", cd); scene.collection.objects.link(co); scene.camera = co
    co.location = cam_pos; co.rotation_euler = (Vector(target) - cam_pos).to_track_quat("-Z", "Y").to_euler()
    # light: key sun + fill
    for nm, loc, e in (("key", (4, -5, 7), 3.2), ("fill", (-6, 3, 3), 1.2)):
        ld = bpy.data.lights.new(nm, "SUN"); ld.energy = e; lo = bpy.data.objects.new(nm, ld); scene.collection.objects.link(lo)
        lo.location = loc; lo.rotation_euler = (Vector((0, 0, 0)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    w = bpy.data.worlds.new("w"); w.use_nodes = True; w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.95, 0.95, 0.95, 1); w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.9
    scene.world = w
    scene.render.engine = "CYCLES"; scene.cycles.device = "CPU"; scene.cycles.samples = SAMPLES; scene.cycles.use_denoising = os.environ.get("FIG1_DENOISE", "0") == "1"
    scene.cycles.max_bounces = 8; scene.cycles.transparent_max_bounces = 16; scene.cycles.transmission_bounces = 8
    scene.render.film_transparent = True
    scene.render.resolution_x, scene.render.resolution_y = RX, RY; scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "Standard"; scene.view_settings.look = "None"
    scene.render.image_settings.file_format = "PNG"; scene.render.image_settings.color_mode = "RGBA"; scene.render.image_settings.color_depth = "16"
    scene.render.threads_mode = "AUTO"
    return co

def project(co, pts):
    res = {}
    for k, p in pts.items():
        v = world_to_camera_view(scene, co, Vector(p)); res[k] = [v.x * RX, (1 - v.y) * RY]
    return res

VIEWS = {"A": [(-52, 20), (-120, 18), (-155, 28)], "B": [(-62, 18), (-75, 28), (-50, 14), (-40, 26)]}
azel = VIEWS[SCENE][VIEW]
DK = (0.18, 0.18, 0.18)      # dark grey for lines

if SCENE == "A":
    SEPG = (0.62, 0.62, 0.62)   # separable = grey; C3 = red (turbo 0.88), C4 = blue (turbo 0.12) as throughout the paper
    m_oct = material("oct", SEPG, 0.10); m_c3 = material("c3", cat(0.88), 0.26); m_c4 = material("c4", cat(0.12), 0.52)
    m_line = material("line", DK, 1.0, 0.5); m_ax = material("ax", (0.45, 0.45, 0.45), 1.0, 0.6); m_blk = material("blk", (0.05, 0.05, 0.05), 1.0, 0.35)
    m_octw = material("octw", SEPG, 1.0, 0.5)
    TET = D["tetra_V"]
    # tetrahedron: edges
    for i in range(4):
        for j in range(i + 1, 4): cyl(TET[i], TET[j], 0.0055, m_line, "tet_edge")
    # octahedron of separable states (transparent) + edges
    OV = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    OF = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]
    add_mesh("oct", OV, OF, m_oct, smooth=False)
    for (a, b, c) in OF:
        for (u, v) in ((a, b), (b, c), (c, a)):
            if u < v: cyl(OV[u], OV[v], 0.0045, m_octw, "oct_edge")
    # caps
    def curved(V, F):
        """drop the triangles lying on the faces of the tetrahedron (flat bottom of the cap): only the curved isosurface remains"""
        t1, t2, t3 = V[:, 0], V[:, 1], V[:, 2]
        mg = np.stack([1 - (t1 + t2 + t3), 1 - (t1 - t2 - t3), 1 - (-t1 + t2 - t3), 1 - (-t1 - t2 + t3)], 1).min(1)
        keep = mg[F].mean(1) > 0.006
        return V, F[keep]
    def hcap(P, c):
        det = P[..., 0] * P[..., 1] * P[..., 2]
        t1, t2, t3 = P[..., 0], P[..., 1], P[..., 2]
        mgn = np.stack([1 - (t1 + t2 + t3), 1 - (t1 - t2 - t3), 1 - (-t1 + t2 - t3), 1 - (-t1 - t2 + t3)], -1).min(-1)
        return np.minimum(-det - c, mgn)
    def orient(V, F, c):
        """consistent orientation: triangle normals point out of the cap (towards decreasing h)"""
        cen = V[F].mean(1); n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        e = 1e-3; g = np.stack([(hcap(cen + e * np.eye(3)[i], c) - hcap(cen - e * np.eye(3)[i], c)) / (2 * e) for i in range(3)], 1)
        flip = (n * g).sum(1) > 0
        F = F.copy(); F[flip] = F[flip][:, ::-1]; return F
    for nm, mat, cc in (("cap_C3", m_c3, 1 / 27), ("cap_C4", m_c4, 4 / 81)):
        V, F = curved(D[nm + "_V"], D[nm + "_F"]); F = orient(V, F, cc); ob = add_mesh(nm, V, F, mat); ob.visible_shadow = False
    for ob in bpy.data.objects:
        if ob.name.startswith("oct") and ob.type == "MESH": ob.visible_shadow = False
    # axes t1, t2, t3 (arrows towards +)
    for i, e in enumerate(np.eye(3)):
        arrow(-1.12 * e, 1.18 * e, 0.0045, m_ax, head_len=0.09)
    # Werner line: from the centre to the singlet (-1,-1,-1), markers p = 1/3 (sphere) and p = (4/81)^(1/3) (cube)
    pw = float(D["p_ideal_C4"]); p3 = 1 / 3
    cyl((0, 0, 0), (-1, -1, -1), 0.020, m_blk, "werner")
    sphere((-p3, -p3, -p3), 0.045, m_blk, "p_third")
    cube((-pw, -pw, -pw), 0.034, material("cubeM", cat(0.12), 1.0, 0.3), "p_C4")
    for v in TET: sphere(v, 0.032, m_line, "bell")
    co = setup_render(3.75, azel, target=(0, 0, 0))
    pts = {"origin": (0, 0, 0), "x_tip": (1.2, 0, 0), "y_tip": (0, 1.2, 0), "z_tip": (0, 0, 1.2), "x_neg": (-1.12, 0, 0), "y_neg": (0, -1.12, 0), "z_neg": (0, 0, -1.12),
           "p_third": (-p3, -p3, -p3), "p_C4": (-pw, -pw, -pw), "singlet": (-1, -1, -1), "bell2": tuple(TET[1]), "bell3": tuple(TET[2]), "bell4": tuple(TET[3]),
           "oct_x": (1, 0, 0), "oct_y": (0, 1, 0), "oct_z": (0, 0, 1), "face_ctr": (1 / 3, 1 / 3, 1 / 3)}
else:
    names = [str(n) for n in D["ell_names"]]; Ts = D["ell_T"]; C3 = D["ell_C3"]
    pos = {"sep_ext_plus": (-1.2, 0.0, 0.62), "sep_ext_minus": (1.2, 0.0, 0.62), "sep_aniso": (-1.2, 0.0, -0.62), "ent_aniso": (1.2, 0.0, -0.62)}
    thr = 1 / 36
    m_shell = material("shell", (0.55, 0.55, 0.55), 0.10, 0.4); m_ref = material("ref", (0.55, 0.55, 0.55), 1.0, 0.6); m_dk = material("dk", (0.08, 0.08, 0.08), 1.0, 0.35)
    pts = {}
    for nm, T, c3 in zip(names, Ts, C3):
        cx = np.array(pos[nm], float); ratio = abs(c3) / thr
        col = tab(min(ratio / 3.0, 1.0))
        m = material("el_" + nm, col, float(os.environ.get("FIG1_ELL_ALPHA", "0.42")), 0.35)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, location=tuple(cx), segments=96, ring_count=48)
        ob = bpy.context.active_object; ob.scale = tuple(abs(float(t)) for t in T); ob.name = "ell_" + nm; ob.data.materials.append(m); ob.visible_shadow = False
        for pl in ob.data.polygons: pl.use_smooth = True
        sh = sphere(tuple(cx), 1 / 3, m_shell, "shell_" + nm, seg=48); sh.visible_shadow = False   # shell with the volume of the boundary |det T| = 1/27
        # triad of the images of the basis vectors T e_i = t_i e_i (sign = handedness); arrows lengthened by 1.35 for readability
        for i in range(3):
            e = np.zeros(3); e[i] = 1.0
            end = cx + 1.35 * float(T[i]) * e
            arrow(tuple(cx), tuple(end), 0.020, m_dk, head_len=0.16, head_r=0.06)
            pts["%s_arrow%d" % (nm, i)] = tuple(end)
        pts[nm + "_center"] = tuple(cx); pts[nm + "_below"] = (cx[0], 0, cx[2] - 0.78)
    # reference triad (right-handed): +x, +y, +z
    for i in range(3):
        e = np.zeros(3); e[i] = 1.0
        arrow((0, 0, 0), tuple(0.4 * e), 0.014, m_ref, head_len=0.10, head_r=0.045); pts["ref_arrow%d" % i] = tuple(0.4 * e)
    pts["ref_center"] = (0, 0, 0)
    co = setup_render(4.0, azel, target=(0, 0, 0), shift=(0, 0))

# render
base = os.path.join(OUT, "scene_%s_view%d" % (SCENE, VIEW))
scene.render.filepath = base + ".png"
bpy.ops.render.render(write_still=True)
json.dump({"res": [RX, RY], "azel": azel, "pts": project(co, pts)}, open(base + ".json", "w"))
print("OK", base)
