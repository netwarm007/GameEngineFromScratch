"""S6a asset-conversion export extension: p01.glb -> p01.ogex (modernized export path
extending the OpenGex-Blender.py ExportSkin contract to 55-bone VRM + COLOR_1 semantic
attribute + triple-embedded PBR + idle/walk clips). Reads the deterministic GLB directly
(no Blender 2.7x API dependency). OGEX row-vector matrices (translation last row) =
column-vector matrix column-major flatten; Skeleton Transform stores FORWARD bone bind
world (engine inverts). Z-up. System python."""
import os, sys, json, struct
import numpy as np

D = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(D)
GLB = os.path.join(ROOT, "Asset/Characters/p01/mesh/p01.glb")
NO_COLOR1 = "--no-color1" in sys.argv
NO_ANIM = "--no-anim" in sys.argv
NPR = "--npr" in sys.argv


def _argvec(name, default):
    for _i, _a in enumerate(sys.argv):
        if _a == name and _i + 1 < len(sys.argv):
            return [float(x) for x in sys.argv[_i + 1].split(",")]
    return default


def _argfloat(name, default):
    for _i, _a in enumerate(sys.argv):
        if _a == name and _i + 1 < len(sys.argv):
            return float(sys.argv[_i + 1])
    return default


# Camera overrides for view calibration (front/side/back/head close-up).
CAM_LOC = _argvec("--cam-loc", [3.5, 0.0, 0.9])
CAM_TARGET = _argvec("--cam-target", [0.0, 0.0, 0.85])
CAM_FOV = _argfloat("--cam-fov", 0.5)
_outname = "p01.ogex"
if NO_COLOR1 and NO_ANIM:
    _outname = "p01_noc1_noanim.ogex"
elif NO_COLOR1:
    _outname = "p01_noc1.ogex"
elif NO_ANIM:
    _outname = "p01_noanim.ogex"
if NPR:
    _outname = _outname.replace(".ogex", "_npr.ogex")
# --out-dir redirects generated assets to a workspace directory (S6b development
# outputs must not touch the tracked Asset/Characters/p01/mesh files while PR #144
# is open). Embedded texture paths stay asset-root-relative for the Viewer.
_OUTDIR = None
for _i, _a in enumerate(sys.argv):
    if _a == "--out-dir" and _i + 1 < len(sys.argv):
        _OUTDIR = sys.argv[_i + 1]
if _OUTDIR:
    os.makedirs(_OUTDIR, exist_ok=True)
    OUT = os.path.join(_OUTDIR, _outname)
    TEXDIR = os.path.join(_OUTDIR, "textures")
else:
    OUT = os.path.join(ROOT, "Asset/Characters/p01/mesh", _outname)
    TEXDIR = os.path.join(ROOT, "Asset/Characters/p01/mesh/textures")
os.makedirs(TEXDIR, exist_ok=True)

b = open(GLB, "rb").read()
off = 12; js = None; bin_ = b""
while off < len(b):
    clen, ctype = struct.unpack("<II", b[off:off + 8]); off += 8
    d = b[off:off + clen]; off += clen
    if ctype == 0x4E4F534A:
        js = json.loads(d)
    elif ctype == 0x004E4942:
        bin_ = d


def acc(i):
    a = js["accessors"][i]; bv = js["bufferViews"][a["bufferView"]]
    s = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    comp = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}[a["componentType"]]
    nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a["type"]]
    dt = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[a["componentType"]]
    n = a["count"] * nc
    raw = bin_[s:s + n * comp]
    arr = np.frombuffer(raw, dtype=dt).copy()
    return arr.reshape(a["count"], nc) if nc > 1 else arr


def quat_mat(x, y, z, w):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0],
        [0, 0, 0, 1]], np.float64)


def trs_mat(t, r, s):
    M = quat_mat(*r)
    M[0, :3] *= s[0]; M[1, :3] *= s[1]; M[2, :3] *= s[2]
    M[0, 3] = t[0]; M[1, 3] = t[1]; M[2, 3] = t[2]
    return M


def node_local(n):
    if "matrix" in n:
        return np.array(n["matrix"], np.float64).reshape(4, 4, order="F")
    t = n.get("translation", [0, 0, 0]); r = n.get("rotation", [0, 0, 0, 1]); s = n.get("scale", [1, 1, 1])
    return trs_mat(t, r, s)


def ogex_mat(M):
    # column-vector matrix -> OGEX row-vector float[16] = column-major flatten
    return M.flatten(order="F")


def fmt_mat(M, indent):
    f = ogex_mat(M)
    rows = []
    for r in range(4):
        rows.append(", ".join("%.6f" % f[r * 4 + c] for c in range(4)))
    pad = "\t" * indent
    return "{\n" + pad + "\t{" + rows[0] + ",\n" + pad + "\t " + rows[1] + ",\n" + pad + "\t " + rows[2] + ",\n" + pad + "\t " + rows[3] + "}\n" + pad + "}"


# extract textures
tex_names = ["Normal.png", "Color.png", "MetallicRoughness.png"]
for idx, im in enumerate(js["images"]):
    bv = js["bufferViews"][im["bufferView"]]
    s = bv.get("byteOffset", 0); data = bin_[s:s + bv["byteLength"]]
    ext = ".png" if im.get("mimeType") == "image/png" else ".jpg"
    fn = tex_names[idx] if idx < len(tex_names) else "tex%d%s" % (idx, ext)
    open(os.path.join(TEXDIR, fn), "wb").write(data)
    tex_names[idx] = fn

# Normalize extracted textures to the engine PBR channel contract:
#  - Color.png must carry alpha=255: pbr.frag alpha-cutout discards alpha<0.5,
#    and the GLB base-color image may be RGB (alpha=0) which hides the mesh.
#  - MetallicRoughness.png is repacked from the glTF layout (G=roughness,
#    B=metallic) to the engine metallicMap layout (R=metallic, G=roughness,
#    B=AO=1) that pbr.frag samples.
from PIL import Image
_cp = os.path.join(TEXDIR, "Color.png")
_ci = Image.open(_cp).convert("RGBA")
_ci.putalpha(Image.new("L", _ci.size, 255))
_ci.save(_cp)
_mp = os.path.join(TEXDIR, "MetallicRoughness.png")
_mi = Image.open(_mp).convert("RGBA")
_mr, _mg, _mb, _ma = _mi.split()
Image.merge("RGBA", (_mb, _mg, Image.new("L", _mi.size, 255),
                     Image.new("L", _mi.size, 255))).save(_mp)

# node hierarchy
nodes = js["nodes"]
parent = {}
for i, n in enumerate(nodes):
    for c in n.get("children", []):
        parent[c] = i
skin = js["skins"][0]
joints = skin["joints"]
joint_set = set(joints)
ibm = acc(skin["inverseBindMatrices"])  # (55,16) column-major inverse binds
# bone bind world (forward) = inverse(IBM_cv); OGEX flat = bind_cv column-major
bone_binds = []
for i in range(len(joints)):
    IBM_cv = ibm[i].reshape(4, 4, order="F")
    bind_cv = np.linalg.inv(IBM_cv)
    bone_binds.append(bind_cv)

# animation: per bone per clip, sample local matrices
anims = js["animations"]
clip_tracks = {0: {}, 1: {}}  # clip -> node -> (times, matrices)
for ci, an in enumerate(anims[:2]):
    by_node = {}
    for ch in an["channels"]:
        nd = ch["target"]["node"]; path = ch["target"]["path"]
        sm = an["samplers"][ch["sampler"]]
        times = acc(sm["input"]).astype(np.float64)
        vals = acc(sm["output"]).astype(np.float64)
        by_node.setdefault(nd, {})[path] = (times, vals)
    for nd, paths in by_node.items():
        # common time grid = union of times (use translation grid or max)
        tgrid = sorted(set(np.concatenate([p[0] for p in paths.values()])))
        tgrid = np.array(tgrid)
        mats = []
        base = node_local(nodes[nd])
        for t in tgrid:
            trs = {}
            for path, (tt, vv) in paths.items():
                if len(tt) == 1:
                    trs[path] = vv[0]
                else:
                    j = np.searchsorted(tt, t, side="right") - 1
                    j = max(0, min(j, len(tt) - 2))
                    a = (t - tt[j]) / max(1e-9, tt[j + 1] - tt[j])
                    a = max(0.0, min(1.0, a))
                    trs[path] = vv[j] * (1 - a) + vv[j + 1] * a
            t_ = trs.get("translation", nodes[nd].get("translation", [0, 0, 0]))
            r_ = trs.get("rotation", nodes[nd].get("rotation", [0, 0, 0, 1]))
            s_ = trs.get("scale", nodes[nd].get("scale", [1, 1, 1]))
            mats.append(trs_mat(t_, r_, s_))
        clip_tracks[ci][nd] = (tgrid, mats)

# ---- write OGEX ----
L = []
W = L.append
W('Metric (key = "distance") {float {1.000000}}')
W('Metric (key = "angle") {float {1.000000}}')
W('Metric (key = "time") {float {1.000000}}')
W('Metric (key = "up") {string {"z"}}')
W('')
# material
W('Material $material1')
W('{')
W('\tName {string {"p01_albedo"}}')
# Engine material attribs (SceneObjectMaterial::SetTexture/SetColor) recognize
# "diffuse"/"normal"/"metallic"/"roughness"; "baseColor"/"metallicRoughness"
# are silently dropped, leaving an unbound alpha=0 diffuse that discards the
# whole mesh in pbr.frag.
W('\tColor (attrib = "diffuse") {float[3] {{1.0, 1.0, 1.0}}}')
W('\tParam (attrib = "metallic") {float {0.0}}')
W('\tParam (attrib = "roughness") {float {0.85}}')
# The character has thin-shell skirt/hair cards and mixed winding / inward face
# normals; render it double-sided (engine "PBR Double Sided" pipeline) so no
# faces are culled into black holes. The default PBR pass stays single-sided.
W('\tParam (attrib = "double_sided") {float {1.0}}')
if NPR:
    # NPR cel base + inverted-hull outline (engine "NPR"/"NPR Outline" pipelines).
    W('\tParam (attrib = "npr") {float {1.0}}')
tex_attrib = ["normal", "diffuse", "metallic"]
for idx, attrib in enumerate(tex_attrib):
    W('\tTexture (attrib = "%s")' % attrib)
    W('\t{')
    W('\t\tstring {"Characters/p01/mesh/textures/%s"}' % tex_names[idx])
    W('\t}')
W('}')
W('')

# bone node tree (recursive). Root = armature node (parent of Root joint).
root_joint = joints[0]
armature_node = parent.get(root_joint, root_joint)
node_struct = {}
counter = [0]


def assign(nid):
    if nid in node_struct:
        return node_struct[nid]
    counter[0] += 1
    nm = "node%d" % counter[0]
    node_struct[nid] = nm
    return nm


# pre-assign struct names for all joints + armature + mesh
for nid in [armature_node] + joints:
    assign(nid)
mesh_node = None
for i, n in enumerate(nodes):
    if "mesh" in n:
        mesh_node = i
assign(mesh_node)


def write_bone(nid, indent):
    nm = node_struct[nid]
    n = nodes[nid]
    pad = "\t" * indent
    W(pad + 'BoneNode $' + nm)
    W(pad + '{')
    W(pad + '\tName {string {"%s"}}' % n.get("name", nm))
    W(pad + '\tTransform %transform')
    W(pad + '\t{')
    W(pad + '\t\tfloat[16]')
    inner = fmt_mat(node_local(n), indent + 2)
    for ln in inner.split("\n"):
        W(pad + '\t\t' + ln)
    W(pad + '\t}')
    # animation clips
    for ci in (0, 1):
        if not NO_ANIM and nid in clip_tracks[ci]:
            tg, mats = clip_tracks[ci][nid]
            W(pad + '\tAnimation (clip = %d)' % ci)
            W(pad + '\t{')
            W(pad + '\t\tTrack (target = %transform)')
            W(pad + '\t\t{')
            W(pad + '\t\t\tTime')
            W(pad + '\t\t\t{')
            W(pad + '\t\t\t\tKey {float {' + ", ".join("%.6f" % t for t in tg) + '}}')
            W(pad + '\t\t\t}')
            W(pad + '\t\t\tValue')
            W(pad + '\t\t\t{')
            W(pad + '\t\t\t\tKey')
            W(pad + '\t\t\t\t{')
            W(pad + '\t\t\t\t\tfloat[16]')
            W(pad + '\t\t\t\t\t{')
            flatm = [ogex_mat(m) for m in mats]
            for k, f in enumerate(flatm):
                comma = "," if k < len(flatm) - 1 else ""
                W(pad + '\t\t\t\t\t\t{' + ", ".join("%.6f" % v for v in f) + '}' + comma)
            W(pad + '\t\t\t\t\t}')
            W(pad + '\t\t\t\t}')
            W(pad + '\t\t\t}')
            W(pad + '\t\t}')
            W(pad + '\t}')
    # children that are joints
    for c in n.get("children", []):
        if c in joint_set:
            write_bone(c, indent + 1)
    W(pad + '}')


# armature root node
an = nodes[armature_node]
W('Node $' + node_struct[armature_node])
W('{')
W('\tName {string {"%s"}}' % an.get("name", "Armature"))
W('\tTransform %transform')
W('\t{')
W('\t\tfloat[16]')
for ln in fmt_mat(node_local(an), 2).split("\n"):
    W('\t\t' + ln)
W('\t}')
for c in an.get("children", []):
    if c in joint_set:
        write_bone(c, 1)
W('}')
W('')

# geometry node
prim = js["meshes"][0]["primitives"][0]
attrs = prim["attributes"]
pos = acc(attrs["POSITION"]); nrm = acc(attrs["NORMAL"])
tex = acc(attrs["TEXCOORD_0"]); tan = acc(attrs["TANGENT"])
col = acc(attrs["COLOR_1"])
# glTF vertex colours are *normalized* attributes: this asset stores COLOR_1 as
# U16V4, so the raw components are 0 / 32957 / 65535. The engine consumes the
# channel as a 0..1 line weight (COLOR_1.R = authored line width, s15 manifest:
# face/eye 0, crease/hair 1, soft 0.5), so divide by the type's maximum instead of
# writing the raw integers, which would clamp to 1 and flatten the gradation.
# (k52-s6b)
_c1 = js["accessors"][attrs["COLOR_1"]]
_norm = {5120: 127.0, 5121: 255.0, 5122: 32767.0, 5123: 65535.0,
         5125: 4294967295.0}.get(_c1["componentType"])
col = col.astype(np.float64)
if _norm:
    col = col / _norm
idx_arr = acc(prim["indices"]).astype(np.uint32).ravel()
vcount = len(pos)
gn = node_struct[mesh_node]
W('GeometryNode $' + gn)
W('{')
W('\tName {string {"p01_body"}}')
W('\tObjectRef {ref {$p01geom}}')
W('\tMaterialRef (index = 0) {ref {$material1}}')
W('\tTransform %transform')
W('\t{')
W('\t\tfloat[16]')
for ln in fmt_mat(node_local(nodes[mesh_node]), 2).split("\n"):
    W('\t\t' + ln)
W('\t}')
W('}')
W('')
W('GeometryObject $p01geom')
W('{')
W('\tMesh (primitive = "triangles")')
W('\t{')


def varray(attrib, arr, size):
    W('\t\tVertexArray (attrib = "%s")' % attrib)
    W('\t\t{')
    W('\t\t\tfloat[%d]\t\t// %d' % (size, vcount))
    W('\t\t\t{')
    lines = []
    for i in range(0, vcount, 8):
        chunk = arr[i:i + 8, :size]
        groups = ["{" + ", ".join("%.6f" % v for v in row) + "}" for row in chunk]
        lines.append(", ".join(groups))
    W(",\n".join("\t\t\t\t" + ln for ln in lines))
    W('\t\t\t}')
    W('\t\t}')


varray("position", pos, 3)
varray("normal", nrm, 3)
# The shared PBR/NPR vertex shaders sample with uv.y = 1 - inputUV.y (GL-style
# bottom-left origin). glTF TEXCOORD_0 is top-left origin, so pre-flip V here
# or the atlas maps upside-down (face/cloth islands land on the wrong body parts).
_tex = tex.copy(); _tex[:, 1] = 1.0 - _tex[:, 1]
varray("texcoord", _tex, 2)
# TANGENT is VEC4 in glTF (w = bitangent sign). The engine consumes the full
# float4 since k52-s6b (a2v inputTangent vec4 + pbr.vert handedness), so write
# all four components to preserve mirrored-UV island handedness.
varray("tangent", tan, 4)
if not NO_COLOR1:
    varray("color", col, 4)
# index array
W('\t\tIndexArray')
W('\t\t{')
W('\t\t\tunsigned_int32[3]\t\t// %d' % (len(idx_arr) // 3))
W('\t\t\t{')
tris = idx_arr.reshape(-1, 3)[:, [0, 2, 1]]  # GLB CCW -> engine CW front (FrontCounterClockwise=FALSE)
ilines = []
for i in range(0, len(tris), 8):
    chunk = tris[i:i + 8]
    groups = ["{" + ", ".join(str(int(v)) for v in row) + "}" for row in chunk]
    ilines.append(", ".join(groups))
W(",\n".join("\t\t\t\t" + ln for ln in ilines))
W('\t\t\t}')
W('\t\t}')
# skin
W('\t\tSkin')
W('\t\t{')
W('\t\t\tTransform')
W('\t\t\t{')
W('\t\t\t\tfloat[16]')
for ln in fmt_mat(np.eye(4), 4).split("\n"):
    W('\t\t\t\t' + ln)
W('\t\t\t}')
W('\t\t\tSkeleton')
W('\t\t\t{')
W('\t\t\t\tBoneRefArray')
W('\t\t\t\t{')
W('\t\t\t\t\tref\t\t\t// %d' % len(joints))
W('\t\t\t\t\t{')
W('\t\t\t\t\t\t' + ", ".join("$" + node_struct[j] for j in joints))
W('\t\t\t\t\t}')
W('\t\t\t\t}')
W('\t\t\t\tTransform')
W('\t\t\t\t{')
W('\t\t\t\t\tfloat[16]\t// %d' % len(joints))
W('\t\t\t\t\t{')
for k, bind in enumerate(bone_binds):
    f = ogex_mat(bind)
    comma = "," if k < len(bone_binds) - 1 else ""
    W('\t\t\t\t\t\t{' + ", ".join("%.6f" % v for v in f) + '}' + comma)
W('\t\t\t\t\t}')
W('\t\t\t\t}')
W('\t\t\t}')
# bone count/index/weight from JOINTS_0/WEIGHTS_0
jo = acc(attrs["JOINTS_0"]).astype(np.uint16)
we = acc(attrs["WEIGHTS_0"]).astype(np.float32)
counts = []; indices = []; weights = []
for v in range(vcount):
    cnt = 0
    for k in range(4):
        w = float(we[v, k])
        if w > 1e-6:
            indices.append(int(jo[v, k])); weights.append(w); cnt += 1
    counts.append(cnt)
W('\t\t\tBoneCountArray')
W('\t\t\t{')
W('\t\t\t\tunsigned_int16\t\t// %d' % vcount)
W('\t\t\t\t{')
clines = [", ".join(str(c) for c in counts[i:i + 60]) for i in range(0, vcount, 60)]
W(",\n".join("\t\t\t\t\t" + ln for ln in clines))
W('\t\t\t\t}')
W('\t\t\t}')
W('\t\t\tBoneIndexArray')
W('\t\t\t{')
W('\t\t\t\tunsigned_int16\t\t// %d' % len(indices))
W('\t\t\t\t{')
ilines = [", ".join(str(c) for c in indices[i:i + 60]) for i in range(0, len(indices), 60)]
W(",\n".join("\t\t\t\t\t" + ln for ln in ilines))
W('\t\t\t\t}')
W('\t\t\t}')
W('\t\t\tBoneWeightArray')
W('\t\t\t{')
W('\t\t\t\tfloat\t\t// %d' % len(weights))
W('\t\t\t\t{')
wlines = [", ".join("%.6f" % c for c in weights[i:i + 30]) for i in range(0, len(weights), 30)]
W(",\n".join("\t\t\t\t\t" + ln for ln in wlines))
W('\t\t\t\t}')
W('\t\t\t}')
W('\t\t}')
W('\t}')
W('}')

# Camera aimed at the character (origin, 1.65m tall, faces +X). Front view from +X.
W('')
W('CameraNode $p01cam')
W('{')
W('\tName {string {"p01_camera"}}')
W('\tObjectRef {ref {$p01camobj}}')
W('\tTransform %transform')
W('\t{')
W('\t\tfloat[16]')
W('\t\t{')
W('\t\t\t{1.0, 0.0, 0.0, 0.0,')
W('\t\t\t 0.0, 1.0, 0.0, 0.0,')
W('\t\t\t 0.0, 0.0, 1.0, 0.0,')
W('\t\t\t %.6f, %.6f, %.6f, 1.0}' % (CAM_LOC[0], CAM_LOC[1], CAM_LOC[2]))
W('\t\t}')
W('\t}')
W('\tExtension (applic = "MyGameEngine", type = "camera_target")')
W('\t{')
W('\t\tfloat[3] {{%.6f, %.6f, %.6f}}' % (CAM_TARGET[0], CAM_TARGET[1], CAM_TARGET[2]))
W('\t}')
W('}')
W('')
W('CameraObject $p01camobj')
W('{')
W('\tParam (attrib = "fov") {float {%.6f}}' % CAM_FOV)
W('\tParam (attrib = "near") {float {0.1}}')
W('\tParam (attrib = "far") {float {100.0}}')
W('}')

if "--debug-cube" in sys.argv:
    # Unskinned debug cube at character center to isolate render chain vs skinning.
    cx, cy, cz, h = 0.0, 0.6, 0.85, 0.25
    cv = [(cx-h,cy-h,cz-h),(cx+h,cy-h,cz-h),(cx+h,cy+h,cz-h),(cx-h,cy+h,cz-h),
          (cx-h,cy-h,cz+h),(cx+h,cy-h,cz+h),(cx+h,cy+h,cz+h),(cx-h,cy+h,cz+h)]
    ct = [(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),(1,2,6),(1,6,5),(2,3,7),(2,7,6),(3,0,4),(3,4,7)]
    W('')
    W('GeometryNode $dbgcube')
    W('{')
    W('\tName {string {"debug_cube"}}')
    W('\tObjectRef {ref {$dbgcubeobj}}')
    W('\tMaterialRef (index = 0) {ref {$dbgmat}}')
    W('\tTransform %transform')
    W('\t{')
    W('\t\tfloat[16]')
    W('\t\t{')
    W('\t\t\t{1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0}')
    W('\t\t}')
    W('\t}')
    W('}')
    W('GeometryObject $dbgcubeobj')
    W('{')
    W('\tMesh (primitive = "triangles")')
    W('\t{')
    W('\t\tVertexArray (attrib = "position")')
    W('\t\t{')
    W('\t\t\tfloat[3] // 8')
    W('\t\t\t{')
    W('\t\t\t\t' + ", ".join("{" + ",".join("%.3f" % x for x in v) + "}" for v in cv))
    W('\t\t\t}')
    W('\t\t}')
    W('\t\tVertexArray (attrib = "normal")')
    W('\t\t{')
    W('\t\t\tfloat[3] // 8')
    W('\t\t\t{')
    W('\t\t\t\t' + ", ".join("{0.0,0.0,1.0}" for _ in cv))
    W('\t\t\t}')
    W('\t\t}')
    W('\t\tVertexArray (attrib = "texcoord")')
    W('\t\t{')
    W('\t\t\tfloat[2] // 8')
    W('\t\t\t{')
    W('\t\t\t\t' + ", ".join("{0.5,0.5}" for _ in cv))
    W('\t\t\t}')
    W('\t\t}')
    W('\t\tIndexArray')
    W('\t\t{')
    W('\t\t\tunsigned_int32[3] // 12')
    W('\t\t\t{')
    W('\t\t\t\t' + ", ".join("{" + ",".join(str(x) for x in t) + "}" for t in ct))
    W('\t\t\t}')
    W('\t\t}')
    W('\t}')
    W('}')
    W('Material $dbgmat')
    W('{')
    W('\tName {string {"dbg_red"}}')
    W('\tColor (attrib = "diffuse") {float[3] {{1.0, 0.0, 0.0}}}')
    W('}')

open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("S15_OGEX_EXPORT verts=%d tris=%d joints=%d clips=%d tex=%s out=%s bytes=%d" % (
    vcount, len(idx_arr) // 3, len(joints), len(anims), tex_names, OUT, os.path.getsize(OUT)))