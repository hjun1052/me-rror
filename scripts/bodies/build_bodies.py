# Builds the selectable avatar bodies (public/bodies/<name>.glb) from Microsoft Rocketbox avatars (MIT licence,
# https://github.com/microsoft/Microsoft-Rocketbox). The head is cut off: the app puts the scanned head on the neck.
#
#   /Applications/Blender.app/Contents/MacOS/Blender -b --python scripts/bodies/build_bodies.py -- <rocketbox Adults dir> public/bodies Female_Adult_01 ...
#
# <rocketbox Adults dir> holds <Name>/Export/<Name>.fbx and <Name>/Textures/*_{body,head}_{color,normal}.tga.
import bpy, bmesh, sys, os, glob
import numpy as np

args = sys.argv[sys.argv.index("--") + 1:]
SRC, OUT, NAMES = os.path.abspath(args[0]), os.path.abspath(args[1]), args[2:]
os.makedirs(OUT, exist_ok=True)

# Biped bone -> name the app poses (src/avatar/body.ts POSED_BONES).
BONES = {"Pelvis": "pelvis", "Spine": "spine_01", "Spine1": "spine_02", "Spine2": "spine_03", "Neck": "neck_01", "Head": "head"}
for S, s in (("L", "l"), ("R", "r")):
    BONES.update({f"{S} Clavicle": f"clavicle_{s}", f"{S} UpperArm": f"upperarm_{s}", f"{S} Forearm": f"lowerarm_{s}",
                  f"{S} Hand": f"hand_{s}", f"{S} Thigh": f"thigh_{s}", f"{S} Calf": f"calf_{s}", f"{S} Foot": f"foot_{s}",
                  f"{S} Toe0": f"ball_{s}"})
    for i, f in enumerate(["thumb", "index", "middle", "ring", "pinky"]):
        for j in range(3):
            BONES[f"{S} Finger{i}{'' if j == 0 else j}"] = f"{f}_0{j + 1}_{s}"


def clear():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.armatures):
        for x in list(coll):
            coll.remove(x)


def build(name):
    clear()
    bpy.ops.import_scene.fbx(filepath=os.path.join(SRC, name, "Export", name + ".fbx"))
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    mesh = next(o for o in bpy.data.objects if o.type == "MESH")
    for o in list(bpy.data.objects):
        if o.type == "EMPTY":
            bpy.data.objects.remove(o, do_unlink=True)

    # Textures: point at the downloaded files; drop specular/opacity maps (not used).
    tex_dir = os.path.join(SRC, name, "Textures")
    for m in mesh.data.materials:
        for n in list(m.node_tree.nodes):
            if n.type != "TEX_IMAGE" or not n.image:
                continue
            base = os.path.basename(n.image.filepath.replace("\\", "/"))
            path = os.path.join(tex_dir, base)
            if ("_color" in base or "_normal" in base) and os.path.exists(path):
                n.image = bpy.data.images.load(path, check_existing=True)
                if "_normal" in base:
                    n.image.colorspace_settings.name = "Non-Color"
            else:
                m.node_tree.nodes.remove(n)
        bsdf = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf:
            bsdf.inputs["Roughness"].default_value = 0.7
            bsdf.inputs["Metallic"].default_value = 0.0

    # Head subtree weight per vertex (head bone + facial bones).
    head_bones = {b.name for b in arm.data.bones["Bip01 Head"].children_recursive} | {"Bip01 Head"}
    hg = {g.index for g in mesh.vertex_groups if g.name in head_bones}
    hand_g = {g.index for g in mesh.vertex_groups if g.name in ("Bip01 L Hand", "Bip01 R Hand")}
    me = mesh.data
    head_w = np.array([sum(e.weight for e in v.groups if e.group in hg) for v in me.vertices])
    mats = [m.name for m in me.materials]
    opac = next((i for i, n in enumerate(mats) if n.endswith("_opacity")), -1)
    headm = next(i for i, n in enumerate(mats) if n.endswith("_head"))
    bodym = next(i for i, n in enumerate(mats) if n.endswith("_body"))
    M = mesh.matrix_world
    W = np.array([tuple(M @ v.co) for v in me.vertices])  # world metres, Z up, face toward -Y

    # Measurements the app fits the scanned head to.
    head_vs = sorted({i for p in me.polygons if p.material_index == headm for i in p.vertices})
    hv = [i for i in head_vs if head_w[i] > 0.5]
    nose = W[min(hv, key=lambda i: W[i][1])]
    # chin point (front 4.5 cm), not the under-chin skin behind it
    chin = W[min((i for i in hv if abs(W[i][0]) < 0.01 and W[i][1] < nose[1] + 0.045), key=lambda i: W[i][2])]
    joint = np.array(tuple(arm.matrix_world @ arm.data.bones["Bip01 Head"].head_local))
    stature = float(max(W[i][2] for i in head_vs))
    d = nose - joint
    # Skin reference colour (sRGB 0-1): the body texture under the hands. The app tints texels close to it.
    img = next(n.image for n in me.materials[bodym].node_tree.nodes if n.type == "TEX_IMAGE" and n.image and "_color" in n.image.name)
    px = np.empty(img.size[0] * img.size[1] * 4, dtype=np.float32); img.pixels.foreach_get(px)
    px = px.reshape(img.size[1], img.size[0], 4)
    uvl = me.uv_layers.active.data
    cols = []
    for p in me.polygons:
        if p.material_index != bodym:
            continue
        for li in p.loop_indices:
            vi = me.loops[li].vertex_index
            if any(e.group in hand_g and e.weight > 0.6 for e in me.vertices[vi].groups):
                u, v = uvl[li].uv
                cols.append(px[min(img.size[1] - 1, int(v % 1 * img.size[1])), min(img.size[0] - 1, int(u % 1 * img.size[0])), :3])
    skin = np.median(np.array(cols), axis=0) if cols else np.array([0.8, 0.6, 0.5])

    # Cut: hair cards and the head (keep the upper neck: it runs up inside the scanned head).
    bpy.context.view_layer.objects.active = mesh
    bm = bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table()
    kill = {f for f in bm.faces if f.material_index == opac}
    kill |= {f for f in bm.faces if all(head_w[v.index] > 0.97 for v in f.verts)}
    bmesh.ops.delete(bm, geom=list(kill), context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    # Long hair is head-material geometry too (down the back, over the shoulders): keep only the head-material
    # pieces connected to the neck itself; the hair shells left after the cut are separate pieces.
    n0 = np.array(tuple(arm.matrix_world @ arm.data.bones["Bip01 Neck"].head_local))

    def on_neck(v):
        p = M @ v.co
        if not n0[2] <= p.z <= joint[2]:
            return False
        a = n0 + (p.z - n0[2]) / max(1e-6, joint[2] - n0[2]) * (joint - n0)
        return np.hypot(p.x - a[0], p.y - a[1]) < 0.075
    seen, drop = set(), []
    for f0 in bm.faces:
        if f0.material_index != headm or f0 in seen:
            continue
        comp, stack = [], [f0]; seen.add(f0)
        while stack:
            f = stack.pop(); comp.append(f)
            for v in f.verts:
                for g in v.link_faces:
                    if g.material_index == headm and g not in seen:
                        seen.add(g); stack.append(g)
        if not any(on_neck(v) for f in comp for v in f.verts):
            drop += comp
    # Hair joined to the neck skin: head-material faces wide of the neck at the sides/back (the chest skin in front
    # of the neck stays).
    def hair(v):
        p = M @ v.co
        t = min(1.0, max(0.0, (p.z - n0[2]) / max(1e-6, joint[2] - n0[2])))
        a = n0 + t * (joint - n0)
        return np.hypot(p.x - a[0], p.y - a[1]) > 0.095 and p.y > a[1] - 0.03
    drop += [f for f in bm.faces if f.material_index == headm and f not in drop and any(hair(v) for v in f.verts)]
    bmesh.ops.delete(bm, geom=drop, context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bm.to_mesh(me); bm.free()

    # Neck (head material remnant) as its own mesh: the app reshapes and blends it into the scanned head.
    mesh.select_set(True); bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.separate(type="MATERIAL"); bpy.ops.object.mode_set(mode="OBJECT")
    parts = [o for o in bpy.data.objects if o.type == "MESH"]
    for o in parts:
        o.name = "neck" if any(m and m.name.endswith("_head") for m in o.data.materials) and len(o.data.polygons) and \
            o.data.materials[o.data.polygons[0].material_index].name.endswith("_head") else "body"
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.material_slot_remove_unused()

    # App bone names; thighs hang from the pelvis (Biped hangs them from the spine, so leaning moved the legs).
    for b in arm.data.bones:
        if b.name.startswith("Bip01 ") and b.name[6:] in BONES:
            b.name = BONES[b.name[6:]]
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    for s in "lr":
        arm.data.edit_bones[f"thigh_{s}"].parent = arm.data.edit_bones["pelvis"]
    bpy.ops.object.mode_set(mode="OBJECT")

    # Meshes at the scene root (not under the 0.01-scaled armature node), so their world matrix is plain metres.
    for o in [o for o in bpy.data.objects if o.type == "MESH"]:
        mw = o.matrix_world.copy(); o.parent = None; o.matrix_world = mw

    # glTF extras (three.js userData), app space: metres, Y up, face toward +Z.
    arm["nose_chin"] = float(nose[2] - chin[2])
    arm["stature"] = stature
    arm["nose_offset"] = [float(d[0]), float(d[2]), float(-d[1])]
    arm["skin_ref"] = [float(c) for c in skin]

    bpy.ops.object.select_all(action="DESELECT")
    for o in [arm] + [o for o in bpy.data.objects if o.type == "MESH"]:
        o.select_set(True)
    path = os.path.join(OUT, name + ".glb")
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True, export_apply=True,
                              export_skins=True, export_morph=False, export_animations=False, export_extras=True,
                              export_image_format="JPEG", export_jpeg_quality=82, export_yup=True)
    print("WROTE", path, os.path.getsize(path), dict(nose_chin=arm["nose_chin"], stature=stature, skin=list(skin)))


for n in NAMES:
    build(n)
