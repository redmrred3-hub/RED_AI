"""Blender worker. Only the local orchestrator supplies the JSON job."""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_assets import create, material, rig
from scene_probe import scene_report


def select(objects):
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]


def unwrap(meshes):
    select(meshes)
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=.006)
        bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.pack_islands(rotate=True, margin=.005)
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")


def mixer_material(maps):
    mat = material("Mixer • PBR", (.7,.7,.7))
    tree = mat.node_tree
    shader = tree.nodes.get("Principled BSDF")
    link = tree.links.new
    def node(kind, x, y):
        item = tree.nodes.new(kind)
        item.location = (x,y)
        return item

    textures = {}
    normal = next((k for k in ("normal_gl","normal_dx","normal") if k in maps), None)
    for i,(key,path) in enumerate(maps.items()):
        if key.startswith("normal") and key != normal:
            continue
        tex = node("ShaderNodeTexImage",-1250,450-i*320)
        tex.label = key
        tex.image = bpy.data.images.load(path)
        if key != "color":
            tex.image.colorspace_settings.name = "Non-Color"
        tex.image.pack()
        textures[key] = tex.outputs["Color"]
    color = textures.get("color")
    if "ao" in textures:
        mix = node("ShaderNodeMixRGB",-445,420)
        mix.blend_type = "MULTIPLY"
        mix.inputs[0].default_value = 1
        mix.inputs[1].default_value = (1,1,1,1)
        if color is not None:
            link(color,mix.inputs[1])
        link(textures["ao"],mix.inputs[2])
        color = mix.outputs[0]
    if color is not None:
        link(color,shader.inputs["Base Color"])
    for key in ("roughness","metallic"):
        if key in textures:
            link(textures[key],shader.inputs[key.title()])
    vector = None
    if normal:
        rgb = textures[normal]
        if normal == "normal_dx":
            # Convert DirectX green channel into Blender's OpenGL convention.
            separate = node("ShaderNodeSeparateColor",-930,-470)
            invert = node("ShaderNodeMath",-740,-615)
            invert.operation = "SUBTRACT"
            invert.inputs[0].default_value = 1
            combine = node("ShaderNodeCombineColor",-550,-470)
            link(rgb,separate.inputs[0])
            link(separate.outputs[1],invert.inputs[1])
            link(invert.outputs[0],combine.inputs[1])
            for channel in (0,2):
                link(separate.outputs[channel],combine.inputs[channel])
            rgb = combine.outputs[0]
        norm = node("ShaderNodeNormalMap",-345,-360)
        link(rgb,norm.inputs["Color"])
        vector = norm.outputs["Normal"]
    if "displacement" in textures:
        bump = node("ShaderNodeBump",-160,-640)
        bump.inputs["Distance"].default_value = .03
        link(textures["displacement"], bump.inputs["Height"])
        if vector is not None:
            link(vector,bump.inputs["Normal"])
        vector = bump.outputs["Normal"]
    if vector is not None:
        link(vector,shader.inputs["Normal"])
    return mat


def studio(scene, meshes):
    bpy.context.view_layer.update()
    corners = [ob.matrix_world @ Vector(p) for ob in meshes for p in ob.bound_box]
    low,high = [Vector([func(p[i] for p in corners) for i in range(3)]) for func in (min,max)]
    center = (low+high)/2
    size = max((high-low).length,.05)
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.color = (.072,.092,.14)
    bpy.ops.object.camera_add(location=center+Vector((.82,-1.86,.65))*size)
    cam = scene.camera = bpy.context.object
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = size*1.07
    cam.data.clip_end = size*10 + 10
    cam.rotation_euler = (center-cam.location).to_track_quat("-Z","Y").to_euler()
    for offset,color,power in [((-1,-1,1.55),(1,.94,.89),95),((1,-.5,.55),(.55,.74,1),55),
                               ((0,1,1),(.4,.65,1),135)]:
        bpy.ops.object.light_add(type="AREA",location=center+Vector(offset)*size)
        lamp = bpy.context.object
        lamp.rotation_euler = (center-lamp.location).to_track_quat("-Z","Y").to_euler()
        lamp.data.energy = power*size**2
        lamp.data.color, lamp.data.size = color,size
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 4
    scene.render.resolution_x = scene.render.resolution_y = 512
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.use_compositing = False
    scene.render.use_sequencer = False


def bake_ao(meshes, folder):
    target = bpy.data.images.new("RED AO", width=512, height=512, is_data=True)
    nodes = []
    select(meshes)
    for mat in {slot.material for ob in meshes for slot in ob.material_slots if slot.material}:
        mat.use_nodes = True
        tree = mat.node_tree
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.image = target
        tree.nodes.active = tex
        nodes.append((tree, tex))
    if "FINISHED" not in bpy.ops.object.bake(type="AO", margin=2, use_clear=True):
        raise RuntimeError("AO bake cancelled")
    target.file_format = "PNG"
    target.filepath_raw = str(folder / "AmbientOcclusion.png")
    target.save()
    for tree,tex in nodes:
        tree.nodes.remove(tex)


def animation_checks(meshes, arms, scene):
    result = {"bones":sum(len(a.data.bones) for a in arms), "actions":len(bpy.data.actions),
              "unweighted_vertices":0, "frames":[scene.frame_start,scene.frame_end]}
    for obj in meshes:
        arm = obj.find_armature()
        if arm:
            groups = {g.index for g in obj.vertex_groups if g.name in arm.data.bones}
            result["unweighted_vertices"] += sum(not any(g.group in groups and g.weight > 0 for g in v.groups)
                                                 for v in obj.data.vertices)
    if arms and bpy.data.actions:
        original = scene.frame_current
        for frame in (scene.frame_start,(scene.frame_start+scene.frame_end)//2,scene.frame_end):
            scene.frame_set(frame)
            if not all(math.isfinite(x) for arm in arms for bone in arm.pose.bones for row in bone.matrix for x in row):
                raise ValueError("Non-finite pose detected")
        scene.frame_set(original)
    return result


def build(job, folder):
    def stage(value):
        (folder / "progress.txt").write_text(value)
    stage("Building geometry")
    existing = job["kind"] == "blend"
    if existing:
        if not bpy.data.filepath or not Path(job["input"]).samefile(bpy.data.filepath):
            raise ValueError("Project failed to load")
        if bpy.data.version[:2] > bpy.app.version[:2]:
            raise ValueError("Project requires newer Blender")
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    skeleton = None
    if job["kind"] == "glb":
        bpy.ops.import_scene.gltf(filepath=job["input"])
    elif not existing:
        skeleton = create(job)
    meshes = [ob for ob in scene.objects if ob.type == "MESH" and len(ob.data.polygons)]
    if not meshes:
        raise ValueError("No mesh surfaces to process")
    if any(ob.library or ob.data.library or ob.hide_get() or ob.hide_select or ob.hide_viewport for ob in meshes):
        raise ValueError("Make meshes local, visible and selectable in a working copy first")
    targets = [ob for ob in meshes if not job["target"] or ob.name == job["target"]]
    if not targets:
        raise ValueError("Target mesh name not found in the active scene")
    recolor = job["kind"] in ("glb","blend") and job["recolor"] and not job["maps"]
    if job["maps"] and job["kind"] in ("glb","blend") and any(not ob.data.uv_layers for ob in meshes):
        raise ValueError("Export UVs to Mixer first and apply maps to the same unwrapped model")
    for ob in targets:
        if job["smooth"] or job["bevel"] or recolor:
            if ob.data.users > 1:
                ob.data = ob.data.copy()
            if job["smooth"]:
                for poly in ob.data.polygons:
                    poly.use_smooth = True
            if job["bevel"]:
                bevel = ob.modifiers.new("RED bevel","BEVEL")
                bevel.width, bevel.segments = job["bevel"],3
                bevel.limit_method = "ANGLE"
            if recolor:
                ob.data.materials.clear()
                ob.data.materials.append(material("Accent",job["accent"]))
                for face in ob.data.polygons:
                    face.material_index = 0
    stage("Preparing UVs")
    if job["unwrap"] or job["bake"] or job["kind"] not in ("glb","blend"):
        unwrap(meshes)
    else:
        missing = [o for o in meshes if not o.data.uv_layers]
        if missing:
            unwrap(missing)
    if job["maps"]:
        stage("Connecting Mixer maps")
        mat = mixer_material(job["maps"])
        for ob in meshes:
            ob.data.materials.clear()
            ob.data.materials.append(mat)
            for face in ob.data.polygons:
                face.material_index = 0
    for ob in meshes:
        if not ob.material_slots:
            ob.data.materials.append(material("Surface",job["accent"],.12,.47))
    if skeleton:
        rig(skeleton,job["animate"])
    arms = [ob for ob in scene.objects if ob.type == "ARMATURE"]
    if job["scale"] != 1 or job["turn"]:
        roots = set()
        for ob in meshes+arms:
            while ob.parent:
                ob = ob.parent
            roots.add(ob)
        from mathutils import Matrix
        transform = Matrix.Rotation(math.radians(job["turn"]),4,"Z") @ Matrix.Scale(job["scale"],4)
        for ob in roots:
            ob.matrix_world = transform @ ob.matrix_world
    bpy.context.view_layer.update()
    select(meshes)
    stage("Exporting Mixer geometry")
    bpy.ops.wm.obj_export(filepath=str(folder/"Mixer.obj"),export_selected_objects=True,
                          export_materials=False,export_uv=True,export_normals=True)
    studio(scene,meshes)
    if job["bake"]:
        stage("Baking ambient occlusion")
        bake_ao(meshes,folder)
    checks = animation_checks(meshes,arms,scene)
    stage("Checking mesh and rig")
    report = scene_report(scene,audit=True)
    report.update(animation=checks,blender_version=bpy.app.version_string,
                  maps=sorted(job["maps"]),kind=job["kind"])
    report["textures"] = [{"name":img.name,"size":list(img.size),
                           "color_space":img.colorspace_settings.name,"packed":bool(img.packed_file)}
                          for img in bpy.data.images if img.source=="FILE"]
    report["texture_warnings"] = []
    if len({tuple(img["size"]) for img in report["textures"]}) > 1:
        report["texture_warnings"].append("Mixed texture resolutions. Check the intended texel density.")
    if any(0 in img["size"] for img in report["textures"]):
        report["texture_warnings"].append("One or more texture files failed to load.")
    select(meshes+arms)
    stage("Exporting GLB and FBX")
    bpy.ops.export_scene.gltf(filepath=str(folder/"asset.glb"),export_format="GLB",
                              use_selection=True,export_animations=bool(arms),export_cameras=False,
                              export_apply=not any(ob.data.shape_keys for ob in meshes))
    bpy.ops.export_scene.fbx(filepath=str(folder/"Unreal.fbx"),use_selection=True,
                             object_types={"MESH","ARMATURE"},add_leaf_bones=False,
                             axis_forward="-Y",axis_up="Z",bake_anim=bool(arms),
                             bake_anim_use_nla_strips=False,bake_anim_use_all_actions=False,
                             path_mode="COPY",embed_textures=True)
    if job["render"]:
        stage("Rendering on CPU")
        scene.render.filepath = str(folder/"render.png")
        bpy.ops.render.render(write_still=True)
        scene.render.filepath = "//render.png"
    bpy.ops.wm.save_as_mainfile(filepath=str(folder/"asset.blend"),copy=True,relative_remap=True)
    (folder/"report.json").write_text(json.dumps(report,indent=2),encoding="utf8")


if __name__ == "__main__":
    spec = Path(sys.argv[-1])
    try:
        build(json.loads(spec.read_text(encoding="utf8")),spec.parent)
    except Exception as exc:
        (spec.parent/"error.txt").write_text(str(exc)[:800],encoding="utf8")
        raise
