"""Small, editable procedural assets for the CPU path. Runs inside Blender."""
from math import pi, radians
import bpy


def material(name, color, metal=0, rough=.35, glow=0):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = mat.diffuse_color
    shader.inputs["Metallic"].default_value = metal
    shader.inputs["Roughness"].default_value = rough
    if glow:
        shader.inputs["Emission Color"].default_value = mat.diffuse_color
        shader.inputs["Emission Strength"].default_value = glow
    return mat


def part(name, center, size, mat, bevel=.04, *, axis=None, bone=None):
    if axis:
        bpy.ops.mesh.primitive_cylinder_add(vertices=40, radius=1, depth=2, location=center)
    else:
        bpy.ops.mesh.primitive_cube_add(location=center)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel:
        mod = obj.modifiers.new("Machined edge", "BEVEL")
        mod.width = min(bevel, min(size)*.49)
        mod.segments = 6
        mod.harden_normals = True
        bpy.ops.object.modifier_apply(modifier=mod.name)
    if axis == "X":
        obj.rotation_euler.y = pi/2
    if axis == "Y":
        obj.rotation_euler.x = pi/2
    obj.data.materials.append(mat)
    if bone:
        obj["joint"] = bone
    return obj


def robot(paint, dark, trim, light):
    def piece(joint, location, size, mat, bevel=.05, axis=None):
        return part(joint, location, size, mat, bevel, axis=axis, bone=joint)

    bones = [("Core", (0,0,.83), (0,0,1.75), None),
             ("Head", (0,0,1.75), (0,0,2.55), "Core")]
    piece("Core", (0,0,1.25), (1.05,.72,1.0), paint,.25)
    piece("Core", (0,0,1.79), (.54,.54,.28), dark,.035,"Z")
    piece("Core", (0,-.362,1.31), (.55,.076,.29), dark,.036)
    piece("Core", (0,-.41,1.31), (.35,.036,.071), light,.015)
    piece("Core", (0,.36,1.34), (.81,.38,.76), trim,.12)
    piece("Head", (0,0,2.37), (1.71,1.16,1.19), paint,.38)
    piece("Head", (0,-.316,2.37), (1.55,.76,.94), dark,.32)
    piece("Head", (.47,0,3.10), (.06,.06,.39), dark,.01,"Z")
    piece("Head", (.47,0,3.32), (.17,.17,.17), trim,.082)
    for s in (-1,1):
        suffix = ".L" if s == 1 else ".R"
        arm, hand, leg = (label+suffix for label in ("Arm","Hand","Leg"))
        bones.extend([(arm,(s*.59,0,1.54),(s*.83,0,1.13),"Core"),
                      (hand,(s*.83,0,1.13),(s*.91,0,.66),arm),
                      (leg,(s*.30,0,.94),(s*.30,0,.18),"Core")])
        piece("Head",(s*.28,-.70,2.4),(.145,.096,.325),light,.048)
        piece("Head",(s*.85,0,2.34),(.64,.64,.21),trim,.065,"X")
        piece("Head",(s*.96,0,2.34),(.4,.4,.05),dark,.022,"X")
        piece("Head",(s*.994,0,2.34),(.18,.18,.045),light,.018,"X")
        piece(arm,(s*.60,0,1.54),(.36,.36,.36),dark,.16)
        piece(arm,(s*.735,0,1.325),(.32,.42,.46),trim,.12).rotation_euler.y=-s*.5
        piece(hand,(s*.84,0,1.11),(.27,.3,.27),dark,.12)
        piece(hand,(s*.90,0,.858),(.38,.44,.42),paint,.145)
        piece(hand,(s*.92,-.015,.65),(.29,.33,.22),dark,.087)
        piece(leg,(s*.30,0,.70),(.36,.39,.41),dark,.10)
        piece(leg,(s*.30,0,.465),(.45,.49,.44),paint,.12)
        piece(leg,(s*.30,-.075,.20),(.52,.74,.31),trim,.13)
        piece(leg,(s*.30,-.075,.072),(.53,.75,.14),dark,.06)
    return bones


def rig(bones, animate):
    bpy.ops.object.armature_add(enter_editmode=True)
    arm = bpy.context.object
    arm.name = "Orbit rig"
    ed = arm.data.edit_bones
    ed.remove(ed[0])
    for name, head, tail, parent in bones:
        joint = ed.new(name)
        joint.head, joint.tail = head, tail
        if parent:
            joint.parent = ed[parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    for obj in list(bpy.context.scene.objects):
        if obj.type == "MESH" and obj.get("joint"):
            weights = obj.vertex_groups.new(name=obj["joint"])
            weights.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")
            obj.parent = arm
            obj.modifiers.new("Rigid skin", "ARMATURE").object = arm
    if animate:
        scene = bpy.context.scene
        scene.frame_start, scene.frame_end, scene.render.fps = 1, 73, 24
        for frame, angle, wrist, tilt in [(1,0,0,0),(17,99,52,-8),(27,99,16,-8),
                                          (37,99,52,-5),(47,99,16,-8),(57,99,52,-8),(73,0,0,0)]:
            for name, value in [("Arm.L",angle),("Hand.L",wrist),("Head",tilt)]:
                joint = arm.pose.bones[name]
                joint.rotation_mode = "XYZ"
                # Rotate around the front-to-back axis in armature space.
                from mathutils import Quaternion, Vector
                axis = joint.bone.matrix_local.to_3x3().inverted() @ Vector((0,-1,0))
                joint.rotation_euler = Quaternion(axis, radians(value)).to_euler()
                joint.keyframe_insert("rotation_euler", frame=frame)
        scene.frame_set(1)
    return arm


def relief(path, paint):
    image = bpy.data.images.load(path)
    w,h = image.size
    ratio = 96 / max(w,h)
    w,h = max(2,round(w*ratio)),max(2,round(h*ratio))
    image.scale(w,h)
    pixels = image.pixels[:]
    verts, faces = [], []
    for y in range(h):
        for x in range(w):
            i = y*w+x
            r,g,b,a = pixels[4*i:4*i+4]
            verts.append(((x-w/2)/32, -.45*a*(.21*r+.72*g+.07*b), y/32))
            if x and y:
                faces.append((i-w-1,i-w,i,i-1))
    mesh = bpy.data.meshes.new("Image relief")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new("Relief", mesh)
    bpy.context.collection.objects.link(obj)
    mesh.materials.append(paint)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    mod = obj.modifiers.new("Backing", "SOLIDIFY")
    mod.thickness = .05
    bpy.ops.object.modifier_apply(modifier=mod.name)


def create(spec):
    paint = material("Ceramic", (.76,.81,.89), .17,.28)
    dark = material("Graphite", (.018,.028,.05), .48,.26)
    trim = material("Accent", spec["accent"], .28,.29)
    light = material("Signal", (.015,.47,1), .05,.2,2)
    kind = spec["kind"]
    if kind == "robot":
        return robot(paint,dark,trim,light)
    if kind == "relief":
        relief(spec["input"],trim)
    elif kind in {"chair","desk"}:
        w,d,h = (1,1,.96) if kind == "chair" else (2.4,1.1,1.2)
        part("Top",(0,0,h),(w,d,.135),trim)
        for s in (-1,1):
            for t in (-1,1):
                part("Leg",(s*(w/2-.1),t*(d/2-.1),h/2),(.105,.105,h),dark,.02)
            if kind == "chair":
                part("Rear post",(s*.4,.4,1.44),(.1,.1,.95),dark,.02)
        if kind == "chair":
            part("Back",(0,.4,1.70),(1,.15,.58),trim,.07)
    elif kind == "drone":
        part("Hull",(0,0,.48),(1.12,1.44,.64),paint,.26)
        part("Optic",(0,-.7,.46),(.43,.43,.20),dark,.045,axis="Y")
        part("Lens",(0,-.82,.46),(.22,.22,.06),light,.02,axis="Y")
        for s in (-1,1):
            for t in (-1,1):
                part("Boom",(.68*s,.68*t,.5),(1.76,.13,.16),dark).rotation_euler.z=s*t*pi/4
                part("Rotor",(1.22*s,1.22*t,.55),(.45,.45,.4),trim,axis="Z")
                part("Blade",(1.22*s,1.22*t,.8),(1.5,.16,.07),dark).rotation_euler.z=s*t*.6
    elif kind == "crate":
        part("Case",(0,0,.73),(2,1.4,1.46),trim,.16)
        for s in (-1,1):
            part("Band",(.67*s,0,.73),(.175,1.49,1.52),dark)
        part("Latch",(0,-.71,.93),(.42,.14,.26),paint)
    elif kind == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48,ring_count=24,location=(0,0,1))
        bpy.context.object.data.materials.append(trim)
        bpy.ops.object.shade_smooth()
    elif kind == "cube":
        part("Cube",(0,0,1),(2,2,2),trim,.13)
    else:
        raise ValueError("Unknown procedural asset")
