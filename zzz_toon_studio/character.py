"""ZZZ Toon Studio — character pipeline (self-contained).

This module owns everything that happens to the *character*:

    import_character(context, settings)   -> Armature | None
    analyze_character(context, settings)  -> dict | None
    apply_character(context, settings)    -> dict | None
    remove_character_setup(context, settings) -> dict

It never imports the legacy ``zzz_shader`` add-on.  The only inputs it uses are
the PMX/FBX/GLB file on disk (through ``mmd_tools`` / Blender's importers) and
the materials that the importer created.  The *base colour texture* of every
imported material is discovered from the original material node tree itself
(the image node that is not a toon/sphere lookup), so the mapping stays exactly
what the model author intended.

--------------------------------------------------------------------------
Shading model (EEVEE, Blender 4.2+/5.x)
--------------------------------------------------------------------------
The look is a real-light cel shader, not a flat unlit texture:

    Diffuse(white) -> Shader to RGB -> RGB to BW -> ColorRamp (hard / soft bands)
        = "light tint"  (cool violet/cyan in shadow -> warm white in the light)
    ColorRamp(gray) = "lit mask" (used by rim, hair ring, warm bloom)
    final emission  = base_texture * light_tint  [+ rim]  [+ hair ring]

Because the bands are driven by *actual* scene lighting, the character answers
sun lights, coloured fills and the world ambient.  Shadow colour is achieved by
*tinting* the base texture (multiply), so a pink hairdo keeps its hue in the
shadow, only pushed toward cool violet/blue.

Recommended lighting (tuned for sun strength **2.5 – 4.0**, default 3.0):

  * Key sun:  strength 3.0  warm white (1.00, 0.94, 0.84), coming from the
              camera's left/front, elevation 35–50 deg.
  * World:    cool cyan-blue, strength 0.25–0.40, e.g. rgb(0.35, 0.50, 0.80)
              * 0.30.  Do NOT go above ~0.6: the ambient luminance then crosses
              the shadow threshold and the shadows turn grey.
  * Fill sun: strength 1.0–1.5, cool (0.70, 0.85, 1.00), from camera right/front.
  * Rim sun:  strength 1.5–2.5, cool white, from behind the character.
  * Avoid strong point lamps in front of the face; they flatten the bands.

If you change the key light by more than ~±40 %, retune the band stops in
``_STYLES`` (thresholds are in Shader-to-RGB luminance: with sun 3.0 a white
diffuse surface facing the sun reads ~0.95; facing away it reads the world
ambient ~0.15–0.25).

View transform: **Standard** (the shader outputs display-referred, saturated
colours; AgX would desaturate them).  Base values stay <= ~0.95 so the
compositor still has head-room for bloom.

--------------------------------------------------------------------------
Outline (inverted hull)
--------------------------------------------------------------------------
A Solidify modifier is appended *after* the Armature modifier of each mesh:
``offset=1.0, use_flip_normals=True, use_rim=False, material_offset=n`` where
``n`` is the number of toon material slots.  The object gets ``[toon_0..n-1,
outline_0..n-1]``; the outline materials are flat Emission with
``use_backface_culling=True`` so only the inside-facing shell remains, i.e. a
dark rim *outside* the silhouette.  The shell follows the armature deformation
because Solidify sits after the Armature modifier.  Eye / brow / mouth / teeth
parts and the hair-highlight overlay shell never receive an outline, and no
outline is produced when ``outline_strength <= 0``.

Idempotency: every source material is remembered on the object custom property
``zzz_orig_mats``; toon/outline material datablocks are named
``ZZZ_<source>`` / ``ZZZ_Outline_<kind>`` and rebuilt in place on every call.
``apply_character`` can therefore be run any number of times without stacking
modifiers, material slots or materials.
"""

from __future__ import annotations

import math
import os
import re

import bpy
from mathutils import Vector

try:  # numpy ships with Blender; the fallbacks keep the module importable
    import numpy as _np
except Exception:  # pragma: no cover
    _np = None

# --------------------------------------------------------------------------- #
# constants
# --------------------------------------------------------------------------- #
TOON_PREFIX = "ZZZ_"
OUTLINE_PREFIX = "ZZZ_Outline_"
SOLIDIFY_NAME = "ZZZ_Outline"
PROP_ORIG = "zzz_orig_mats"        # on mesh objects: JSON list of source material names
PROP_HIDDEN = "zzz_hidden_by_zzz"  # on objects hidden by us: "rigid" | "overlay"
PROP_ROLE = "zzz_toon_role"        # on materials: "toon" | "outline" | "outline_none"
SCENE_LAST_ARM = "zzz_toon_last_armature"

#: Outline thickness as a fraction of character height, before per-category and
#: ``outline_strength`` scaling.  0.0024 * 1.45 m ~= 3.5 mm.
OUTLINE_BASE = 0.0024

#: Shadow-tint / lit-tint / band layout per character category.
#:  - shadow / lit are multipliers on the base texture colour (linear space:
#:    a shadow of (0.50, 0.48, 0.78) keeps the hue but swings it toward violet,
#:    the "warm" lit tint (1.0, 0.975, 0.93) warms the lit side).
#:  - "CONSTANT" ramps give crisp two/three-tone cel bands, "EASE" ramps give
#:    soft gradients (used for face/eye so they never look dirty).
#:  - "stops": (position, "shadow" | "lit") for the tint ramp.
#:  - "mask_stops": positions of the lit-mask ramp (0 = unlit, 1 = lit).
#:  - "bias": added to the luminance before the ramps (lifts face/eye out of
#:    shadow a little so facial features stay clean).
_STYLES = {
    "cloth": {
        "sat": 1.26, "val": 1.03, "ramp": "CONSTANT",
        "stops": ((0.0, "shadow"), (0.50, "mid"), (0.78, "lit")),
        "shadow": (0.40, 0.42, 0.78), "mid": (0.67, 0.69, 0.95), "lit": (1.0, 0.972, 0.92),
        "mask_stops": ((0.0, 0.0), (0.50, 0.25), (0.78, 1.0)),
        "bias": 0.0,
        "rim": 0.52, "rim_cool": (0.38, 0.72, 1.0), "rim_warm": (1.0, 0.88, 0.64),
        "outline": "cloth", "thickness": 1.0, "ring": 0.0,
    },
    "hair": {
        "sat": 1.28, "val": 1.03, "ramp": "CONSTANT",
        "stops": ((0.0, "shadow"), (0.48, "mid"), (0.76, "lit")),
        "shadow": (0.52, 0.47, 0.86), "mid": (0.78, 0.77, 0.97), "lit": (1.0, 0.97, 0.92),
        "mask_stops": ((0.0, 0.0), (0.48, 0.25), (0.76, 1.0)),
        "bias": 0.0,
        "rim": 0.55, "rim_cool": (0.46, 0.74, 1.0), "rim_warm": (1.0, 0.90, 0.70),
        "outline": "hair", "thickness": 0.92, "ring": 1.0,
    },
    "skin": {
        "sat": 1.12, "val": 1.03, "ramp": "EASE",
        "stops": ((0.0, "shadow"), (0.40, "shadow"), (0.80, "lit")),
        "shadow": (0.70, 0.55, 0.68), "mid": None, "lit": (1.0, 0.975, 0.93),
        "mask_stops": ((0.0, 0.0), (0.40, 0.0), (0.80, 1.0)),
        "bias": 0.0,
        "rim": 0.32, "rim_cool": (0.48, 0.74, 1.0), "rim_warm": (1.0, 0.90, 0.70),
        "outline": "skin", "thickness": 0.62, "ring": 0.0,
    },
    "face": {
        "sat": 1.09, "val": 1.03, "ramp": "EASE",
        "stops": ((0.0, "shadow"), (0.46, "shadow"), (0.85, "lit")),
        "shadow": (0.83, 0.69, 0.77), "mid": None, "lit": (1.0, 0.98, 0.95),
        "mask_stops": ((0.0, 0.0), (0.46, 0.0), (0.85, 1.0)),
        "bias": 0.05,
        "rim": 0.22, "rim_cool": (0.50, 0.74, 1.0), "rim_warm": (1.0, 0.91, 0.72),
        "outline": "face", "thickness": 0.42, "ring": 0.0,
    },
    "eye": {
        "sat": 1.22, "val": 1.06, "ramp": "EASE",
        "stops": ((0.0, "shadow"), (0.12, "shadow"), (0.36, "lit")),
        "shadow": (0.84, 0.87, 0.98), "mid": None, "lit": (1.0, 0.985, 0.96),
        "mask_stops": ((0.0, 0.0), (0.12, 0.0), (0.36, 1.0)),
        "bias": 0.05,
        "rim": 0.0, "rim_cool": (0.5, 0.7, 1.0), "rim_warm": (1.0, 0.9, 0.7),
        "outline": None, "thickness": 0.0, "ring": 0.0,
    },
    "feature": {
        "sat": 1.10, "val": 1.03, "ramp": "EASE",
        "stops": ((0.0, "shadow"), (0.15, "shadow"), (0.40, "lit")),
        "shadow": (0.84, 0.84, 0.94), "mid": None, "lit": (1.0, 0.98, 0.955),
        "mask_stops": ((0.0, 0.0), (0.15, 0.0), (0.40, 1.0)),
        "bias": 0.03,
        "rim": 0.0, "rim_cool": (0.5, 0.7, 1.0), "rim_warm": (1.0, 0.9, 0.7),
        "outline": None, "thickness": 0.0, "ring": 0.0,
    },
}

_OUTLINE_SRGB = {  # flat outline colours (sRGB, converted to linear for emission)
    "cloth": (0.105, 0.115, 0.255),   # deep navy
    "skin": (0.36, 0.225, 0.185),     # warm brown
    "face": (0.42, 0.26, 0.22),       # slightly darker warm brown, very thin
    "default": (0.105, 0.115, 0.255),
}

_FALLBACK_SRGB = {
    "face": (0.93, 0.80, 0.74),
    "skin": (0.92, 0.78, 0.72),
    "hair": (0.85, 0.45, 0.56),
    "eye": (0.35, 0.55, 0.80),
    "feature": (0.32, 0.23, 0.26),
    "cloth": (0.72, 0.74, 0.84),
}

# alpha statistics cache: (name, filepath, size) -> dict
_IMAGE_STATS = {}

_OVERLAY_KEYS = ("+", "高光", "ハイライト", "光沢", "highlight", "overlay")
_EYE_KEYS = ("目", "眼", "瞳", "虹膜", "睫", "眉", "eye", "iris", "pupil", "sclera", "lash", "brow", "eyebrow")
_FACE_KEYS = ("颜", "顔", "面", "脸", "臉", "face")
_FEATURE_KEYS = ("口", "齿", "齒", "牙", "舌", "嘴", "鼻", "mouth", "tooth", "teeth", "tongue", "lip", "nose")
_HAIR_KEYS = ("发", "發", "髮", "hair", "bang", "刘海", "劉海", "ponytail", "braid")
_SKIN_KEYS = ("肌", "肤", "膚", "skin", "body", "肢体", "手臂", "腿", "arm", "leg", "hand", "neck")
_CLOTH_KEYS = ("体", "體", "衣", "服", "裙", "带", "帶", "饰", "飾", "袜", "襪", "靴", "鞋", "帽", "手套",
               "cloth", "dress", "skirt", "ribbon", "belt", "sock", "boot", "shoe", "glove", "hat", "armor", "coat", "sleeve")
_TRANSPARENT_KEYS = ("透明", "玻璃", "glass", "transparent", "window", "lens", "泪", "tear", "water")
_NAME_BLACKLIST = ("armature", "arm", "rig", "root", "skeleton", "character", "骨", "骨架", "角色", "rigged")
_RIGID_PARENTS = ("rigidbodies", "rigid_body", "rigidbody", "rigid", "刚体", "剛體", "物理")


# --------------------------------------------------------------------------- #
# colour helpers
# --------------------------------------------------------------------------- #
def _srgb_to_linear(c):
    c = max(0.0, min(1.0, float(c)))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _linear_to_srgb(c):
    c = max(0.0, min(1.0, float(c)))
    return c * 12.92 if c <= 0.0031308 else 1.055 * (c ** (1.0 / 2.4)) - 0.055


def _lin(rgb):
    return tuple(_srgb_to_linear(v) for v in rgb)


def _clamp01(v):
    return max(0.0, min(1.0, v))


# --------------------------------------------------------------------------- #
# name based classification
# --------------------------------------------------------------------------- #
def _is_overlay_name(name):
    """True for MMD 'highlight overlay' materials/objects (e.g. ``髮+``)."""
    if not name:
        return False
    s = str(name).strip()
    if not s:
        return False
    if "+" in s or s.endswith("＋"):
        return True
    low = s.lower()
    return any(k in s for k in ("高光", "ハイライト", "光沢")) or any(k in low for k in ("highlight", "overlay"))


def _classify(mat_name, obj_name):
    """Category of a source material: face / hair / skin / eye / feature / cloth.

    Material name wins (it is the author's category), object name is only a
    fallback for anonymous materials.
    """
    for raw in (mat_name or "", obj_name or ""):
        s = str(raw).strip()
        if not s:
            continue
        low = s.lower()
        # strip mmd_tools prefixes like "mmd_" or "ZZZ_"
        low = low.replace("mmd_", "").replace("zzz_", "")
        if any(k in low for k in _EYE_KEYS):
            return "eye"
        if any(k in low for k in _FACE_KEYS):
            return "face"
        if any(k in low for k in _FEATURE_KEYS):
            return "feature"
        if any(k in low for k in _HAIR_KEYS):
            return "hair"
        if any(k in low for k in _SKIN_KEYS):
            return "skin"
        if any(k in low for k in _CLOTH_KEYS):
            return "cloth"
    return "cloth"


def _material_category(src_mat, obj_name):
    """Returns (category, overlay_flag)."""
    mname = src_mat.name if src_mat is not None else ""
    if _is_overlay_name(mname) or _is_overlay_name(obj_name):
        return "hair", True
    return _classify(mname, obj_name), False


# --------------------------------------------------------------------------- #
# small object helpers
# --------------------------------------------------------------------------- #
def _in_scene(ob, scene):
    if ob is None or scene is None:
        return False
    try:
        return ob.name in scene.objects
    except Exception:
        return False


def _is_visible(ob):
    """Visible for framing purposes (excludes objects hidden by us or the user)."""
    if ob is None:
        return False
    try:
        if ob.hide_render or ob.hide_viewport:
            return False
    except Exception:
        pass
    try:
        if ob.hide_get():
            return False
    except Exception:
        pass
    return True


def _ancestors(ob, limit=10):
    out = []
    p = ob.parent if ob is not None else None
    n = 0
    while p is not None and n < limit:
        out.append(p)
        p = p.parent
        n += 1
    return out


def _is_rigid(ob):
    """True for MMD rigid-body meshes / their parent empties."""
    if ob is None:
        return False
    try:
        mmd_type = getattr(ob, "mmd_type", None)
        if mmd_type in ("RIGID_BODY", "RIGID_BODY_OBJECT"):
            return True
    except Exception:
        pass
    try:
        if ob.get("mmd_type") in ("RIGID_BODY", "RIGID_BODY_OBJECT"):
            return True
    except Exception:
        pass
    low = ob.name.lower()
    if low.startswith("rigidbody") or low.startswith("rigid_body") or low.startswith("rigidbody."):
        return True
    if ob.type == "MESH":
        try:
            for m in ob.data.materials:
                if m is not None and m.name.startswith("mmd_tools_rigid"):
                    return True
        except Exception:
            pass
    for p in _ancestors(ob):
        pn = p.name.lower()
        if pn in _RIGID_PARENTS or pn.startswith("rigid"):
            return True
    return False


def _armature_of_object(ob):
    """The armature that drives ``ob`` (modifier first, then parent chain)."""
    if ob is None:
        return None
    for mod in getattr(ob, "modifiers", []):
        if mod.type == "ARMATURE" and mod.object is not None and mod.object.type == "ARMATURE":
            return mod.object
    for p in _ancestors(ob):
        if p.type == "ARMATURE":
            return p
    return None


def _is_overlay_mesh(ob):
    """True for the highlight overlay shell mesh (e.g. ``019_髮+`` / material ``髮+``)."""
    if ob is None or ob.type != "MESH":
        return False
    if _is_overlay_name(ob.name):
        return True
    try:
        for m in ob.data.materials:
            if m is not None and _is_overlay_name(m.name):
                return True
    except Exception:
        pass
    return False


def _is_outline_mod(mod):
    """True for a Solidify modifier created by this module (modifiers have no ID props)."""
    try:
        name = mod.name or ""
    except Exception:
        return False
    return name == SOLIDIFY_NAME or name.startswith(SOLIDIFY_NAME + ".")


def _set_hidden(ob, flag, reason=None):
    if ob is None:
        return
    if flag:
        try:
            ob.hide_render = True
            ob.hide_viewport = True
        except Exception:
            pass
        try:
            ob.hide_set(True)
        except Exception:
            pass
        try:
            ob[PROP_HIDDEN] = reason or "1"
        except Exception:
            pass
    else:
        try:
            ob.hide_render = False
            ob.hide_viewport = False
        except Exception:
            pass
        try:
            ob.hide_set(False)
        except Exception:
            pass
        if PROP_HIDDEN in ob:
            try:
                del ob[PROP_HIDDEN]
            except Exception:
                pass


def _select_only(context, objs):
    """Deselect everything, select ``objs`` and make the first one active."""
    try:
        bpy.ops.object.select_all(action="DESELECT")
    except Exception:
        try:
            for o in context.view_layer.objects:
                try:
                    o.select_set(False)
                except Exception:
                    pass
        except Exception:
            pass
    for o in objs:
        try:
            o.select_set(True)
        except Exception:
            pass
    try:
        if objs:
            context.view_layer.objects.active = objs[0]
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# character discovery
# --------------------------------------------------------------------------- #
def _resolve_armature(context, settings=None):
    scene = context.scene
    if scene is None:
        return None
    # 1) explicit setting
    if settings is not None:
        arm = getattr(settings, "armature", None)
        if arm is not None and getattr(arm, "type", None) == "ARMATURE" and _in_scene(arm, scene):
            return arm
    # 2) selected armature / mesh driven by one
    try:
        sel = list(context.selected_objects)
    except Exception:
        sel = []
    for o in sel:
        if o.type == "ARMATURE" and _in_scene(o, scene) and not _is_rigid(o):
            return o
    for o in sel:
        if o.type == "MESH" and not _is_rigid(o):
            arm = _armature_of_object(o)
            if arm is not None and arm.type == "ARMATURE" and _in_scene(arm, scene):
                return arm
    # 3) active object
    try:
        act = context.view_layer.objects.active
    except Exception:
        act = None
    if act is not None:
        if act.type == "ARMATURE" and _in_scene(act, scene) and not _is_rigid(act):
            return act
        if act.type == "MESH" and not _is_rigid(act):
            arm = _armature_of_object(act)
            if arm is not None and arm.type == "ARMATURE" and _in_scene(arm, scene):
                return arm
    # 4) most recently imported armature
    try:
        last = scene.get(SCENE_LAST_ARM)
    except Exception:
        last = None
    if last:
        arm = bpy.data.objects.get(str(last))
        if arm is not None and arm.type == "ARMATURE" and _in_scene(arm, scene) and not _is_rigid(arm):
            return arm
    # 5) armature with the most visible bound meshes (ignores rigid bodies)
    scores = {}
    for o in scene.objects:
        if o.type != "MESH" or o.data is None or len(o.data.polygons) == 0:
            continue
        if _is_rigid(o) or not _is_visible(o):
            continue
        arm = _armature_of_object(o)
        if arm is not None and arm.type == "ARMATURE" and _in_scene(arm, scene):
            scores[arm.name] = scores.get(arm.name, 0) + 1
    if scores:
        best = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        return bpy.data.objects.get(best)
    return None


def _bound_meshes(scene, arm, visible_only=True):
    """Mesh objects driven by ``arm`` (rigid bodies always excluded)."""
    out = []
    for o in scene.objects:
        if o.type != "MESH" or o.data is None or len(o.data.polygons) == 0:
            continue
        if _is_rigid(o):
            continue
        if _armature_of_object(o) is not arm:
            continue
        if visible_only and not _is_visible(o):
            continue
        out.append(o)
    out.sort(key=lambda o: o.name)
    return out


def _static_meshes(context):
    """Armature-less fallback: selected meshes, else the active mesh."""
    try:
        sel = [o for o in context.selected_objects
               if o.type == "MESH" and o.data is not None and len(o.data.polygons) > 0
               and not _is_rigid(o) and _is_visible(o)]
    except Exception:
        sel = []
    if sel:
        return sorted(sel, key=lambda o: o.name)
    try:
        act = context.view_layer.objects.active
    except Exception:
        act = None
    if act is not None and act.type == "MESH" and act.data is not None and len(act.data.polygons) > 0 \
            and not _is_rigid(act) and _is_visible(act):
        return [act]
    return []


def _character_name(arm, meshes):
    """Character name = prefix of the armature name (``爱芮_arm`` -> ``爱芮``)."""
    if arm is not None:
        raw = arm.name
        token = re.split(r"[_\-\s\.\|]", raw, maxsplit=1)[0].strip()
        if token and token.lower() not in _NAME_BLACKLIST:
            return token
    # fallback: a common root object (MMD root empty '' -> armature/joints/...)
    roots = []
    for o in meshes:
        anc = _ancestors(o)
        roots.append(anc[-1] if anc else o)
    if roots:
        first = roots[0]
        if all(r is first for r in roots):
            token = re.split(r"[_\-\s\.\|]", first.name, maxsplit=1)[0].strip()
            if token and token.lower() not in _NAME_BLACKLIST:
                return token
    # last resort: first mesh name without a leading numeric index
    for o in meshes:
        parts = [p for p in o.name.split("_") if p and not p.isdigit()]
        if parts:
            return parts[0]
    return "角色"


def _bounds(meshes):
    """World-space bounding box of the given meshes -> (min, max, Vectors)."""
    lo = [float("inf")] * 3
    hi = [float("-inf")] * 3
    for ob in meshes:
        if ob.type != "MESH" or ob.data is None or len(ob.data.vertices) == 0:
            continue
        mat = ob.matrix_world
        n = len(ob.data.vertices)
        if _np is not None:
            try:
                co = _np.empty(n * 3, dtype=_np.float32)
                ob.data.vertices.foreach_get("co", co)
                co = co.reshape((-1, 3)).astype(_np.float64)
                m = _np.array(mat, dtype=_np.float64)
                w = co @ m[:3, :3].T + m[:3, 3]
                mn = w.min(axis=0)
                mx = w.max(axis=0)
                for i in range(3):
                    lo[i] = min(lo[i], float(mn[i]))
                    hi[i] = max(hi[i], float(mx[i]))
                continue
            except Exception:
                pass
        for v in ob.data.vertices:
            wv = mat @ v.co
            for i in range(3):
                if wv[i] < lo[i]:
                    lo[i] = wv[i]
                if wv[i] > hi[i]:
                    hi[i] = wv[i]
    if lo[0] == float("inf"):
        return Vector((0, 0, 0)), Vector((0, 0, 0)), Vector((0, 0, 0))
    vmin = Vector(lo)
    vmax = Vector(hi)
    return vmin, vmax, (vmin + vmax) * 0.5


# --------------------------------------------------------------------------- #
# import
# --------------------------------------------------------------------------- #
_MODEL_EXTS = (".pmx", ".fbx", ".glb", ".gltf")


def _find_model_file(model_dir):
    """Pick the primary model in ``model_dir`` (.pmx preferred; shallowest wins)."""
    if not model_dir:
        return None
    try:
        raw = bpy.path.abspath(str(model_dir)) if str(model_dir).startswith("//") else str(model_dir)
        path = os.path.abspath(os.path.expanduser(raw))
    except Exception:
        return None
    if os.path.isfile(path):
        return path if os.path.splitext(path)[1].lower() in _MODEL_EXTS else None
    if not os.path.isdir(path):
        return None
    cands = []
    for root, dirs, files in os.walk(path):
        rel = os.path.relpath(root, path)
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        dirs[:] = [d for d in dirs if not d.startswith(".") and d.lower() not in ("__pycache__", "spa")]
        if depth > 2:
            dirs[:] = []
            continue
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            if ext not in _MODEL_EXTS:
                continue
            stem = os.path.splitext(f)[0].lower()
            rank = 0 if ext == ".pmx" else 1
            penalty = 1 if any(k in stem for k in ("rig", "rigid", "scene", "stage", "prop", "effect", "sky", "ground")) else 0
            try:
                size = os.path.getsize(os.path.join(root, f))
            except Exception:
                size = 0
            cands.append((rank, depth, penalty, -size, os.path.join(root, f)))
    if not cands:
        return None
    cands.sort(key=lambda c: (c[0], c[1], c[2], c[3]))
    return cands[0][4]


def _mmd_tools_enabled():
    """True when an mmd_tools add-on is enabled for this session."""
    try:
        for key in bpy.context.preferences.addons.keys():
            if str(key).replace("\\", ".").endswith("mmd_tools"):
                return True
    except Exception:
        pass
    return False


def _mmd_import_op():
    """The live mmd_tools import operator, or None.

    ``hasattr(bpy.ops.mmd_tools, ...)`` is not enough: after a factory reset
    the operator module still answers attribute lookups while the operator is
    not registered, so resolve the RNA type as the definitive check.
    """
    for name in ("import_model", "import_pmx"):
        try:
            op = getattr(bpy.ops.mmd_tools, name, None)
            if op is not None and op.get_rna_type() is not None:
                return op
        except Exception:
            continue
    return None


def _ensure_mmd_tools():
    """Make sure mmd_tools' import operator is reachable (without touching it)."""
    if _mmd_import_op() is not None:
        return True
    if _mmd_tools_enabled():
        return False  # enabled but operator missing: nothing else we can do here
    for mod in ("bl_ext.blender_org.mmd_tools", "mmd_tools"):
        try:
            bpy.ops.preferences.addon_enable(module=mod)
        except Exception:
            continue
        if _mmd_import_op() is not None:
            return True
    return False


def import_character(context, settings):
    """Import the model found under ``settings.model_dir``.

    PMX is imported with mmd_tools and split per material (so each outfit part
    can be shaded / outlined independently); .fbx/.glb/.gltf use Blender's
    generic importers as a fallback.  Rigid bodies are hidden when
    ``settings.hide_props`` is on (they are recognised by name/material/parent
    so they can be re-hidden without the importer's cooperation).

    Returns the Armature object (or None for an armature-less generic import).
    """
    scene = context.scene
    model_dir = getattr(settings, "model_dir", "") or ""
    model_path = _find_model_file(model_dir)
    if model_path is None:
        raise RuntimeError("模型目录中未找到角色模型（支持 .pmx / .fbx / .glb / .gltf）：%s" % (model_dir or "<未设置>"))
    ext = os.path.splitext(model_path)[1].lower()
    before = set(bpy.data.objects)
    hide_props = bool(getattr(settings, "hide_props", True))

    if ext == ".pmx":
        if not _ensure_mmd_tools():
            raise RuntimeError("未检测到 mmd_tools 插件，请先在 Blender 中启用 MMD Tools（bl_ext.blender_org.mmd_tools）。")
        import_op = _mmd_import_op()
        if import_op is None:
            raise RuntimeError("当前 mmd_tools 缺少 import_model / import_pmx 导入接口。")
        try:
            import_op(filepath=str(model_path))
        except Exception as exc:
            raise RuntimeError("mmd_tools 导入 PMX 失败：%s" % exc) from exc
        new_objs = [o for o in bpy.data.objects if o not in before]
        arm = next((o for o in new_objs if o.type == "ARMATURE"), None)
        # Split a single multi-material PMX mesh into one object per material.
        try:
            pmx_meshes = [o for o in new_objs if o.type == "MESH" and not _is_rigid(o)]
            if len(pmx_meshes) == 1 and len(pmx_meshes[0].data.materials) > 1 and hasattr(bpy.ops.mmd_tools, "separate_by_materials"):
                _select_only(context, [pmx_meshes[0]])
                bpy.ops.mmd_tools.separate_by_materials()
                new_objs = [o for o in bpy.data.objects if o not in before]
        except Exception as exc:  # separation is a nicety; never fail the import
            print("[ZZZ Toon] separate_by_materials skipped:", exc)
    else:
        try:
            if ext == ".fbx":
                bpy.ops.import_scene.fbx(filepath=str(model_path))
            elif ext in (".glb", ".gltf"):
                bpy.ops.import_scene.gltf(filepath=str(model_path))
            else:
                raise RuntimeError("不支持的模型格式：%s" % ext)
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError("导入模型失败（%s）：%s" % (os.path.basename(model_path), exc)) from exc
        new_objs = [o for o in bpy.data.objects if o not in before]
        arm = next((o for o in new_objs if o.type == "ARMATURE"), None)

    if arm is None and ext == ".pmx":
        raise RuntimeError("导入 PMX '%s' 后未找到骨架对象。" % os.path.basename(model_path))

    # Hide rigid-body meshes / empties right away (they are never part of the look).
    hidden_rigid = 0
    if hide_props:
        for o in new_objs:
            if o.type in ("MESH", "EMPTY") and _is_rigid(o):
                if not getattr(o, "hide_render", False):
                    _set_hidden(o, True, "rigid")
                    hidden_rigid += 1

    if scene is not None:
        try:
            if arm is not None:
                scene[SCENE_LAST_ARM] = arm.name
            elif new_objs:
                scene[SCENE_LAST_ARM] = ""
        except Exception:
            pass
    if settings is not None:
        try:
            settings.armature = arm
        except Exception:
            pass
    # Keep the armature active/selected after import (mirrors the old workflow).
    if arm is not None:
        _select_only(context, [arm])
    else:
        meshes = [o for o in new_objs if o.type == "MESH" and not _is_rigid(o) and _is_visible(o)]
        if meshes:
            _select_only(context, meshes)
    print("[ZZZ Toon] imported %s -> %d new objects, armature=%s, hidden rigid=%d"
          % (os.path.basename(model_path), len(new_objs), arm.name if arm else None, hidden_rigid))
    return arm


# --------------------------------------------------------------------------- #
# analyze
# --------------------------------------------------------------------------- #
def analyze_character(context, settings=None):
    """Find the character rig + visible meshes and measure it.

    Returns a dict (or None when no character is found)::

        armature  Armature object or None
        meshes    list of visible character mesh objects (rigid bodies excluded)
        height    world-space height (m)
        min_z     lowest world z
        top_z     highest world z
        center    Vector, world-space bbox centre
        name      character name (prefix of the armature name)
        bbox_min / bbox_max  Vectors

    If an armature is found, ``settings.armature`` is updated to it so the pose
    and scene modules can pick it up.  No geometry, materials or visibility
    flags are touched here.
    """
    scene = context.scene if context is not None else None
    if scene is None:
        return None
    arm = _resolve_armature(context, settings)
    meshes = []
    if arm is not None:
        meshes = _bound_meshes(scene, arm, visible_only=True)
        if not meshes:
            arm = None
    if arm is None:
        meshes = _static_meshes(context)
        if not meshes:
            return None
    if arm is not None and settings is not None:
        try:
            if getattr(settings, "armature", None) != arm:
                settings.armature = arm
        except Exception:
            pass
    vmin, vmax, center = _bounds(meshes)
    height = max(0.0, vmax.z - vmin.z)
    return {
        "armature": arm,
        "meshes": meshes,
        "height": height,
        "min_z": vmin.z,
        "top_z": vmax.z,
        "center": center,
        "bbox_min": vmin,
        "bbox_max": vmax,
        "name": _character_name(arm, meshes),
    }


# --------------------------------------------------------------------------- #
# texture / alpha inspection
# --------------------------------------------------------------------------- #
def _image_available(img):
    if img is None:
        return False
    try:
        if img.packed_file is not None:
            return True
    except Exception:
        pass
    try:
        if img.source in ("GENERATED", "VIEWER"):
            return True
        fp = bpy.path.abspath(img.filepath) if img.filepath else ""
        if fp and os.path.exists(fp):
            return True
        if img.has_data:
            return True
    except Exception:
        pass
    return False


def _find_base_image(src_mat):
    """Extract the *base colour* image from an imported material's node tree.

    mmd_tools stores the base texture in the ``mmd_base_tex`` image node; those
    nodes are the ground truth and are preferred.  For generic (FBX/GLB)
    materials we take the image feeding Base Color of the Principled BSDF.
    Toon/sphere lookup images are ignored even if no base node exists.
    """
    if src_mat is None:
        return None
    tree = getattr(src_mat, "node_tree", None)
    if tree is None:
        return None
    # 1) mmd_tools explicit base texture node
    try:
        node = tree.nodes.get("mmd_base_tex")
        if node is not None and node.type == "TEX_IMAGE" and node.image is not None:
            if _image_available(node.image):
                return node.image
    except Exception:
        pass
    # 2) node named / labelled like a base texture
    for node in tree.nodes:
        if node.type != "TEX_IMAGE" or node.image is None:
            continue
        tag = (node.name + " " + node.label).lower()
        if any(k in tag for k in ("toon", "sphere", "spa", "sphere", "高光", "lookup")):
            continue
        if "base" in tag or "diffuse" in tag or "albedo" in tag or "色" in tag:
            if _image_available(node.image):
                return node.image
    # 3) image linked into a Principled Base Color (generic FBX/GLB materials)
    for node in tree.nodes:
        if node.type != "BSDF_PRINCIPLED":
            continue
        sock = node.inputs.get("Base Color")
        if sock is None:
            continue
        seen = set()
        stack = [l.from_node for l in sock.links]
        while stack and len(seen) < 40:
            n = stack.pop()
            if n is None or n in seen:
                continue
            seen.add(n)
            if n.type == "TEX_IMAGE" and n.image is not None:
                tag = (n.name + " " + n.label).lower()
                if any(k in tag for k in ("toon", "sphere", "spa", "lookup")):
                    continue
                if _image_available(n.image):
                    return n.image
            for inp in n.inputs:
                for l in inp.links:
                    stack.append(l.from_node)
    # 4) any remaining image node that is not a toon/sphere lookup
    for node in tree.nodes:
        if node.type != "TEX_IMAGE" or node.image is None:
            continue
        tag = (node.name + " " + node.label).lower()
        if any(k in tag for k in ("toon", "sphere", "spa", "lookup")):
            continue
        if _image_available(node.image):
            return node.image
    return None


def _image_stats(img):
    """Alpha / colour statistics of an image (cached per image)."""
    key = None
    if img is not None:
        try:
            key = (img.name, img.filepath, tuple(img.size))
        except Exception:
            key = (img.name,)
    if key is not None and key in _IMAGE_STATS:
        return _IMAGE_STATS[key]
    stats = {"mode": "opaque", "mean": (0.8, 0.8, 0.8), "alpha": False}
    if img is not None:
        try:
            w, h = img.size
            if w > 0 and h > 0:
                if _np is not None:
                    arr = _np.empty(w * h * 4, dtype=_np.float32)
                    img.pixels.foreach_get(arr)
                    arr = arr.reshape((-1, 4))
                    a = arr[:, 3]
                    f_zero = float((a < 0.02).mean())
                    f_soft = float(((a >= 0.02) & (a <= 0.98)).mean())
                    max_a = float(a.max())
                    if f_zero + f_soft < 0.004 and max_a >= 0.9:
                        mode = "opaque"
                    elif max_a < 0.9 or f_soft > 0.35 or f_zero > 0.5:
                        # Mostly-transparent sheets drawn over other meshes (e.g. the
                        # skin overlay in Aili's PMX, 93% transparent) must use alpha
                        # blending: EEVEE's dithered/cutout path lets their transparent
                        # texels paint over the opaque hand beneath and shows up as a
                        # black "glove".
                        mode = "blend"
                    else:
                        mode = "cutout"
                    vis = arr[a > 0.5]
                    if len(vis) == 0:
                        vis = arr
                    mean = vis[:, :3].mean(axis=0)
                    stats = {
                        "mode": mode,
                        "mean": (float(mean[0]), float(mean[1]), float(mean[2])),
                        "alpha": bool(max_a < 0.98 or f_zero > 0.004 or f_soft > 0.001),
                        "f_zero": f_zero, "f_soft": f_soft, "max_a": max_a,
                    }
                else:
                    # no numpy: fall back to depth / alpha mode only
                    depth = int(getattr(img, "depth", 24) or 24)
                    am = str(getattr(img, "alpha_mode", "NONE") or "NONE").upper()
                    if depth == 32 and am not in ("NONE", "CHANNEL_PACKED"):
                        stats = {"mode": "cutout", "mean": stats["mean"], "alpha": True}
                    else:
                        stats = {"mode": "opaque", "mean": stats["mean"], "alpha": False}
        except Exception as exc:
            print("[ZZZ Toon] image stats failed for %s: %s" % (getattr(img, "name", "?"), exc))
    if key is not None:
        _IMAGE_STATS[key] = stats
    return stats


def _alpha_mode_for(image, src_mat, category, overlay):
    """opaque / cutout / blend decision for a toon material."""
    if overlay:
        return "blend"
    if image is None:
        return "opaque"
    stats = _image_stats(image)
    mode = stats.get("mode", "opaque")
    if mode == "opaque":
        low = ((src_mat.name if src_mat is not None else "") + " " + image.name).lower()
        if any(k in low for k in _TRANSPARENT_KEYS):
            mode = "blend"
    return mode


# --------------------------------------------------------------------------- #
# node building helpers
# --------------------------------------------------------------------------- #
def _set_ramp(ramp_node, stops, interpolation="CONSTANT"):
    """Fill a ColorRamp: stops = [(pos, (r,g,b)), ...] ascending."""
    cr = ramp_node.color_ramp
    cr.interpolation = interpolation
    while len(cr.elements) > 1:
        cr.elements.remove(cr.elements[-1])
    first_pos, first_col = stops[0]
    cr.elements[0].position = float(first_pos)
    cr.elements[0].color = (float(first_col[0]), float(first_col[1]), float(first_col[2]), 1.0)
    for pos, col in stops[1:]:
        el = cr.elements.new(float(pos))
        el.color = (float(col[0]), float(col[1]), float(col[2]), 1.0)


def _gray(v):
    return (v, v, v)


def _tint_rgb(rgb, strength):
    """Apply ``shadow_strength`` to a shadow/lit tint (1.0 = neutral white)."""
    s = max(0.0, float(strength))
    return tuple(_clamp01(1.0 - (1.0 - v) * s) for v in rgb)


def _style_effective(style, shadow_strength):
    """Resolve a style's ramp stops to concrete colours for this apply call."""
    eff = dict(style)
    lo = _tint_rgb(style["shadow"], shadow_strength)
    lit = style["lit"]
    mid = _tint_rgb(style["mid"], shadow_strength) if style.get("mid") is not None else None
    eff["_lo"] = lo
    eff["_mid"] = mid
    eff["_lit"] = lit
    return eff


def _fallback_linear(category):
    return _lin(_FALLBACK_SRGB.get(category, _FALLBACK_SRGB["cloth"]))


def _new_node(nodes, kind, name, x, y):
    n = nodes.new(kind)
    n.location = (x, y)
    try:
        n.name = name
        n.label = name
    except Exception:
        pass
    return n


def _out(node, *names):
    """First available output socket by name (robust against socket renames)."""
    for n in names:
        try:
            sock = node.outputs.get(n)
        except Exception:
            sock = None
        if sock is not None:
            return sock
    return None


def _build_toon_tree(mat, src_mat, category, overlay, image, alpha_mode,
                     *, shadow_strength=1.0, rim_strength=1.0, hair_highlight=1.0):
    """(Re)build the complete node tree of a toon material in place."""
    style = _style_effective(_STYLES.get(category, _STYLES["cloth"]), shadow_strength)
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()

    out = _new_node(nodes, "ShaderNodeOutputMaterial", "ZZZ_Output", 1280, 0)

    # ---- base colour -------------------------------------------------------
    use_image = image is not None and _image_available(image)
    if use_image:
        tex = _new_node(nodes, "ShaderNodeTexImage", "ZZZ_BaseTex", -1120, 160)
        tex.image = image
        try:
            tex.interpolation = "Linear"
            tex.extension = "REPEAT"
        except Exception:
            pass
        base_col = tex.outputs["Color"]
        alpha_out = tex.outputs["Alpha"]
    else:
        rgb = _new_node(nodes, "ShaderNodeRGB", "ZZZ_FallbackColor", -1120, 160)
        fb = _fallback_linear(category)
        rgb.outputs[0].default_value = (fb[0], fb[1], fb[2], 1.0)
        base_col = rgb.outputs[0]
        alpha_out = None

    hs = _new_node(nodes, "ShaderNodeHueSaturation", "ZZZ_Saturation", -880, 160)
    links.new(base_col, hs.inputs["Color"])
    hs.inputs["Hue"].default_value = 0.5
    hs.inputs["Saturation"].default_value = float(style["sat"]) if not overlay else 1.08
    hs.inputs["Value"].default_value = float(style["val"]) if not overlay else 1.45
    hs.inputs["Fac"].default_value = 1.0
    base = hs.outputs["Color"]

    cur = base  # the socket that will be plugged into the final Emission
    lit = None
    tone = None

    if not overlay:
        # ---- 1. scene-light luminance: Diffuse(white) -> Shader to RGB ------
        # tone = luminance received by the real surface normal, normalised by
        # the luminance a camera-facing surface would receive.  This keeps the
        # cel bands in the same place whether the scene uses key-only lighting
        # or key + fill + rim, so the character stays readable in every preset.
        diff = _new_node(nodes, "ShaderNodeBsdfDiffuse", "ZZZ_LightProbe", -1360, -300)
        diff.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        diff.inputs["Roughness"].default_value = 0.0
        s2r = _new_node(nodes, "ShaderNodeShaderToRGB", "ZZZ_ShaderToRGB", -1160, -300)
        links.new(diff.outputs[0], s2r.inputs["Shader"])
        bw = _new_node(nodes, "ShaderNodeRGBToBW", "ZZZ_Luminance", -980, -300)
        links.new(s2r.outputs["Color"], bw.inputs["Color"])

        geo = _new_node(nodes, "ShaderNodeNewGeometry", "ZZZ_Geometry", -1560, -620)
        cam_diff = _new_node(nodes, "ShaderNodeBsdfDiffuse", "ZZZ_CamLightProbe", -1360, -620)
        cam_diff.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        cam_diff.inputs["Roughness"].default_value = 0.0
        incoming = _out(geo, "Incoming", "View Direction")
        if incoming is not None:
            links.new(incoming, cam_diff.inputs["Normal"])
        cam_s2r = _new_node(nodes, "ShaderNodeShaderToRGB", "ZZZ_CamShaderToRGB", -1160, -620)
        links.new(cam_diff.outputs[0], cam_s2r.inputs["Shader"])
        cam_bw = _new_node(nodes, "ShaderNodeRGBToBW", "ZZZ_CamLuminance", -980, -620)
        links.new(cam_s2r.outputs["Color"], cam_bw.inputs["Color"])
        cam_floor = _new_node(nodes, "ShaderNodeMath", "ZZZ_CamFloor", -800, -620)
        cam_floor.operation = "MAXIMUM"
        links.new(cam_bw.outputs["Val"], cam_floor.inputs[0])
        cam_floor.inputs[1].default_value = 0.35
        gain = _new_node(nodes, "ShaderNodeMath", "ZZZ_ToneGain", -620, -620)
        gain.operation = "DIVIDE"
        gain.inputs[0].default_value = 0.85
        links.new(cam_floor.outputs[0], gain.inputs[1])
        norm = _new_node(nodes, "ShaderNodeMath", "ZZZ_NormalisedTone", -800, -300)
        norm.operation = "MULTIPLY"
        norm.use_clamp = True
        links.new(bw.outputs["Val"], norm.inputs[0])
        links.new(gain.outputs[0], norm.inputs[1])
        tone = norm.outputs[0]
        if abs(style["bias"]) > 1e-6:
            addb = _new_node(nodes, "ShaderNodeMath", "ZZZ_ToneBias", -580, -300)
            addb.operation = "ADD"
            addb.use_clamp = True
            links.new(tone, addb.inputs[0])
            addb.inputs[1].default_value = float(style["bias"])
            tone = addb.outputs[0]

        # ---- 2. tint bands ---------------------------------------------------
        tint_ramp = _new_node(nodes, "ShaderNodeValToRGB", "ZZZ_LightTint", -380, -160)
        tint_stops = []
        for pos, kind in style["stops"]:
            if kind == "shadow":
                tint_stops.append((pos, style["_lo"]))
            elif kind == "mid" and style["_mid"] is not None:
                tint_stops.append((pos, style["_mid"]))
            else:
                tint_stops.append((pos, style["_lit"]))
        _set_ramp(tint_ramp, tint_stops, style["ramp"])
        links.new(tone, tint_ramp.inputs["Fac"])

        lit_ramp = _new_node(nodes, "ShaderNodeValToRGB", "ZZZ_LitMask", -380, -460)
        lit_stops = []
        for pos, v in style["mask_stops"]:
            lit_stops.append((pos, _gray(float(v))))
        _set_ramp(lit_ramp, lit_stops, style["ramp"])
        links.new(tone, lit_ramp.inputs["Fac"])
        lit = lit_ramp.outputs["Color"]

        # base * tint
        mul = _new_node(nodes, "ShaderNodeMixRGB", "ZZZ_BaseTimesTint", -100, 40)
        mul.blend_type = "MULTIPLY"
        mul.inputs["Fac"].default_value = 1.0
        links.new(base, mul.inputs["Color1"])
        links.new(tint_ramp.outputs["Color"], mul.inputs["Color2"])
        cur = mul.outputs["Color"]

        # ---- 3. rim (view facing * band mask, cool on the shadow side) -------
        if style["rim"] > 0.0 and rim_strength > 0.0:
            lw = _new_node(nodes, "ShaderNodeLayerWeight", "ZZZ_RimFresnel", -380, -760)
            lw.inputs["Blend"].default_value = 0.35
            rim_ramp = _new_node(nodes, "ShaderNodeValToRGB", "ZZZ_RimFalloff", -160, -760)
            _set_ramp(rim_ramp, [(0.0, _gray(0.0)), (0.60, _gray(0.0)), (0.78, _gray(1.0))], "EASE")
            links.new(lw.outputs["Facing"], rim_ramp.inputs["Fac"])
            rim_amt = _new_node(nodes, "ShaderNodeMath", "ZZZ_RimAmount", 80, -760)
            rim_amt.operation = "MULTIPLY"
            rim_amt.use_clamp = False
            links.new(rim_ramp.outputs["Color"], rim_amt.inputs[0])
            rim_amt.inputs[1].default_value = float(style["rim"]) * float(rim_strength) * 0.62
            rim_col = _new_node(nodes, "ShaderNodeMixRGB", "ZZZ_RimColor", 80, -560)
            rim_col.blend_type = "MIX"
            links.new(lit, rim_col.inputs["Fac"])
            rim_col.inputs["Color1"].default_value = (*style["rim_cool"], 1.0)
            rim_col.inputs["Color2"].default_value = (*style["rim_warm"], 1.0)
            add_rim = _new_node(nodes, "ShaderNodeMixRGB", "ZZZ_AddRim", 320, -260)
            add_rim.blend_type = "ADD"
            links.new(cur, add_rim.inputs["Color1"])
            links.new(rim_col.outputs["Color"], add_rim.inputs["Color2"])
            links.new(rim_amt.outputs[0], add_rim.inputs["Fac"])
            cur = add_rim.outputs["Color"]

        # ---- 4. hair "angel ring" (restrained) --------------------------------
        if category == "hair" and style.get("ring", 0.0) > 0.0 and hair_highlight > 0.0:
            tc = _new_node(nodes, "ShaderNodeTexCoord", "ZZZ_RingCoord", -560, -1080)
            dot = _new_node(nodes, "ShaderNodeVectorMath", "ZZZ_RingDot", -360, -1040)
            dot.operation = "DOT_PRODUCT"
            links.new(tc.outputs["Normal"], dot.inputs[0])
            dot.inputs[1].default_value = (0.0, -0.35, 0.94)
            # break the ring up a little with object-space noise (strand-ish)
            noise = _new_node(nodes, "ShaderNodeTexNoise", "ZZZ_RingNoise", -560, -1260)
            noise.noise_dimensions = "3D"
            links.new(tc.outputs["Object"], noise.inputs["Vector"])
            noise.inputs["Scale"].default_value = 17.0
            noise.inputs["Detail"].default_value = 2.0
            noise.inputs["Roughness"].default_value = 0.55
            nsub = _new_node(nodes, "ShaderNodeMath", "ZZZ_RingNoiseOffset", -360, -1260)
            nsub.operation = "MULTIPLY_ADD"
            links.new(noise.outputs["Fac"], nsub.inputs[0])
            nsub.inputs[1].default_value = 0.30
            nsub.inputs[2].default_value = -0.15
            dsum = _new_node(nodes, "ShaderNodeMath", "ZZZ_RingShift", -180, -1080)
            dsum.operation = "ADD"
            links.new(dot.outputs["Value"], dsum.inputs[0])
            links.new(nsub.outputs[0], dsum.inputs[1])
            ring_ramp = _new_node(nodes, "ShaderNodeValToRGB", "ZZZ_RingBand", 0, -1080)
            _set_ramp(ring_ramp, [(0.0, _gray(0.0)), (0.64, _gray(0.0)), (0.71, _gray(1.0)),
                                  (0.80, _gray(1.0)), (0.89, _gray(0.0))], "EASE")
            links.new(dsum.outputs[0], ring_ramp.inputs["Fac"])
            lit_gate = _new_node(nodes, "ShaderNodeMath", "ZZZ_RingLitGate", 200, -1080)
            lit_gate.operation = "MULTIPLY_ADD"
            lit_gate.use_clamp = True
            links.new(lit, lit_gate.inputs[0])
            lit_gate.inputs[1].default_value = 0.75
            lit_gate.inputs[2].default_value = 0.25
            ring_amt = _new_node(nodes, "ShaderNodeMath", "ZZZ_RingAmount", 380, -1080)
            ring_amt.operation = "MULTIPLY"
            links.new(ring_ramp.outputs["Color"], ring_amt.inputs[0])
            links.new(lit_gate.outputs[0], ring_amt.inputs[1])
            ring_amt2 = _new_node(nodes, "ShaderNodeMath", "ZZZ_RingStrength", 560, -1080)
            ring_amt2.operation = "MULTIPLY"
            links.new(ring_amt.outputs[0], ring_amt2.inputs[0])
            ring_amt2.inputs[1].default_value = 0.46 * float(hair_highlight)
            ring_col = _new_node(nodes, "ShaderNodeMixRGB", "ZZZ_RingColor", 380, -880)
            ring_col.blend_type = "MIX"
            ring_col.inputs["Fac"].default_value = 0.46
            links.new(base, ring_col.inputs["Color1"])
            ring_col.inputs["Color2"].default_value = (1.0, 0.96, 0.91, 1.0)
            add_ring = _new_node(nodes, "ShaderNodeMixRGB", "ZZZ_AddRing", 760, -700)
            add_ring.blend_type = "ADD"
            links.new(cur, add_ring.inputs["Color1"])
            links.new(ring_col.outputs["Color"], add_ring.inputs["Color2"])
            links.new(ring_amt2.outputs[0], add_ring.inputs["Fac"])
            cur = add_ring.outputs["Color"]

    # ---- final emission (unlit output: everything is already graded) --------
    em = _new_node(nodes, "ShaderNodeEmission", "ZZZ_Emission", 980, 80)
    em.inputs["Strength"].default_value = 1.0
    links.new(cur, em.inputs["Color"])

    if alpha_mode != "opaque" and alpha_out is not None:
        transp = _new_node(nodes, "ShaderNodeBsdfTransparent", "ZZZ_Transparent", 980, -160)
        mixs = _new_node(nodes, "ShaderNodeMixShader", "ZZZ_AlphaMix", 1120, -40)
        links.new(alpha_out, mixs.inputs[0])
        links.new(transp.outputs[0], mixs.inputs[1])
        links.new(em.outputs[0], mixs.inputs[2])
        links.new(mixs.outputs[0], out.inputs["Surface"])
    else:
        links.new(em.outputs[0], out.inputs["Surface"])

    # ---- material-level render settings -------------------------------------
    try:
        if alpha_mode == "blend":
            mat.surface_render_method = "BLENDED"
        else:
            mat.surface_render_method = "DITHERED"
    except Exception:
        pass
    for attr, val in (
        ("alpha_threshold", 0.5),
        ("use_transparent_shadow", alpha_mode != "opaque" and not overlay),
        ("use_backface_culling", False),
        ("use_backface_culling_shadow", False),
        ("use_transparency_overlap", alpha_mode != "blend"),
        ("use_nodes", True),
    ):
        if hasattr(mat, attr):
            try:
                setattr(mat, attr, val)
            except Exception:
                pass
    # viewport colour (solid mode / material preview fallback)
    if use_image:
        mean = _image_stats(image).get("mean", (0.8, 0.8, 0.8))
        mat.diffuse_color = (_srgb_to_linear(mean[0]), _srgb_to_linear(mean[1]), _srgb_to_linear(mean[2]), 1.0)
    else:
        fb = _fallback_linear(category)
        mat.diffuse_color = (fb[0], fb[1], fb[2], 1.0)
    try:
        mat["zzz_category"] = category
        mat["zzz_overlay"] = bool(overlay)
        mat["zzz_alpha_mode"] = alpha_mode
        mat["zzz_orig"] = src_mat.name if src_mat is not None else ""
    except Exception:
        pass


def _get_or_create_toon_material(src_mat):
    """Material ``ZZZ_<source>`` — reused/rebuilt on every apply (idempotent)."""
    base = TOON_PREFIX + (src_mat.name if src_mat is not None else "Default")
    base = base[:60]
    mat = bpy.data.materials.get(base)
    if mat is not None and mat.get(PROP_ROLE) != "toon":
        mat = None
    if mat is None:
        mat = bpy.data.materials.new(base)      # auto-suffixes on real collisions
        mat.use_nodes = True
        mat[PROP_ROLE] = "toon"
    mat.use_nodes = True
    return mat


def _build_outline_material(mat, kind, srgb, *, cull=True, image=None):
    """Build the inverted-hull outline material.

    When ``image`` is given (only for base materials with alpha cutout/blend), the
    outline samples that same image's alpha and turns transparent wherever the base
    material is transparent.  Without this, transparent skin overlays such as
    017_肌 (hands/arms) would get an opaque outline shell covering the hand — the
    "black glove" artefact — instead of letting the pink fingers on 012_体 show.
    """
    lin = _lin(srgb)
    nt = mat.node_tree
    nt.nodes.clear()
    out = _new_node(nt.nodes, "ShaderNodeOutputMaterial", "ZZZ_OutlineOutput", 300, 0)
    em = _new_node(nt.nodes, "ShaderNodeEmission", "ZZZ_OutlineColor", 40, 0)
    em.inputs["Color"].default_value = (lin[0], lin[1], lin[2], 1.0)
    em.inputs["Strength"].default_value = 1.0
    if image is not None:
        tex = _new_node(nt.nodes, "ShaderNodeTexImage", "ZZZ_OutlineAlphaTex", -420, 0)
        tex.image = image
        try:
            tex.interpolation = "Linear"
            tex.extension = "REPEAT"
        except Exception:
            pass
        tr = _new_node(nt.nodes, "ShaderNodeBsdfTransparent", "ZZZ_OutlineTransparent", 40, -160)
        mixs = _new_node(nt.nodes, "ShaderNodeMixShader", "ZZZ_OutlineAlphaMix", 160, 0)
        nt.links.new(tex.outputs["Alpha"], mixs.inputs[0])
        nt.links.new(tr.outputs[0], mixs.inputs[1])
        nt.links.new(em.outputs[0], mixs.inputs[2])
        nt.links.new(mixs.outputs[0], out.inputs["Surface"])
    else:
        nt.links.new(em.outputs[0], out.inputs["Surface"])
    mat.use_nodes = True
    for attr, val in (
        ("use_backface_culling", bool(cull)),
        ("use_backface_culling_shadow", True),
        ("use_transparent_shadow", False),
        ("surface_render_method", "DITHERED"),
        ("alpha_threshold", 0.5),
    ):
        if hasattr(mat, attr):
            try:
                setattr(mat, attr, val)
            except Exception:
                pass
    mat.diffuse_color = (lin[0], lin[1], lin[2], 1.0)
    try:
        mat["zzz_outline_kind"] = kind
    except Exception:
        pass


def _outline_srgb(kind, src_mat, image):
    """Outline colour: hair follows the hair texture hue (darker), others fixed."""
    if kind == "hair":
        mean = _image_stats(image).get("mean", (0.78, 0.62, 0.66)) if image is not None else (0.78, 0.62, 0.66)
        lum = 0.2126 * mean[0] + 0.7152 * mean[1] + 0.0722 * mean[2]
        # pull toward the texture's dominant hue, then darken to a deep tone
        c = []
        for v in mean:
            sat = lum + (v - lum) * 1.65
            c.append(_clamp01(max(0.0, min(1.0, sat)) * 0.36))
        # keep hair outlines readable: minimum darkness, not too pale
        c = [min(v, 0.40) for v in c]
        if max(c) < 0.10:
            c = [0.16, 0.10, 0.13]
        return tuple(c)
    return _OUTLINE_SRGB.get(kind) or _OUTLINE_SRGB["default"]


def _get_or_create_outline_material(kind, src_mat, image, alpha_mode="opaque"):
    src_name = (src_mat.name if src_mat is not None else "default")
    clip = bool(image is not None and alpha_mode != "opaque")
    if clip:
        # Alpha-clipped outlines need the same texture as the base material, so
        # they cannot be shared between different source materials of one kind.
        name = OUTLINE_PREFIX + kind + "_a_" + src_name
        name = name[:60]
    else:
        name = OUTLINE_PREFIX + kind
        if kind == "hair":
            name = OUTLINE_PREFIX + "hair_" + src_name
            name = name[:60]
    mat = bpy.data.materials.get(name)
    if mat is not None and mat.get(PROP_ROLE) != "outline":
        mat = None
    if mat is None:
        mat = bpy.data.materials.new(name)
        mat[PROP_ROLE] = "outline"
    _build_outline_material(
        mat, kind, _outline_srgb(kind, src_mat, image),
        image=(image if clip else None),
    )
    return mat


def _get_none_outline_material():
    """Fully transparent stand-in so Solidify material offsets stay aligned."""
    name = OUTLINE_PREFIX + "none"
    mat = bpy.data.materials.get(name)
    if mat is not None and mat.get(PROP_ROLE) != "outline_none":
        mat = None
    if mat is None:
        mat = bpy.data.materials.new(name)
        mat[PROP_ROLE] = "outline_none"
    if mat.node_tree is None:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = _new_node(nt.nodes, "ShaderNodeOutputMaterial", "ZZZ_NoneOutput", 200, 0)
    tr = _new_node(nt.nodes, "ShaderNodeBsdfTransparent", "ZZZ_NoneTransparent", 0, 0)
    nt.links.new(tr.outputs[0], out.inputs["Surface"])
    for attr, val in (("use_backface_culling", False), ("use_transparent_shadow", True),
                      ("surface_render_method", "DITHERED"), ("use_nodes", True)):
        if hasattr(mat, attr):
            try:
                setattr(mat, attr, val)
            except Exception:
                pass
    return mat


# --------------------------------------------------------------------------- #
# per-object material / outline application
# --------------------------------------------------------------------------- #
def _source_material_names(ob):
    """Original (pre-toon) material names for each slot of ``ob``."""
    stored = ob.get(PROP_ORIG)
    if stored is not None:
        try:
            return [str(n) for n in stored]
        except Exception:
            pass
    names = []
    try:
        for m in ob.data.materials:
            if m is None:
                names.append("")
                continue
            role = m.get(PROP_ROLE)
            if role in ("toon", "outline", "outline_none"):
                names.append(str(m.get("zzz_orig", "")) if role == "toon" else "")
                continue
            names.append(m.name)
    except Exception:
        pass
    return names


def _apply_mesh(ob, *, shadow_strength, rim_strength, hair_highlight, outline_strength, base_thickness, scale_comp):
    """Rebuild toon materials + outline for one mesh object.  Returns an info dict."""
    if ob.type != "MESH" or ob.data is None:
        return None
    mesh = ob.data
    if mesh.users > 1:  # never modify shared mesh data in place
        ob.data = mesh = mesh.copy()

    src_names = _source_material_names(ob)
    if not src_names:
        return None
    try:
        ob[PROP_ORIG] = src_names
    except Exception:
        pass
    src_mats = [bpy.data.materials.get(n) if n else None for n in src_names]
    # A repeated apply on a reopened .blend needs the original MMD materials to
    # rebuild the toon trees; mark them as fake users so they are never purged.
    for sm in src_mats:
        if sm is not None:
            try:
                sm.use_fake_user = True
            except Exception:
                pass
    if (src_names and any(src_names) and all(sm is None for sm in src_mats)
            and any(sl.material is not None and sl.material.get(PROP_ROLE) in ("toon", "outline", "outline_none")
                    for sl in ob.material_slots)):
        # Original materials were removed (e.g. from an older project): keep the
        # existing ZZZ toon materials instead of overwriting them with fallback.
        return {"name": ob.name, "materials": [], "outline": False, "thickness": 0.0, "skipped": True}

    info = {"name": ob.name, "materials": [], "outline": False, "thickness": 0.0}
    toon_mats = []
    outline_mats = []
    need_outline = False
    thickness = 0.0
    for sm in src_mats:
        category, overlay = _material_category(sm, ob.name)
        image = _find_base_image(sm)
        alpha_mode = _alpha_mode_for(image, sm, category, overlay)
        tmat = _get_or_create_toon_material(sm)
        _build_toon_tree(tmat, sm, category, overlay, image, alpha_mode,
                         shadow_strength=shadow_strength, rim_strength=rim_strength,
                         hair_highlight=hair_highlight)
        toon_mats.append(tmat)

        style = _STYLES.get(category, _STYLES["cloth"])
        kind = None if overlay else style.get("outline")
        if outline_strength > 0.0 and kind:
            need_outline = True
            outline_mats.append(_get_or_create_outline_material(kind, sm, image, alpha_mode=alpha_mode))
            thickness = max(thickness, base_thickness * float(style["thickness"]) * float(outline_strength))
        else:
            outline_mats.append(None)
        info["materials"].append({
            "source": sm.name if sm is not None else "",
            "toon": tmat.name,
            "category": "overlay" if overlay else category,
            "overlay": bool(overlay),
            "alpha": alpha_mode,
            "texture": image.name if image is not None else "",
            "outline": kind if (outline_strength > 0.0 and kind) else "",
        })

    # material slot layout: [toon_0..n-1] (+ [outline_0..n-1] when outlining)
    new_slots = list(toon_mats)
    if need_outline:
        for om in outline_mats:
            new_slots.append(om if om is not None else _get_none_outline_material())
        info["outline"] = True
        info["thickness"] = thickness
    mesh.materials.clear()
    for m in new_slots:
        mesh.materials.append(m)

    # (re)create the inverted-hull Solidify modifier, always after the armature
    for mod in list(ob.modifiers):
        if _is_outline_mod(mod):
            ob.modifiers.remove(mod)
    if need_outline:
        mod = ob.modifiers.new(SOLIDIFY_NAME, "SOLIDIFY")
        try:
            mod.use_flip_normals = True
            mod.offset = 1.0
            mod.use_rim = False
            mod.use_rim_only = False
            mod.use_even_offset = False
            mod.use_quality_normals = False
            mod.nonmanifold_thickness_mode = "CONSTRAINTS"
            mod.thickness_clamp = 0.0
            mod.material_offset = len(toon_mats)
            mod.thickness = max(1e-5, thickness / max(1e-4, abs(scale_comp)))
            mod.show_viewport = True
            mod.show_render = True
        except Exception as exc:
            print("[ZZZ Toon] solidify setup issue on %s: %s" % (ob.name, exc))
    return info


# --------------------------------------------------------------------------- #
# visibility of props
# --------------------------------------------------------------------------- #
def _apply_visibility(scene, arm, work, hide_props):
    """Hide/show rigid bodies and the highlight overlay shell.  Returns counts."""
    hidden_rigid = 0
    hidden_overlay = 0
    overlay_set = set(o.name for o in work if _is_overlay_mesh(o))
    # 1) restore everything *we* hid so a hide_props switch is reversible
    for o in list(scene.objects):
        try:
            reason = o.get(PROP_HIDDEN)
        except Exception:
            reason = None
        if not reason:
            continue
        if reason == "overlay" and o.name not in overlay_set:
            continue  # not ours to manage any more
        _set_hidden(o, False, None)
    if not hide_props:
        return hidden_rigid, hidden_overlay
    # 2) rigid bodies of this character
    root = None
    if arm is not None:
        anc = _ancestors(arm)
        root = anc[-1] if anc else arm
    for o in scene.objects:
        if o.type not in ("MESH", "EMPTY"):
            continue
        if not _is_rigid(o):
            continue
        if root is not None and o is not root:
            ancestors = _ancestors(o)
            if o is not root and root not in ancestors and o.parent is not root.parent:
                # rigid bodies live under the character root (or next to the armature)
                if not (root in ancestors or (o.parent is not None and o.parent.parent is root)):
                    continue
        _set_hidden(o, True, "rigid")
        hidden_rigid += 1
    # 3) highlight overlay shell(s)
    for o in work:
        if _is_overlay_mesh(o):
            _set_hidden(o, True, "overlay")
            hidden_overlay += 1
    return hidden_rigid, hidden_overlay


# --------------------------------------------------------------------------- #
# apply
# --------------------------------------------------------------------------- #
def apply_character(context, settings):
    """Rebuild all toon materials + outlines and hide props (idempotent).

    Returns the analyze() dict extended with::

        all_meshes     every character mesh we processed (incl. hidden overlay)
        materials      per-mesh material report
        outline_count  number of meshes that received an outline
        hidden_rigid / hidden_overlay
        report         human readable one-liner for the status bar
        settings       the values used

    Returns None when no character could be found.
    """
    scene = context.scene if context is not None else None
    if scene is None:
        return None
    info = analyze_character(context, settings)
    if info is None:
        return None
    arm = info.get("armature")

    # all character meshes, including a hidden highlight-overlay shell
    if arm is not None:
        all_meshes = _bound_meshes(scene, arm, visible_only=False)
    else:
        all_meshes = list(info["meshes"])
    work = []
    for o in all_meshes:
        if _is_overlay_mesh(o) or o in info["meshes"]:
            work.append(o)
    if not work:
        work = list(info["meshes"])

    outline_strength = float(getattr(settings, "outline_strength", 1.0) or 0.0)
    shadow_strength = float(getattr(settings, "shadow_strength", 1.0) or 0.0)
    rim_strength = float(getattr(settings, "rim_strength", 1.0) or 0.0)
    hair_highlight = float(getattr(settings, "hair_highlight", 1.0) or 0.0)
    hide_props = bool(getattr(settings, "hide_props", True))
    height = float(info.get("height", 1.6) or 1.6)
    base_thickness = OUTLINE_BASE * max(0.3, height)

    reports = []
    outline_count = 0
    for ob in work:
        try:
            sc = ob.matrix_world.to_scale()
            scale_comp = (abs(sc.x) + abs(sc.y) + abs(sc.z)) / 3.0
        except Exception:
            scale_comp = 1.0
        r = _apply_mesh(ob, shadow_strength=shadow_strength, rim_strength=rim_strength,
                        hair_highlight=hair_highlight, outline_strength=outline_strength,
                        base_thickness=base_thickness, scale_comp=scale_comp)
        if r is not None:
            reports.append(r)
            if r.get("outline"):
                outline_count += 1

    # visibility: rigid bodies + highlight overlay shell
    hidden_rigid, hidden_overlay = _apply_visibility(scene, arm, work, hide_props)

    # deterministic post-hide measurements
    visible = [o for o in work if _is_visible(o) and not _is_rigid(o)]
    if not visible:
        visible = list(work)
    vmin, vmax, center = _bounds(visible)
    height_now = max(0.0, vmax.z - vmin.z)

    result = dict(info)
    result.update({
        "armature": arm,
        "meshes": visible,
        "all_meshes": work,
        "height": height_now,
        "min_z": vmin.z,
        "top_z": vmax.z,
        "center": center,
        "bbox_min": vmin,
        "bbox_max": vmax,
        "materials": reports,
        "outline_count": outline_count,
        "hidden_rigid": hidden_rigid,
        "hidden_overlay": hidden_overlay,
        "settings": {
            "outline_strength": outline_strength,
            "shadow_strength": shadow_strength,
            "rim_strength": rim_strength,
            "hair_highlight": hair_highlight,
            "hide_props": hide_props,
        },
    })
    parts = ["角色 '%s'：卡通材质 %d 个网格" % (result.get("name", "角色"), len(reports))]
    if outline_count:
        parts.append("描边 %d 个（基准 %.1f mm）" % (outline_count, base_thickness * 1000.0 * outline_strength))
    else:
        parts.append("描边关闭")
    if hide_props:
        parts.append("隐藏刚体 %d 个" % hidden_rigid)
        if hidden_overlay:
            parts.append("隐藏高光壳 %d 个" % hidden_overlay)
    result["report"] = "；".join(parts)
    print("[ZZZ Toon] apply_character:", result["report"])
    return result


# --------------------------------------------------------------------------- #
# cleanup (for the "remove generated" operator)
# --------------------------------------------------------------------------- #
def remove_character_setup(context, settings=None):
    """Undo what apply_character did: slots, Solidify, ZZZ materials, visibility."""
    scene = context.scene if context is not None else None
    removed_mods = 0
    restored = 0
    removed_mats = 0
    unhidden = 0
    if scene is None:
        return {"removed_modifiers": 0, "restored_objects": 0, "removed_materials": 0, "unhidden": 0}

    for o in list(scene.objects):
        try:
            if o.get(PROP_HIDDEN):
                _set_hidden(o, False, None)
                unhidden += 1
        except Exception:
            pass
        if o.type != "MESH" or o.data is None:
            continue
        has_mod = any(_is_outline_mod(m) for m in o.modifiers)
        if PROP_ORIG not in o and not has_mod:
            continue
        for mod in list(o.modifiers):
            if _is_outline_mod(mod):
                o.modifiers.remove(mod)
                removed_mods += 1
        try:
            if o.data.users > 1:
                o.data = o.data.copy()
        except Exception:
            pass
        stored = o.get(PROP_ORIG)
        if stored is not None:
            # slot layout after apply is [toon_0..n-1] (+ [outline_0..n-1]),
            # so shrink back to n slots before putting the sources back.
            try:
                names = [str(n) for n in stored]
                mats = o.data.materials
                while len(mats) > len(names):
                    mats.pop(index=len(mats) - 1)
                for i, n in enumerate(names):
                    src = bpy.data.materials.get(n) if n else None
                    if i < len(mats):
                        mats[i] = src
                    else:
                        mats.append(src)
                restored += 1
            except Exception as exc:
                print("[ZZZ Toon] restore slots failed on %s: %s" % (o.name, exc))
        if PROP_ORIG in o:
            try:
                del o[PROP_ORIG]
            except Exception:
                pass

    for mat in list(bpy.data.materials):
        try:
            role = mat.get(PROP_ROLE)
        except Exception:
            role = None
        if role in ("toon", "outline", "outline_none"):
            try:
                bpy.data.materials.remove(mat)
                removed_mats += 1
            except Exception:
                pass

    if scene is not None and SCENE_LAST_ARM in scene:
        try:
            del scene[SCENE_LAST_ARM]
        except Exception:
            pass
    _IMAGE_STATS.clear()
    print("[ZZZ Toon] remove_character_setup: mods=%d restored=%d mats=%d unhidden=%d"
          % (removed_mods, restored, removed_mats, unhidden))
    return {"removed_modifiers": removed_mods, "restored_objects": restored,
            "removed_materials": removed_mats, "unhidden": unhidden}
