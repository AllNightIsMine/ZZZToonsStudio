"""ZZZ Toon Studio v2 -- character texture self-check and per-part texture replacement.

This module is the *backend* of the "贴图自检 / 部位贴图替换" panel.  It only reads
and edits character material data; it never touches cameras, lights, scene,
render settings or compositing.

Public API
----------
``scan_character_textures(context, settings=None) -> dict``
    Scan every character mesh's ZZZ toon material, resolve the base colour image
    (``ZZZ_BaseTex`` node, falling back to the first image node / the original
    MMD material) and report per-(mesh, material) entries plus issues.

    Returns::

        {
          "entries": [entry, ...],       # one dict per (mesh, toon material)
          "issues":  [entry, ...],       # the subset of entries that have a problem
          "issue_count": int,
          "report": str,                 # human readable Chinese report
          "entry_count": int,
          "elapsed": float,              # seconds spent scanning
        }

    Each ``entry`` uses exactly the fields of ``props.ZZZToonTexEntry``::

        name, material, source_material, mesh, image, image_path, kind, status,
        face_count, issue_face_count, issue_kind, detail, uv_min, uv_max

    Detection rules (only these two families, so dark-but-valid textures such as
    eyes / zippers are never reported):

    * ``missing_image``  -- the material has no base image at all, or the base
      image exists only on the original material while the ZZZ toon material
      was built with its flat fallback colour (image was unavailable at apply
      time).  ``status`` is ``"⚠ 无底图"`` / ``"⚠ 贴图未接入"``.
    * ``missing_file``   -- the image datablock points at a file that no longer
      exists and is not packed.  ``status`` is ``"⚠ 贴图文件丢失"``.
    * ``transparent_faces`` -- polygons whose every loop UV samples an alpha of
      ~0 (bilinear, threshold 0.02) on the base texture.  Those faces have no
      texture content and render as holes / black patches.  ``status`` is
      ``"⚠ 透明缺失 N 面"``.  This is exactly the ``017_肌`` hand / forearm
      problem of the 爱芮 PMX: that mesh maps 1000+ faces into the fully
      transparent (RGBA 0,0,0,0) area of ``肌.png``.

    Face-transparency is *not* audited for materials where transparency is
    intentional: highlight-overlay shells (``zzz_overlay``), BLENDED materials
    (``zzz_alpha_mode == "blend"``, e.g. ``透明``/glass) and eye-layer materials
    (``kind == "eye"``: 目/目光/目影/白目/睫眉; MMD eye meshes deliberately put
    mask / zero-area helper faces in transparent atlas regions).

    ``uv_min`` / ``uv_max`` are display strings ``"(u, v)"``.  For a transparent
    issue they bound the UVs of the *issue* faces (where the texture needs
    content); otherwise they bound all UVs of that (mesh, material) part.

``replace_material_texture(context, material_name, image_path, update_source=True) -> dict``
    Point the base-texture node of a ZZZ toon material at a new image file.
    ``material_name`` may be the toon material (``"ZZZ_肌"``), the source
    material name (``"肌"``) or a source material name with a mesh prefix
    (``"017_肌"``; only when unambiguous).  With ``update_source=True`` the
    original (MMD) material's base image node is pointed at the same image too,
    so a later ``apply_character`` rebuild keeps the replacement.

    Returns ``{"ok": bool, "message": str, "image": str, "path": str}``.

``get_entries(context, settings=None) -> list[dict]``
    Convenience wrapper returning only the entry list of the last scan.

Notes
-----
* Uses numpy ``foreach_get`` + a per-image alpha cache (keyed by path/size/
  mtime), so scanning a full PMX character (22 parts, 4-5 2K textures) stays
  well under the 2 second budget.  Without numpy the transparent-face audit is
  skipped (missing image / missing file checks still work).
* Textures are never copied, packed or modified.  Replacement only references
  the image file the user chooses.
* Blender 5.2: UV layers are read with ``layer.uv.foreach_get("vector", arr)``
  (falling back to ``layer.data.foreach_get("uv", arr)`` and per-element
  access).  The UV layer used is the render-active one (what the shader
  samples), not the edit-active one.
"""

from __future__ import annotations

import os
import time

import bpy

try:  # numpy is bundled with Blender; keep a graceful fallback anyway
    import numpy as np
except Exception:  # pragma: no cover
    np = None

__all__ = [
    "scan_character_textures",
    "replace_material_texture",
    "get_entries",
]

TOON_PREFIX = "ZZZ_"
OUTLINE_PREFIX = "ZZZ_Outline_"
BASE_NODE_NAME = "ZZZ_BaseTex"
ROLE_PROP = "zzz_toon_role"
ALPHA_ZERO = 0.02
STATUS_OK = "正常"

#: materials that intentionally use the alpha channel (or a transparent overlay
#: atlas) as masks / overlays -> their "transparent" faces are not missing data.
_AUDIT_SKIP_KINDS = ("eye", "overlay")

#: per-image alpha cache: key -> (h, w) float32 array (alpha only)
_ALPHA_CACHE = {}
_ALPHA_CACHE_MAX = 24


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _character_module():
    """The sibling ``character`` module (loaded lazily to keep imports cheap)."""
    try:
        from . import character as mod

        return mod
    except Exception:
        try:
            import character as mod  # type: ignore

            return mod
        except Exception:
            return None


def _is_toon_material(mat):
    """True for a ZZZ toon material (never for outline / source materials)."""
    if mat is None:
        return False
    try:
        role = mat.get(ROLE_PROP)
    except Exception:
        role = None
    if role not in (None, ""):
        return str(role) == "toon"
    name = str(getattr(mat, "name", "") or "")
    return name.startswith(TOON_PREFIX) and not name.startswith(OUTLINE_PREFIX)


def _is_outline_material(mat):
    if mat is None:
        return False
    try:
        if str(mat.get(ROLE_PROP) or "") in ("outline", "outline_none"):
            return True
    except Exception:
        pass
    return str(getattr(mat, "name", "") or "").startswith(OUTLINE_PREFIX)


def _source_name(mat):
    """Name of the original material a ZZZ toon material was built from."""
    if mat is None:
        return ""
    try:
        src = str(mat.get("zzz_orig") or "")
        if src:
            return src
    except Exception:
        pass
    name = str(getattr(mat, "name", "") or "")
    return name[len(TOON_PREFIX):] if name.startswith(TOON_PREFIX) else name


def _source_material(mat):
    name = _source_name(mat)
    if not name:
        return None
    try:
        src = bpy.data.materials.get(name)
    except Exception:
        src = None
    if src is mat:
        return None
    return src


def _kind_of(mat):
    """Category shown in the inspector: overlay / face / hair / skin / eye / feature / cloth."""
    try:
        if bool(mat.get("zzz_overlay")):
            return "overlay"
    except Exception:
        pass
    try:
        cat = str(mat.get("zzz_category") or "")
    except Exception:
        cat = ""
    if cat:
        return cat
    # fallback for hand-made / legacy materials: guess from the source name
    src = _source_name(mat)
    low = src.lower()
    if ("+" in src) or any(k in low for k in ("highlight", "overlay")):
        return "overlay"
    if any(k in src for k in ("目", "眼", "瞳", "虹膜", "睫", "眉")) or any(
        k in low for k in ("eye", "iris", "pupil", "sclera", "lash", "brow")
    ):
        return "eye"
    if any(k in src for k in ("发", "髮", "毛")) or any(k in low for k in ("hair", "bang")):
        return "hair"
    if any(k in src for k in ("肌", "皮", "肤")) or "skin" in low:
        return "skin"
    if any(k in src for k in ("颜", "脸", "面")) or "face" in low:
        return "face"
    if any(k in src for k in ("口", "齿", "歯", "舌", "线")) or any(
        k in low for k in ("mouth", "tooth", "teeth", "tongue", "line")
    ):
        return "feature"
    return "cloth"


def _image_path(img):
    if img is None:
        return ""
    try:
        raw = getattr(img, "filepath", "") or ""
        if not raw:
            return ""
        return bpy.path.abspath(raw)
    except Exception:
        return ""


def _image_state(img):
    """(ok, path, packed) for an image datablock.

    ok is True when the pixels are usable: packed / generated / the file exists.
    """
    if img is None:
        return False, "", False
    path = _image_path(img)
    try:
        if img.packed_file is not None:
            return True, path, True
    except Exception:
        pass
    try:
        if str(getattr(img, "source", "FILE") or "FILE") in ("GENERATED", "VIEWER"):
            return True, path, False
    except Exception:
        pass
    if path and os.path.isfile(path):
        return True, path, False
    return False, path, False


# --------------------------------------------------------------------------- #
# image / UV sampling
# --------------------------------------------------------------------------- #
def _alpha_map(img):
    """Cached (h, w) float32 alpha plane of an image (top-down rows in UV space).

    ``image.pixels`` is stored bottom-up, so row index == v * h directly.
    """
    if img is None or np is None:
        return None
    try:
        w, h = img.size
    except Exception:
        return None
    try:
        if w <= 0 or h <= 0:
            # trigger a lazy load, then re-read the size
            _ = img.pixels[0]
            w, h = img.size
    except Exception:
        return None
    if w <= 0 or h <= 0:
        return None
    path = _image_path(img)
    stamp = ""
    try:
        if path and os.path.isfile(path):
            st = os.stat(path)
            stamp = "%d:%d" % (int(getattr(st, "st_mtime_ns", 0)), int(st.st_size))
        else:
            try:
                pf = img.packed_file
                if pf is not None:
                    stamp = "packed:%d" % int(pf.size)
            except Exception:
                stamp = ""
    except Exception:
        stamp = ""
    key = (str(getattr(img, "name", "")), path, int(w), int(h), stamp)
    cached = _ALPHA_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        arr = np.empty(int(w) * int(h) * 4, dtype=np.float32)
        img.pixels.foreach_get(arr)
        amap = np.ascontiguousarray(arr.reshape((int(h), int(w), 4))[:, :, 3])
    except Exception as exc:
        print("[ZZZ Toon] texture scan: cannot read pixels of %s: %s" % (getattr(img, "name", "?"), exc))
        return None
    if len(_ALPHA_CACHE) >= _ALPHA_CACHE_MAX:
        _ALPHA_CACHE.clear()
    _ALPHA_CACHE[key] = amap
    return amap


def _sample_alpha(amap, uvs):
    """Bilinear alpha sample (wrapped UVs) for an (N, 2) float array."""
    h, w = amap.shape
    u = np.mod(uvs[:, 0], 1.0)
    v = np.mod(uvs[:, 1], 1.0)
    fx = u * w - 0.5
    fy = v * h - 0.5
    x0 = np.floor(fx).astype(np.int64)
    y0 = np.floor(fy).astype(np.int64)
    tx = (fx - x0).astype(np.float32)
    ty = (fy - y0).astype(np.float32)
    x0m = np.mod(x0, w)
    x1m = np.mod(x0 + 1, w)
    y0m = np.mod(y0, h)
    y1m = np.mod(y0 + 1, h)
    return (
        amap[y0m, x0m] * (1.0 - tx) * (1.0 - ty)
        + amap[y0m, x1m] * tx * (1.0 - ty)
        + amap[y1m, x0m] * (1.0 - tx) * ty
        + amap[y1m, x1m] * tx * ty
    )


def _render_uv_layer(me):
    """The UV layer the shader samples: render-active, else active, else first."""
    layers = me.uv_layers
    if len(layers) == 0:
        return None
    try:
        for layer in layers:
            if bool(getattr(layer, "active_render", False)):
                return layer
    except Exception:
        pass
    try:
        if layers.active is not None:
            return layers.active
    except Exception:
        pass
    return layers[0]


def _uv_array(me, layer):
    """All loop UVs of a mesh as (loops, 2) float32, or None."""
    if layer is None or np is None:
        return None
    n = len(me.loops)
    if n <= 0:
        return np.zeros((0, 2), dtype=np.float32)
    arr = np.empty(n * 2, dtype=np.float32)
    try:
        # Blender 5.2: layer.uv is a collection of float2 values
        layer.uv.foreach_get("vector", arr)
    except Exception:
        try:
            layer.data.foreach_get("uv", arr)
        except Exception:
            try:
                for i in range(n):
                    v = layer.uv[i]
                    vec = getattr(v, "vector", v)
                    arr[2 * i] = vec[0]
                    arr[2 * i + 1] = vec[1]
            except Exception:
                return None
    return arr.reshape((n, 2))


def _fmt_uv(u, v):
    return "(%.3f, %.3f)" % (float(u), float(v))


# --------------------------------------------------------------------------- #
# base image resolution
# --------------------------------------------------------------------------- #
def _base_node(mat):
    """The ZZZ base texture node (``ZZZ_BaseTex``) of a toon material, if any."""
    tree = getattr(mat, "node_tree", None)
    if tree is None:
        return None
    try:
        node = tree.nodes.get(BASE_NODE_NAME)
    except Exception:
        node = None
    if node is not None and node.type == "TEX_IMAGE":
        return node
    # fallback: first image node of the toon material
    for n in tree.nodes:
        if n.type == "TEX_IMAGE":
            return n
    return None


def _source_image(src_mat):
    """Base image of an original (MMD / generic) material; None when absent."""
    if src_mat is None:
        return None
    tree = getattr(src_mat, "node_tree", None)
    if tree is None:
        return None
    try:
        node = tree.nodes.get("mmd_base_tex")
        if node is not None and node.type == "TEX_IMAGE" and node.image is not None:
            return node.image
    except Exception:
        pass
    # explicit base-ish names first (ignore toon / sphere lookups)
    for node in tree.nodes:
        if node.type != "TEX_IMAGE" or node.image is None:
            continue
        tag = (str(node.name) + " " + str(getattr(node, "label", ""))).lower()
        if any(k in tag for k in ("toon", "sphere", "spa", "lookup", "高光")):
            continue
        if any(k in tag for k in ("base", "diffuse", "albedo", "色")):
            return node.image
    # generic (FBX / GLB): an image node feeding a Principled Base Color
    for node in tree.nodes:
        if node.type != "BSDF_PRINCIPLED":
            continue
        sock = node.inputs.get("Base Color")
        if sock is None:
            continue
        seen = set()
        stack = [link.from_node for link in sock.links]
        while stack and len(seen) < 40:
            n = stack.pop()
            if n is None or n in seen:
                continue
            seen.add(n)
            if n.type == "TEX_IMAGE" and n.image is not None:
                tag = (str(n.name) + " " + str(getattr(n, "label", ""))).lower()
                if not any(k in tag for k in ("toon", "sphere", "spa", "lookup")):
                    return n.image
            for inp in n.inputs:
                for link in inp.links:
                    stack.append(link.from_node)
    # last resort: any image node that is not a toon / sphere lookup
    for node in tree.nodes:
        if node.type != "TEX_IMAGE" or node.image is None:
            continue
        tag = (str(node.name) + " " + str(getattr(node, "label", ""))).lower()
        if any(k in tag for k in ("toon", "sphere", "spa", "lookup")):
            continue
        return node.image
    return None


# --------------------------------------------------------------------------- #
# per-part scan
# --------------------------------------------------------------------------- #
def _part_faces(me, mat_indices):
    """Loop / polygon data for the polygons using the given material slot indices.

    Returns (loop_idx, poly_starts, poly_lengths, n_faces); numpy arrays, or
    (None, None, None, n_faces) when numpy is unavailable.
    """
    idx_set = set(int(i) for i in mat_indices)
    n_poly = len(me.polygons)
    if np is None:
        n = 0
        for p in me.polygons:
            if p.material_index in idx_set:
                n += 1
        return None, None, None, n
    mi = np.empty(n_poly, dtype=np.int32)
    me.polygons.foreach_get("material_index", mi)
    mask = np.zeros(n_poly, dtype=bool)
    for i in idx_set:
        if 0 <= i < n_poly:
            mask |= (mi == i)
    n_faces = int(mask.sum())
    if n_faces == 0:
        return (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.int64), 0)
    ls_all = np.empty(n_poly, dtype=np.int32)
    lt_all = np.empty(n_poly, dtype=np.int32)
    me.polygons.foreach_get("loop_start", ls_all)
    me.polygons.foreach_get("loop_total", lt_all)
    ls = ls_all[mask].astype(np.int64)
    lt = lt_all[mask].astype(np.int64)
    total = int(lt.sum())
    pstart = np.cumsum(lt) - lt
    offsets = np.arange(total, dtype=np.int64) - np.repeat(pstart, lt)
    loop_idx = np.repeat(ls, lt) + offsets
    return loop_idx, pstart, lt, n_faces


def _scan_part(ob, me, mat, mat_indices, uv_layer, uv_all):
    """Build the entry dict for one (mesh, toon material) pair."""
    source = _source_material(mat)
    source_name = _source_name(mat)
    overlay = False
    try:
        overlay = bool(mat.get("zzz_overlay"))
    except Exception:
        pass
    kind = _kind_of(mat)
    alpha_mode = ""
    try:
        alpha_mode = str(mat.get("zzz_alpha_mode") or "")
    except Exception:
        pass
    if not alpha_mode and overlay:
        alpha_mode = "blend"

    loop_idx, pstart, lt, n_faces = _part_faces(me, mat_indices)

    # ---- base image resolution ------------------------------------------
    node = _base_node(mat)
    img = node.image if (node is not None and node.type == "TEX_IMAGE") else None
    wired = img is not None
    if img is None:
        img = _source_image(source)
    image_name = str(img.name) if img is not None else ""
    ok, path, packed = _image_state(img)
    image_path = path or ("<packed>" if packed else "")

    issue_kind = ""
    issue_faces = 0
    status = STATUS_OK
    detail = ""
    uv_min = uv_max = ""

    # whole-part UV bounds (used when there is no transparent-face region)
    part_uvs = None
    if uv_all is not None and loop_idx is not None and n_faces > 0:
        try:
            part_uvs = uv_all[loop_idx]
        except Exception:
            part_uvs = None

    # ---- 1) missing image / missing file --------------------------------
    if img is None:
        issue_kind = "missing_image"
        issue_faces = n_faces
        status = "⚠ 无底图"
        detail = "材质没有底图（ZZZ_BaseTex 缺失，原材质也没有可用贴图）；当前以纯色保底，请替换贴图。"
    elif not ok:
        issue_kind = "missing_file"
        issue_faces = n_faces
        status = "⚠ 贴图文件丢失"
        try:
            has_mem = bool(img.has_data)
        except Exception:
            has_mem = False
        detail = (
            "贴图文件不存在：%s；%s。请找回原文件或替换一张新贴图。"
            % (image_path or "(空路径)",
               "内存中仍有像素，重开工程后会丢失" if has_mem else "渲染时会退回纯色")
        )
    elif not wired:
        issue_kind = "missing_image"
        issue_faces = n_faces
        status = "⚠ 贴图未接入"
        detail = (
            "原材质有贴图 %s，但当前 ZZZ 卡通材质没有接入（应用材质时图像不可用）；"
            "请重新应用材质或直接替换贴图。" % image_name
        )

    # ---- 2) transparent-face audit --------------------------------------
    if (not issue_kind and np is not None and n_faces > 0 and part_uvs is not None
            and kind not in _AUDIT_SKIP_KINDS and alpha_mode != "blend"):
        amap = _alpha_map(img)
        if amap is not None:
            try:
                alpha = _sample_alpha(amap, part_uvs)
                pmax = np.maximum.reduceat(alpha, pstart)
                bad = pmax < ALPHA_ZERO
                n_bad = int(bad.sum())
                if n_bad > 0:
                    issue_kind = "transparent_faces"
                    issue_faces = n_bad
                    status = "⚠ 透明缺失 %d 面" % n_bad
                    bad_per_loop = bad[np.repeat(np.arange(len(bad)), lt)]
                    b = part_uvs[bad_per_loop]
                    if len(b):
                        uv_min = _fmt_uv(b[:, 0].min(), b[:, 1].min())
                        uv_max = _fmt_uv(b[:, 0].max(), b[:, 1].max())
                    detail = (
                        "%d / %d 个面的 UV 全部落在贴图透明区（alpha≈0）：这些面没有贴图内容，"
                        "渲染时会缺块或发黑（模型贴图缺块）。请替换一张补全该区域的贴图，"
                        "或检查模型 UV 是否指向了空白区。" % (n_bad, n_faces)
                    )
            except Exception as exc:
                print("[ZZZ Toon] texture scan: alpha audit failed on %s/%s: %s"
                      % (getattr(ob, "name", "?"), getattr(mat, "name", "?"), exc))

    # ---- UV bounds --------------------------------------------------------
    if not uv_min and part_uvs is not None and len(part_uvs):
        uv_min = _fmt_uv(part_uvs[:, 0].min(), part_uvs[:, 1].min())
        uv_max = _fmt_uv(part_uvs[:, 0].max(), part_uvs[:, 1].max())
    if not uv_min:
        uv_min = ""
        uv_max = ""

    entry = {
        "name": "%s · %s" % (ob.name, source_name or getattr(mat, "name", "")),
        "material": str(getattr(mat, "name", "")),
        "source_material": source_name,
        "mesh": str(ob.name),
        "image": image_name,
        "image_path": image_path,
        "kind": kind,
        "status": status,
        "face_count": int(n_faces),
        "issue_face_count": int(issue_faces),
        "issue_kind": issue_kind,
        "detail": detail,
        "uv_min": uv_min,
        "uv_max": uv_max,
    }
    return entry


# --------------------------------------------------------------------------- #
# public: scan
# --------------------------------------------------------------------------- #
def _character_meshes(context, settings):
    """All character meshes (including a hidden highlight-overlay shell)."""
    scene = getattr(context, "scene", None)
    char = _character_module()
    info = None
    if char is not None:
        try:
            info = char.analyze_character(context, settings)
        except Exception as exc:
            print("[ZZZ Toon] texture scan: analyze_character failed: %s" % exc)
    meshes = []
    arm = info.get("armature") if isinstance(info, dict) else None
    if arm is not None and char is not None and hasattr(char, "_bound_meshes") and scene is not None:
        try:
            meshes = list(char._bound_meshes(scene, arm, visible_only=False))
        except Exception:
            meshes = []
    if isinstance(info, dict):
        for ob in info.get("meshes", []) or []:
            if ob not in meshes:
                meshes.append(ob)
    if not meshes and scene is not None:
        # no armature / analyze failed: fall back to meshes carrying ZZZ toon materials
        try:
            meshes = [
                o for o in scene.objects
                if o.type == "MESH" and o.data is not None and len(o.data.polygons) > 0
                and any(_is_toon_material(s.material) for s in o.material_slots)
            ]
        except Exception:
            meshes = []
    # dedupe + stable order
    seen = set()
    out = []
    for ob in sorted(meshes, key=lambda o: o.name):
        if ob is None or ob.name in seen or ob.type != "MESH" or ob.data is None:
            continue
        if len(ob.data.polygons) == 0:
            continue
        seen.add(ob.name)
        out.append(ob)
    return out


def scan_character_textures(context, settings=None):
    """Scan the current character's ZZZ toon materials; see module docstring."""
    t0 = time.perf_counter()
    scene = getattr(context, "scene", None) if context is not None else None
    if settings is None and scene is not None:
        try:
            settings = scene.zzz_toon
        except Exception:
            settings = None

    entries = []
    issues = []
    meshes = _character_meshes(context, settings)

    for ob in meshes:
        me = ob.data
        # group the object's material slots by toon material
        groups = {}
        for si, slot in enumerate(ob.material_slots):
            mat = slot.material
            if not _is_toon_material(mat):
                continue
            g = groups.get(mat.name)
            if g is None:
                groups[mat.name] = [mat, [si]]
            else:
                g[1].append(si)
        if not groups:
            continue
        uv_layer = _render_uv_layer(me)
        uv_all = _uv_array(me, uv_layer)
        for mat_name in sorted(groups):
            mat, indices = groups[mat_name]
            try:
                entry = _scan_part(ob, me, mat, indices, uv_layer, uv_all)
            except Exception as exc:
                print("[ZZZ Toon] texture scan: part %s/%s failed: %s" % (ob.name, mat_name, exc))
                continue
            entries.append(entry)
            if entry["issue_kind"]:
                issues.append(entry)

    # ---- report -----------------------------------------------------------
    n_entries = len(entries)
    n_issues = len(issues)
    char_name = ""
    try:
        char_name = str(char_name or "")
    except Exception:
        pass
    if n_entries == 0:
        report = "贴图自检：未找到角色网格上的 ZZZ 卡通材质——请先应用角色三渲二材质，再点击自检。"
    elif n_issues == 0:
        report = "贴图自检：%d 个部位（%d 个材质）全部正常；未发现缺失贴图或透明缺块。" % (
            n_entries, len({e["material"] for e in entries}))
    else:
        lines = [
            "贴图自检：%d 个部位（%d 个材质），发现 %d 项异常：" % (
                n_entries, len({e["material"] for e in entries}), n_issues)
        ]
        for e in issues:
            lines.append(
                "⚠ %s（材质 %s · 贴图 %s）：%s — %s" % (
                    e["mesh"], e["material"], e["image"] or "无", e["status"], e["detail"])
            )
        report = "\n".join(lines)

    elapsed = time.perf_counter() - t0
    return {
        "entries": entries,
        "issues": issues,
        "issue_count": n_issues,
        "report": report,
        "entry_count": n_entries,
        "elapsed": elapsed,
    }


def get_entries(context, settings=None):
    """Only the entry list of a scan (convenience for UI code)."""
    try:
        return list(scan_character_textures(context, settings).get("entries", []))
    except Exception as exc:
        print("[ZZZ Toon] texture scan: get_entries failed: %s" % exc)
        return []


# --------------------------------------------------------------------------- #
# public: replace texture
# --------------------------------------------------------------------------- #
def _resolve_toon_material(material_name):
    """Resolve a user-supplied material name to a ZZZ toon material."""
    raw = ""
    if material_name is not None:
        raw = str(getattr(material_name, "name", material_name) or "").strip()
    if not raw:
        return None, "未指定材质名称。"
    candidates = [raw]
    if raw.startswith(TOON_PREFIX):
        candidates.append(raw[len(TOON_PREFIX):])
    else:
        candidates.append(TOON_PREFIX + raw)
    # "017_肌" -> try the suffix after the first separator as a material name
    for sep in ("_", " ", "·", "/"):
        if sep in raw:
            head, tail = raw.split(sep, 1)
            if tail:
                candidates.append(tail)
                candidates.append(TOON_PREFIX + tail)
                break
    tried = []
    for cand in candidates:
        if not cand or cand in tried:
            continue
        tried.append(cand)
        mat = bpy.data.materials.get(cand)
        if mat is None:
            continue
        if _is_toon_material(mat):
            return mat, ""
        # original (source) material: find its unique ZZZ toon material
        try:
            matches = [m for m in bpy.data.materials if _is_toon_material(m) and _source_name(m) == mat.name]
        except Exception:
            matches = []
        if len(matches) == 1:
            return matches[0], ""
        if len(matches) > 1:
            return None, "材质 %s 对应多个卡通材质（%s），请直接指定其中一个。" % (
                raw, ", ".join(sorted(m.name for m in matches)))
    return None, "未找到卡通材质：%s（请先应用角色三渲二材质，或使用列表中的 ZZZ 材质名）。" % raw


def _set_base_image(mat, image):
    """Point a toon material's base texture node at ``image``.

    If the material was built without an image node (fallback pure colour),
    a new ``ZZZ_BaseTex`` node is created and spliced in place of the fallback
    RGB node.  Returns (action, message) with action in {"updated", "created"}.
    """
    tree = getattr(mat, "node_tree", None)
    if tree is None:
        return "", "材质没有节点树，无法替换。"
    nodes = tree.nodes
    node = None
    try:
        node = nodes.get(BASE_NODE_NAME)
    except Exception:
        node = None
    if node is not None and node.type == "TEX_IMAGE":
        node.image = image
        return "updated", ""
    # no base node: create one and splice it in front of the saturation node
    tex = nodes.new("ShaderNodeTexImage")
    tex.name = BASE_NODE_NAME
    tex.label = "ZZZ Base Texture"
    tex.image = image
    try:
        tex.interpolation = "Linear"
        tex.extension = "REPEAT"
    except Exception:
        pass
    sat = None
    try:
        sat = nodes.get("ZZZ_Saturation")
    except Exception:
        sat = None
    if sat is not None and len(sat.inputs.get("Color").links) > 0:
        tex.location = sat.location.x - 240.0, sat.location.y
        tree.links.new(tex.outputs["Color"], sat.inputs["Color"])
    else:
        # no known consumer (unknown material layout): place the node visibly
        tex.location = (-400.0, 0.0)
    fb = None
    try:
        fb = nodes.get("ZZZ_FallbackColor")
    except Exception:
        fb = None
    if fb is not None and sat is not None:
        try:
            nodes.remove(fb)
        except Exception:
            pass
    return "created", "已为材质补建 ZZZ_BaseTex 图像节点"


def _update_source_image(src_mat, old_image, new_image):
    """Point the base-image node(s) of the original material at ``new_image``."""
    if src_mat is None:
        return 0
    tree = getattr(src_mat, "node_tree", None)
    if tree is None:
        return 0
    nodes = tree.nodes
    targets = []
    # 1) explicit mmd_tools base texture node
    try:
        n = nodes.get("mmd_base_tex")
        if n is not None and n.type == "TEX_IMAGE":
            targets.append(n)
    except Exception:
        pass
    # 2) base-ish / currently-selected base image
    for n in nodes:
        if n.type != "TEX_IMAGE" or n in targets:
            continue
        tag = (str(n.name) + " " + str(getattr(n, "label", ""))).lower()
        if any(k in tag for k in ("toon", "sphere", "spa", "lookup")):
            continue
        if n.image is old_image and old_image is not None:
            targets.append(n)
        elif any(k in tag for k in ("base", "diffuse", "albedo", "色")):
            targets.append(n)
    # 3) image node(s) feeding a Principled Base Color
    if not targets:
        for n in nodes:
            if n.type != "BSDF_PRINCIPLED":
                continue
            sock = n.inputs.get("Base Color")
            if sock is None:
                continue
            seen = set()
            stack = [link.from_node for link in sock.links]
            while stack and len(seen) < 40:
                cur = stack.pop()
                if cur is None or cur in seen:
                    continue
                seen.add(cur)
                if cur.type == "TEX_IMAGE" and cur.image is not None:
                    tag = (str(cur.name) + " " + str(getattr(cur, "label", ""))).lower()
                    if not any(k in tag for k in ("toon", "sphere", "spa", "lookup")):
                        targets.append(cur)
                for inp in cur.inputs:
                    for link in inp.links:
                        stack.append(link.from_node)
    # 4) last resort: every non-lookup image node
    if not targets:
        for n in nodes:
            if n.type != "TEX_IMAGE":
                continue
            tag = (str(n.name) + " " + str(getattr(n, "label", ""))).lower()
            if any(k in tag for k in ("toon", "sphere", "spa", "lookup")):
                continue
            targets.append(n)
    count = 0
    for n in targets:
        try:
            n.image = new_image
            count += 1
        except Exception:
            pass
    return count


def replace_material_texture(context, material_name, image_path, update_source=True):
    """Replace the base texture of a ZZZ toon material (and its source material).

    See the module docstring for the accepted ``material_name`` forms and the
    return dict ``{"ok", "message", "image", "path"}``.
    """
    mat, err = _resolve_toon_material(material_name)
    if mat is None:
        return {"ok": False, "message": err or "未找到卡通材质。", "image": "", "path": ""}

    raw = str(image_path or "").strip()
    if not raw:
        return {"ok": False, "message": "未指定贴图文件路径。", "image": "", "path": ""}
    try:
        path = bpy.path.abspath(raw)
    except Exception:
        path = raw
    if not os.path.isfile(path):
        return {"ok": False, "message": "贴图文件不存在：%s" % path, "image": "", "path": path}

    try:
        before = set(bpy.data.images)
        image = bpy.data.images.load(path, check_existing=True)
        created = image not in before
    except Exception as exc:
        return {"ok": False, "message": "无法加载贴图：%s（%s）" % (path, exc), "image": "", "path": path}

    # colour space: base colour textures are sRGB.  A freshly loaded 8-bit image
    # defaults to sRGB; float images (EXR/HDR) keep their own colour space, and
    # an existing datablock that the user already configured keeps its setting.
    if created:
        try:
            if not bool(getattr(image, "is_float", False)):
                image.colorspace_settings.name = "sRGB"
        except Exception:
            pass

    old_image = None
    try:
        node = _base_node(mat)
        old_image = node.image if node is not None else None
    except Exception:
        old_image = None

    action, extra = _set_base_image(mat, image)
    if action == "":
        return {"ok": False, "message": extra or "材质没有节点树，无法替换。", "image": "", "path": path}

    notes = []
    if extra:
        notes.append(extra)
    source_name = _source_name(mat)
    if update_source:
        src = _source_material(mat)
        if src is None:
            notes.append("原材质 %s 不在工程中，未同步（重新应用后替换不会保留）" % (source_name or "?"))
        else:
            n_src = _update_source_image(src, old_image, image)
            if n_src:
                notes.append("原材质 %s 已同步 %d 个图像节点" % (src.name, n_src))
            else:
                notes.append("原材质 %s 中没有找到图像节点，未同步（重新应用后替换不会保留）" % src.name)
    msg = "已将 %s 的底图替换为 %s" % (mat.name, image.name)
    if notes:
        msg += "（" + "；".join(notes) + "）"
    msg += "。若新旧贴图的透明区不同，请重新应用材质以更新混合/镂空模式。"
    return {"ok": True, "message": msg, "image": str(image.name), "path": path}
