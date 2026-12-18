"""ZZZ Toon Studio · v2 可选「场景氛围」合成器效果 (atmosphere).

只做一个可选的合成器层：空气雾 (Depth 驱动的距离雾) + 冷青阴影/暖高光的
轻度调色，让任何已经渲染好的画面多一点绝区零式的空气感。它 **不会** 新建或
修改相机/灯光/世界/模型/材质，也不会改动分辨率、色彩管理、采样或任何渲染
设置；唯一接管的是合成器节点组 (``scene.compositing_node_group``)、
``scene.render.use_compositing`` 和 ``ViewLayer.use_pass_z``，并在移除时还原。

API
---
``apply_atmosphere(scene, settings) -> dict``
    构建名为 ``ZZZ_TOON_Atmosphere`` 的 CompositorNodeTree 并挂到场景上。
    ``settings.atmo_fog`` (0..1, 默认 0.35) 控制空气雾强度；
    ``settings.atmo_grade`` (0..1, 默认 0.5) 控制冷青阴影 + 暖高光 + 轻度饱和。
    可重复调用（幂等）：已激活时只按新的参数重建，不会覆盖最初备份的用户状态。
``remove_atmosphere(scene) -> None``
    还原用户原来的合成器节点组、``use_compositing`` 开关和 ``use_pass_z``，
    删除本模块创建的树。幂等。
``is_atmosphere_active(scene) -> bool``
    当前场景的合成器是否是本模块的树。

节点链
------
Render Layers.Image ─────────────────────────────┐
                                                 ▼
Render Layers.Depth → Map Range(4m..46m, smoothstep) → × atmo_fog ──► Mix(A=画面, B=冷青白雾) → ColorBalance(CDL: 冷青阴影/暖高光/暗部提亮) → HueSat(饱和) → Group Output

语义要点（Blender 5.2 实测，见 work/post_probe_ramp.log）：
* ColorBalance 的 Offset/Power/Slope (ASC-CDL) 为 ``out = (in * slope + offset) ^ power``。
  - Color Offset (R 略负, G 小正, B 正) 给暗部加冷青；
  - Base Offset 轻微提亮黑位、柔化阴影；
  - Color Slope (R > 1, B < 1) 让高光偏暖；
  - Base Power > 1 略增对比。
* atmo_grade = 0 时所有 CDL/HueSat 参数为恒等（接近原图）。
* atmo_fog = 0 时 Mix 因子为 0（完全无雾）。
* 天空/无限远 Depth 很大 → 雾因子 = 1，但雾色只是偏亮的冷青白 (约 sRGB 0.72,0.84,0.92)，
  且混合上限由 atmo_fog 决定，所以天空会泛一点雾青而不会死白。
"""

import bpy

TREE_NAME = "ZZZ_TOON_Atmosphere"
TREE_FLAG = "zzz_toon_atmosphere"
BACKUP_KEY = "zzz_atmo_prev"

DEFAULT_FOG = 0.35
DEFAULT_GRADE = 0.5

# ---- 调参常量（默认值对应绝区零晴昼 / 六分街的轻氛围） ---------------------------
# 距离雾：相机空间深度（米）。近景（角色/前景）保持清晰，远景与天空起雾。
FOG_NEAR = 4.0
FOG_FAR = 46.0
# 雾色（线性 RGB）：sRGB (0.72, 0.84, 0.92) → 偏亮的冷青白。
FOG_COLOR = (0.478, 0.674, 0.828, 1.0)
# 最大混合比例（atmo_fog = 1 时远景完全变成雾色）；atmo_fog=0.35 时远景约 35% 雾色。
FOG_MAX_MIX = 1.0

# 调色在 atmo_grade = 0.5 时的取值（k = atmo_grade / 0.5，线性缩放）。
# 这样 grade=0.5 大致等于 v1 晴昼预设的轻量版，grade=0 / 1 分别是原图 / 加强。
GRADE_BASE_OFFSET = 0.005            # 黑位抬升：暗部轻微提亮/柔化
GRADE_COLOR_OFFSET = (-0.003, 0.003, 0.010)   # 冷青阴影：R 稍降, G 微升, B 升
GRADE_SLOPE = (0.040, 0.010, -0.030)          # 暖高光：R 增益升, B 增益降
GRADE_POWER = 0.040                            # 轻微对比
GRADE_SATURATION = 0.10                        # 饱和 ×(1+0.10k)，默认 ×1.10
GRADE_VALUE = 0.010                            # 明度微升，抵消 power 的压暗


# --------------------------------------------------------------------------- helpers
def _sock(node, identifier, outputs=False):
    """Return a node socket by python identifier, falling back to its UI name."""
    coll = node.outputs if outputs else node.inputs
    for s in coll:
        if s.identifier == identifier:
            return s
    for s in coll:
        if s.name == identifier:
            return s
    raise KeyError("%s has no socket %r" % (node.bl_idname, identifier))


def _set(node, identifier, value, outputs=False):
    _sock(node, identifier, outputs).default_value = value
    return node


def _setting(settings, name, default):
    if settings is None:
        return default
    try:
        value = getattr(settings, name)
    except Exception:
        return default
    if value is None:
        return default
    try:
        return float(value)
    except Exception:
        return default


def _clamp01(value, default):
    try:
        v = float(value)
    except Exception:
        v = float(default)
    if v != v:  # NaN
        v = float(default)
    return max(0.0, min(1.0, v))


def _is_ours(tree):
    try:
        return tree is not None and bool(tree.get(TREE_FLAG))
    except Exception:
        return False


def _first_view_layer(scene):
    try:
        return scene.view_layers[0] if len(scene.view_layers) else None
    except Exception:
        return None


# --------------------------------------------------------------------------- backup / cleanup
def _record_backup(scene):
    """Remember the user's compositor state (only once, before we take over)."""
    cur = scene.compositing_node_group
    prev_name = ""
    if cur is not None and not _is_ours(cur):
        prev_name = cur.name
    vl = _first_view_layer(scene)
    scene[BACKUP_KEY] = {
        "tree": prev_name,
        "use_compositing": int(bool(scene.render.use_compositing)),
        "use_nodes": int(bool(getattr(scene, "use_nodes", True))),
        "vl": vl.name if vl is not None else "",
        "vl_pass_z": int(bool(vl.use_pass_z)) if vl is not None else 0,
    }


def _drop_our_trees(scene):
    """Detach (if active) and delete every compositor tree created by this module."""
    try:
        if _is_ours(scene.compositing_node_group):
            scene.compositing_node_group = None
    except Exception:
        pass
    for tree in list(bpy.data.node_groups):
        if not _is_ours(tree):
            continue
        try:
            bpy.data.node_groups.remove(tree)
        except Exception:
            pass


# --------------------------------------------------------------------------- node graph
def _build_tree(scene, tree, fog, grade):
    """Populate *tree* (already attached to scene) with the atmosphere chain."""
    N, L = tree.nodes, tree.links
    vl = _first_view_layer(scene)

    # Fog factor: smoothstep(4m .. 46m) * atmo_fog.  Map Range is a shader node but
    # works inside CompositorNodeTree in 5.2 (verified); clamp keeps the huge sky
    # depth at 1.0 and the near field at 0.0.
    mr = N.new("ShaderNodeMapRange")
    mr.label = "距离雾 · Map Range"
    mr.location = (-760, -320)
    try:
        mr.data_type = "FLOAT"
        mr.interpolation_type = "SMOOTHSTEP"
        mr.clamp = True
    except Exception:
        pass
    _set(mr, "From Min", FOG_NEAR)
    _set(mr, "From Max", FOG_FAR)
    _set(mr, "To Min", 0.0)
    _set(mr, "To Max", 1.0)

    fog_mul = N.new("ShaderNodeMath")
    fog_mul.label = "雾强度 · atmo_fog"
    fog_mul.operation = "MULTIPLY"
    fog_mul.location = (-540, -320)
    try:
        fog_mul.use_clamp = True
    except Exception:
        pass
    fog_mul.inputs[0].default_value = 0.0
    fog_mul.inputs[1].default_value = fog * FOG_MAX_MIX

    fog_mix = N.new("ShaderNodeMix")
    fog_mix.label = "空气雾 · Mix"
    fog_mix.location = (-280, 0)
    try:
        fog_mix.data_type = "RGBA"
        fog_mix.blend_type = "MIX"
        fog_mix.clamp_factor = True
        fog_mix.clamp_result = False
    except Exception:
        pass
    _sock(fog_mix, "B_Color").default_value = FOG_COLOR

    grade_node = N.new("CompositorNodeColorBalance")
    grade_node.label = "氛围调色 · 冷青阴影 / 暖高光 (CDL)"
    grade_node.location = (-20, 0)
    try:
        _set(grade_node, "Type", "Offset/Power/Slope (ASC-CDL)")
    except Exception:
        pass
    k = grade / 0.5
    _set(grade_node, "Base Offset", GRADE_BASE_OFFSET * k)
    _set(grade_node, "Color Offset", (
        GRADE_COLOR_OFFSET[0] * k, GRADE_COLOR_OFFSET[1] * k, GRADE_COLOR_OFFSET[2] * k, 1.0))
    _set(grade_node, "Color Slope", (
        1.0 + GRADE_SLOPE[0] * k, 1.0 + GRADE_SLOPE[1] * k, 1.0 + GRADE_SLOPE[2] * k, 1.0))
    _set(grade_node, "Base Power", 1.0 + GRADE_POWER * k)

    hue = N.new("CompositorNodeHueSat")
    hue.label = "饱和度 · Hue/Sat"
    hue.location = (260, 0)
    _set(hue, "Hue", 0.5)
    _set(hue, "Saturation", 1.0 + GRADE_SATURATION * k)
    _set(hue, "Value", 1.0 + GRADE_VALUE * k)

    out = N.new("NodeGroupOutput")
    out.label = "氛围输出"
    out.location = (520, 0)

    # ---- links ------------------------------------------------------------
    rl = N.new("CompositorNodeRLayers")
    rl.label = "渲染层（Depth 已启用）"
    rl.location = (-1020, 0)
    try:
        rl.scene = scene
        if vl is not None:
            rl.layer = vl.name
    except Exception:
        pass
    depth_sock = None
    for name in ("Depth", "Z"):
        try:
            depth_sock = rl.outputs[name]
            break
        except Exception:
            depth_sock = None
    if depth_sock is None:
        raise RuntimeError(
            "ZZZ atmosphere: Render Layers has no Depth output (use_pass_z=%r, outputs=%r)"
            % (bool(vl.use_pass_z) if vl is not None else None, [o.name for o in rl.outputs]))
    img_sock = _sock(rl, "Image", outputs=True)

    L.new(depth_sock, _sock(mr, "Value"))
    L.new(_sock(mr, "Result", outputs=True), fog_mul.inputs[0])
    L.new(fog_mul.outputs[0], _sock(fog_mix, "Factor_Float"))
    L.new(img_sock, _sock(fog_mix, "A_Color"))
    # ShaderNodeMix output identifiers/socket names differ between builds; the RGBA
    # result is always output slot 2 (Result_Float, Result_Vector, Result_Color, ...).
    L.new(fog_mix.outputs[2], _sock(grade_node, "Image"))
    L.new(_sock(grade_node, "Image", outputs=True), _sock(hue, "Image"))
    L.new(_sock(hue, "Image", outputs=True), out.inputs[0])

    tree["atmo_fog"] = round(fog, 4)
    tree["atmo_grade"] = round(grade, 4)
    tree["atmo_near"] = FOG_NEAR
    tree["atmo_far"] = FOG_FAR
    tree["atmo_fog_color"] = list(FOG_COLOR[:3])
    return tree


# --------------------------------------------------------------------------- public API
def apply_atmosphere(scene, settings):
    """Build (or rebuild) the optional atmosphere compositor on *scene*.

    Parameters
    ----------
    scene : bpy.types.Scene
    settings : object
        Anything exposing ``atmo_fog`` / ``atmo_grade`` (0..1); missing attributes
        fall back to 0.35 / 0.5.  Only these two values are read.

    Returns
    -------
    dict
        Summary: tree name, active flag, fog/grade, node count, whether a user
        compositor was backed up, and the previous state.
    """
    fog = _clamp01(_setting(settings, "atmo_fog", DEFAULT_FOG), DEFAULT_FOG)
    grade = _clamp01(_setting(settings, "atmo_grade", DEFAULT_GRADE), DEFAULT_GRADE)

    # Backup the user's state only when our tree is not already the active one.
    already_active = _is_ours(scene.compositing_node_group)
    if not already_active:
        _record_backup(scene)

    _drop_our_trees(scene)

    # The Depth pass must be enabled *before* the Render Layers node is created,
    # otherwise Blender 5.2 does not expose the "Depth" output.
    vl = _first_view_layer(scene)
    if vl is not None:
        vl.use_pass_z = True

    tree = bpy.data.node_groups.new(TREE_NAME, "CompositorNodeTree")
    tree[TREE_FLAG] = True
    tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    scene.compositing_node_group = tree
    scene.render.use_compositing = True
    try:
        scene.use_nodes = True
    except Exception:
        pass

    try:
        _build_tree(scene, tree, fog, grade)
    except Exception:
        # Never leave a half-built tree attached; restore the user's compositor.
        remove_atmosphere(scene)
        raise

    try:
        scene.update_tag()
    except Exception:
        pass

    backup = scene.get(BACKUP_KEY) or {}
    return {
        "tree": tree.name,
        "active": True,
        "fog": fog,
        "grade": grade,
        "nodes": len(tree.nodes),
        "fog_near": FOG_NEAR,
        "fog_far": FOG_FAR,
        "prev_tree": str(backup.get("tree", "")),
        "prev_use_compositing": bool(backup.get("use_compositing", 0)),
        "prev_pass_z": bool(backup.get("vl_pass_z", 0)),
        "pass_z": bool(vl.use_pass_z) if vl is not None else False,
    }


def remove_atmosphere(scene):
    """Restore the user's compositor state and delete the atmosphere tree.

    Idempotent: calling it when the atmosphere is not active is a no-op.
    """
    data = scene.get(BACKUP_KEY) if BACKUP_KEY in scene.keys() else None
    active_ours = _is_ours(scene.compositing_node_group)
    if data is None and not active_ours:
        _drop_our_trees(scene)  # clean any stray tree of ours, leave user state alone
        return

    if active_ours:
        scene.compositing_node_group = None

    if data is not None:
        prev_name = str(data.get("tree", "") or "")
        prev = bpy.data.node_groups.get(prev_name) if prev_name else None
        try:
            scene.compositing_node_group = prev
        except Exception:
            scene.compositing_node_group = None
        try:
            scene.render.use_compositing = bool(int(data.get("use_compositing", 1)))
        except Exception:
            pass
        try:
            scene.use_nodes = bool(int(data.get("use_nodes", 1)))
        except Exception:
            pass
        vl_name = str(data.get("vl", "") or "")
        vl = scene.view_layers.get(vl_name) if vl_name else None
        if vl is not None:
            try:
                vl.use_pass_z = bool(int(data.get("vl_pass_z", 0)))
            except Exception:
                pass
        try:
            del scene[BACKUP_KEY]
        except Exception:
            pass
    else:
        scene.compositing_node_group = None

    _drop_our_trees(scene)
    try:
        scene.update_tag()
    except Exception:
        pass


def is_atmosphere_active(scene):
    """True when *scene*'s active compositor is the atmosphere tree."""
    try:
        return _is_ours(scene.compositing_node_group)
    except Exception:
        return False
