"""Operators for ZZZ Toon Studio v2.

Scope: character toon materials + outlines only, plus two optional helpers:
  * texture self-check / per-part texture inspector & replacement
  * optional scene atmosphere (compositor-only fog + cool/warm shadow grading)

The add-on never creates/modifies cameras, lights, world, background models or render
resolution. The user keeps full control of scene, lighting, camera and final post.
"""

import os
import time
import traceback

import bpy
from bpy.props import IntProperty

from . import pose as pose_mod


# --------------------------------------------------------------------------- helpers
def _modules():
    """Lazy imports keep the add-on importable while modules are loaded/reloaded."""
    from . import atmosphere, character, texture_check

    return character, texture_check, atmosphere


def _settings(context):
    return context.scene.zzz_toon


def _log_traceback(settings, exc):
    tb = traceback.format_exc()
    settings.last_report = tb[-4000:]
    try:
        text = bpy.data.texts.get("ZZZ_Toon_Last_Error") or bpy.data.texts.new("ZZZ_Toon_Last_Error")
        text.clear()
        text.write(tb)
    except Exception:
        pass
    return tb


def _fail(context, op, exc, prefix="操作失败"):
    settings = _settings(context)
    tb = _log_traceback(settings, exc)
    msg = f"{prefix}：{exc}"
    settings.last_status = msg
    print("[ZZZ Toon] " + msg)
    print(tb)
    try:
        op.report({"ERROR"}, msg)
    except Exception:
        pass
    return {"CANCELLED"}


def _clean_default_scene(context):
    """Remove the untouched startup Cube/Light/Camera before importing into a fresh file."""
    scene = context.scene
    objs = list(scene.objects)
    if not objs:
        return
    by_name = {o.name: o for o in objs}
    if not set(by_name).issubset({"Cube", "Light", "Camera"}):
        return
    for name, o in by_name.items():
        if (name == "Cube" and o.type == "MESH") or (name == "Light" and o.type == "LIGHT") or (
            name == "Camera" and o.type == "CAMERA"
        ):
            try:
                bpy.data.objects.remove(o, do_unlink=True)
            except Exception:
                pass


def _armature_from_settings(context, settings, info=None):
    arm = settings.armature
    if arm is None and isinstance(info, dict):
        arm = info.get("armature") or info.get("arm")
    if isinstance(arm, str):
        arm = bpy.data.objects.get(arm)
    if arm is None:
        try:
            arm = context.scene.zzz_toon.armature
        except Exception:
            arm = None
    return arm


def _as_text(value):
    if value is None:
        return ""
    if isinstance(value, (tuple, list)):
        return "(" + ", ".join(f"{float(v):.3f}" if isinstance(v, (int, float)) else str(v) for v in value) + ")"
    return str(value)


def _scan_textures(context, settings, select_material=None):
    """Run texture_check.scan_character_textures and fill settings.tex_entries."""
    _character, texture_check, _atmo = _modules()
    result = texture_check.scan_character_textures(context, settings) or {}
    entries = list(result.get("entries", []) or [])
    issues = list(result.get("issues", []) or [])
    try:
        settings.tex_entries.clear()
    except Exception:
        pass
    target_index = 0
    for i, entry in enumerate(entries):
        item = settings.tex_entries.add()
        issue_kind = str(entry.get("issue_kind") or "")
        issue_count = int(entry.get("issue_face_count") or 0)
        status = str(entry.get("status") or "")
        bad = bool(issue_kind) or issue_count > 0 or ("⚠" in status) or ("缺失" in status) or ("异常" in status)
        mesh = str(entry.get("mesh") or "")
        mat = str(entry.get("material") or "")
        image = str(entry.get("image") or "")
        item.material = mat
        item.source_material = str(entry.get("source_material") or "")
        item.mesh = mesh
        item.image = image
        item.image_path = str(entry.get("image_path") or "")
        item.kind = str(entry.get("kind") or "")
        item.status = status or ("⚠ 异常" if bad else "正常")
        item.face_count = int(entry.get("face_count") or 0)
        item.issue_face_count = issue_count
        item.issue_kind = issue_kind
        item.detail = str(entry.get("detail") or "")
        item.uv_min = _as_text(entry.get("uv_min"))
        item.uv_max = _as_text(entry.get("uv_max"))
        label = f"{'⚠' if bad else '✓'} {mesh or mat} · {image or '无贴图'}"
        if bad:
            label += f" · {status or issue_kind}"
        item.name = label
        if select_material and mat == select_material:
            target_index = i
        elif select_material is None and bad and target_index == 0 and not (
            settings.tex_entries[0].issue_kind or settings.tex_entries[0].issue_face_count
        ):
            target_index = i
    try:
        settings.tex_active_index = min(max(target_index, 0), max(len(entries) - 1, 0))
    except Exception:
        pass
    issue_count_total = int(result.get("issue_count", len(issues)) or 0)
    settings.tex_issue_count = issue_count_total
    settings.tex_scanned = True
    report = str(result.get("report") or "")
    settings.tex_report = report
    return result


def _prepare_character(context, op):
    """Analyze (auto-import if needed) and apply toon materials + outline + optional pose.

    Deliberately touches NOTHING except the character: no camera, light, world, scene preset,
    render settings or compositor. Returns (info, steps, texture_result).
    """
    settings = _settings(context)
    character, _texture_check, _atmo = _modules()
    t0 = time.time()
    steps = []

    if settings.model_dir:
        _clean_default_scene(context)
    info = character.analyze_character(context, settings)
    if info is None:
        if not settings.model_dir:
            raise RuntimeError(
                "未找到角色。请先在「角色模型」中选择模型目录并点击「导入模型」，"
                "或选中角色的骨架/网格（也支持 FBX / GLB）。"
            )
        settings.last_status = "未发现角色，正在导入模型…"
        character.import_character(context, settings)
        info = character.analyze_character(context, settings)
        if info is None:
            raise RuntimeError("模型目录中没有找到可用的角色（PMX / FBX / GLB）")
    char_name = info.get("name") or "角色"
    steps.append(f"识别角色 {char_name}")

    settings.last_status = f"正在为 {char_name} 生成三渲二材质与描边…"
    apply_info = character.apply_character(context, settings) or info
    if isinstance(apply_info, dict):
        info = apply_info
    steps.append("三渲二材质 + 描边")

    armature = _armature_from_settings(context, settings, info)
    if armature is not None:
        settings.armature = armature
        pose_msg = pose_mod.apply_pose(context, armature, settings.pose_mode)
        if pose_msg:
            steps.append(pose_msg)

    tex_result = None
    try:
        tex_result = _scan_textures(context, settings)
        n = int(tex_result.get("issue_count", 0) or 0)
        steps.append(f"贴图自检 {n} 项异常" if n else "贴图自检通过")
    except Exception as exc:  # texture scan must never break the material pipeline
        print(f"[ZZZ Toon] texture scan skipped: {exc}")
        steps.append("贴图自检跳过（详见报告）")

    elapsed = time.time() - t0
    return info, steps, tex_result, elapsed


# --------------------------------------------------------------------------- model
class ZZZTOON_OT_import_model(bpy.types.Operator):
    bl_idname = "zzz_toon.import_model"
    bl_label = "导入模型"
    bl_description = "从模型目录导入角色（PMX 使用 MMD Tools；也支持 FBX / GLB / GLTF）。不会改动场景相机或灯光"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = _settings(context)
        character, _texture_check, _atmo = _modules()
        try:
            if not settings.model_dir:
                raise RuntimeError("请先选择包含 .pmx / .fbx / .glb 的模型目录")
            settings.last_status = "正在导入模型…"
            _clean_default_scene(context)
            arm = character.import_character(context, settings)
            if arm is not None:
                settings.armature = arm
            info = character.analyze_character(context, settings)
            name = info.get("name") if info else (arm.name if arm else "模型")
            settings.last_status = f"模型已导入：{name}。下一步点击「一键角色三渲二」生成材质与描边。"
            settings.last_report = str(info.get("report", "")) if info else ""
            self.report({"INFO"}, settings.last_status)
            return {"FINISHED"}
        except Exception as exc:
            return _fail(context, self, exc, "导入失败")


class ZZZTOON_OT_apply_character(bpy.types.Operator):
    bl_idname = "zzz_toon.apply_character"
    bl_label = "重新应用角色材质"
    bl_description = "仅为当前角色重新生成赛璐璐材质与描边（可重复执行）；不改场景、灯光、相机或合成器"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = _settings(context)
        try:
            info, steps, tex_result, elapsed = _prepare_character(context, self)
            n = int((tex_result or {}).get("issue_count", 0) or 0)
            settings.last_report = " / ".join(steps) + f"（{elapsed:.1f}s）"
            settings.last_status = f"角色三渲二完成：{info.get('name', '角色')}（{elapsed:.1f}s）"
            if n:
                settings.last_status += f" · 贴图自检发现 {n} 项异常，请在「贴图检查」中查看并替换"
            self.report({"INFO"}, settings.last_status)
            return {"FINISHED"}
        except Exception as exc:
            return _fail(context, self, exc, "角色材质生成失败")


class ZZZTOON_OT_one_click(bpy.types.Operator):
    bl_idname = "zzz_toon.one_click"
    bl_label = "一键角色三渲二"
    bl_description = (
        "只做角色：自动导入（如需）+ 三渲二材质 + 描边 + 可选展示姿势 + 贴图自检。"
        "不改场景、灯光、相机、世界、渲染设置或后处理；之后用你自己的相机按 F12"
    )
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = _settings(context)
        try:
            info, steps, tex_result, elapsed = _prepare_character(context, self)
            n = int((tex_result or {}).get("issue_count", 0) or 0)
            settings.last_report = " / ".join(steps) + f"（{elapsed:.1f}s）"
            settings.last_status = (
                f"完成（{elapsed:.1f}s）：{info.get('name', '角色')} 三渲二材质 + 描边。"
                "现在可用你自己的相机/灯光按 F12"
            )
            if n:
                settings.last_status += f"；贴图自检发现 {n} 项异常，见「贴图检查」"
            self.report({"INFO"}, settings.last_status)
            return {"FINISHED"}
        except Exception as exc:
            return _fail(context, self, exc, "一键角色三渲二失败")


# ------------------------------------------------------------- texture inspector
class ZZZTOON_OT_tex_scan(bpy.types.Operator):
    bl_idname = "zzz_toon.tex_scan"
    bl_label = "自检贴图（列出缺失 / 异常）"
    bl_description = "扫描角色每个部位的材质与底图：列出无贴图、贴图丢失、贴图透明区导致的黑块，并可逐项替换"
    bl_options = {"REGISTER"}

    def execute(self, context):
        settings = _settings(context)
        try:
            if not any(m.get("zzz_toon_role") == "toon" for m in bpy.data.materials):
                raise RuntimeError("还没有三渲二材质：请先点击「一键角色三渲二」")
            settings.last_status = "正在自检角色贴图…"
            res = _scan_textures(context, settings)
            entries = int(len(res.get("entries", [])))
            n = int(res.get("issue_count", 0) or 0)
            settings.last_report = str(res.get("report", ""))
            if n:
                settings.last_status = f"贴图自检：{entries} 个部位，发现 {n} 项异常（已在列表中标记 ⚠）"
            else:
                settings.last_status = f"贴图自检：{entries} 个部位，全部正常"
            self.report({"INFO"}, settings.last_status)
            return {"FINISHED"}
        except Exception as exc:
            return _fail(context, self, exc, "贴图自检失败")


def _selected_entry(settings, index):
    entries = settings.tex_entries
    n = len(entries)
    if n == 0:
        raise RuntimeError("贴图列表为空，请先点击「自检贴图」")
    idx = int(index)
    if idx < 0:
        idx = int(settings.tex_active_index)
    idx = min(max(idx, 0), n - 1)
    settings.tex_active_index = idx
    return entries[idx]


class ZZZTOON_OT_tex_replace(bpy.types.Operator):
    bl_idname = "zzz_toon.tex_replace"
    bl_label = "用所选文件替换此部位贴图"
    bl_description = "把当前选中部位的底图替换为指定图片；同时更新原 MMD 材质，重新应用材质后替换仍保留"
    bl_options = {"REGISTER", "UNDO"}

    index: IntProperty(default=-1)

    def execute(self, context):
        settings = _settings(context)
        _character, texture_check, _atmo = _modules()
        try:
            entry = _selected_entry(settings, self.index)
            raw = (settings.tex_replace_path or "").strip()
            if not raw:
                raise RuntimeError("请先在「替换贴图」中选择一张图片文件")
            path = bpy.path.abspath(raw)
            if not os.path.isfile(path):
                raise RuntimeError(f"贴图文件不存在：{path}")
            res = texture_check.replace_material_texture(context, entry.material, path, update_source=True) or {}
            if not res.get("ok", False):
                raise RuntimeError(str(res.get("message") or "替换失败"))
            mat_name = entry.material
            scan = _scan_textures(context, settings, select_material=mat_name)
            n = int(scan.get("issue_count", 0) or 0)
            settings.last_report = str(scan.get("report", ""))
            settings.last_status = (
                f"已替换 {mat_name} 的贴图 → {res.get('image', os.path.basename(path))}；"
                f"重新自检：{n} 项异常"
            )
            self.report({"INFO"}, settings.last_status)
            return {"FINISHED"}
        except Exception as exc:
            return _fail(context, self, exc, "替换贴图失败")


class ZZZTOON_OT_tex_open(bpy.types.Operator):
    bl_idname = "zzz_toon.tex_open"
    bl_label = "在图像编辑器中查看当前贴图"
    bl_description = "打开当前选中部位正在使用的贴图，方便检查/保存修改"
    bl_options = {"REGISTER"}

    index: IntProperty(default=-1)

    def execute(self, context):
        settings = _settings(context)
        try:
            entry = _selected_entry(settings, self.index)
            if not entry.image:
                raise RuntimeError("当前部位没有贴图")
            img = bpy.data.images.get(entry.image)
            if img is None:
                path = bpy.path.abspath(entry.image_path) if entry.image_path else ""
                if not path or not os.path.isfile(path):
                    raise RuntimeError("当前贴图数据块已丢失，且找不到原文件；请用「替换贴图」补图")
                img = bpy.data.images.load(path, check_existing=True)
            try:
                win = context.window_manager.windows[0]
                area = max(win.screen.areas, key=lambda a: a.width * a.height)
                area.type = "IMAGE_EDITOR"
                area.spaces.active.image = img
            except Exception:
                pass
            settings.last_status = f"已在图像编辑器打开：{img.name}"
            self.report({"INFO"}, settings.last_status)
            return {"FINISHED"}
        except Exception as exc:
            return _fail(context, self, exc, "打开贴图失败")


# ------------------------------------------------------------- scene atmosphere
class ZZZTOON_OT_atmo_apply(bpy.types.Operator):
    bl_idname = "zzz_toon.atmo_apply"
    bl_label = "应用场景氛围"
    bl_description = (
        "仅通过合成器为当前场景添加空气雾与冷青阴影/暖高光/暗部柔化；"
        "不移动、不新增模型/灯光/相机，不改分辨率与色彩管理；用户原合成器会被备份"
    )
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = _settings(context)
        _character, _texture_check, atmosphere = _modules()
        try:
            settings.last_status = "正在应用场景氛围（空气雾 + 阴影/冷暖调色）…"
            res = atmosphere.apply_atmosphere(context.scene, settings) or {}
            settings.atmo_enabled = True
            msg = str(res.get("message") or res.get("report") or "场景氛围已应用")
            settings.last_report = msg + "\n" + str(res.get("details") or "")
            settings.last_status = msg
            self.report({"INFO"}, msg)
            return {"FINISHED"}
        except Exception as exc:
            return _fail(context, self, exc, "应用场景氛围失败")


class ZZZTOON_OT_atmo_remove(bpy.types.Operator):
    bl_idname = "zzz_toon.atmo_remove"
    bl_label = "移除场景氛围并还原"
    bl_description = "移除场景氛围合成器，并还原你原来的合成器与相关开关；不会改动场景模型/灯光/相机"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = _settings(context)
        _character, _texture_check, atmosphere = _modules()
        try:
            atmosphere.remove_atmosphere(context.scene)
            settings.atmo_enabled = False
            settings.last_status = "已移除场景氛围，原合成器已还原"
            settings.last_report = ""
            self.report({"INFO"}, settings.last_status)
            return {"FINISHED"}
        except Exception as exc:
            return _fail(context, self, exc, "移除场景氛围失败")


# --------------------------------------------------------------- remove generated
class ZZZTOON_OT_remove_generated(bpy.types.Operator):
    bl_idname = "zzz_toon.remove_generated"
    bl_label = "移除生成内容"
    bl_description = (
        "移除本插件生成的角色材质/描边/自动姿势/场景氛围，并还原原始模型材质与用户合成器；"
        "不会删除你的场景、灯光或相机"
    )
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = _settings(context)
        try:
            character, _texture_check, atmosphere = _modules()
            messages = []
            try:
                if hasattr(atmosphere, "remove_atmosphere"):
                    atmosphere.remove_atmosphere(context.scene)
                    settings.atmo_enabled = False
                    messages.append("场景氛围")
            except Exception as exc:
                print(f"[ZZZ Toon] atmosphere remove skipped: {exc}")
            if hasattr(character, "remove_character_setup"):
                character.remove_character_setup(context, settings)
                messages.append("角色外观")
            pose_mod.clear_auto_pose(_armature_from_settings(context, settings))
            try:
                settings.tex_entries.clear()
                settings.tex_scanned = False
                settings.tex_issue_count = 0
                settings.tex_report = ""
            except Exception:
                pass
            settings.last_status = "已移除：" + (" / ".join(messages) or "无可移除内容")
            settings.last_report = ""
            return {"FINISHED"}
        except Exception as exc:
            return _fail(context, self, exc, "移除失败")


CLASSES = (
    ZZZTOON_OT_import_model,
    ZZZTOON_OT_apply_character,
    ZZZTOON_OT_one_click,
    ZZZTOON_OT_tex_scan,
    ZZZTOON_OT_tex_replace,
    ZZZTOON_OT_tex_open,
    ZZZTOON_OT_atmo_apply,
    ZZZTOON_OT_atmo_remove,
    ZZZTOON_OT_remove_generated,
)
