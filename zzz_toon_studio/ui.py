"""Sidebar UI for ZZZ Toon Studio v2.

Only three things live here:
  1. Character: import + one-click toon materials & outline (+ small look tweaks)
  2. Texture inspector: self-check missing/broken textures, per-part material/texture mapping
  3. Optional scene atmosphere: compositor-only air fog + cool/warm shadow grading

Scene presets, lights, cameras, framing, render settings and video output are intentionally
left to the user's own Blender workflow.
"""

import os

import bpy

from . import operators as op


def _wrap(text, width=42):
    lines = []
    for raw in str(text or "").splitlines() or [""]:
        cur = ""
        cur_w = 0
        for ch in raw:
            w = 2 if ord(ch) > 0x2E80 else 1
            if cur_w + w > width and cur:
                lines.append(cur)
                cur = ch
                cur_w = w
            else:
                cur += ch
                cur_w += w
        lines.append(cur)
    return lines


class ZZZTOON_UL_tex_entries(bpy.types.UIList):
    bl_idname = "ZZZTOON_UL_tex_entries"
    bl_label = "贴图部位"

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        bad = bool(item.issue_kind) or item.issue_face_count > 0 or ("⚠" in item.status)
        ic = "ERROR" if bad else "CHECKMARK"
        text = item.name or item.material or "?"
        if len(text) > 46:
            text = text[:45] + "…"
        layout.label(text=text, icon=ic)


class ZZZTOON_PT_main(bpy.types.Panel):
    bl_label = "ZZZ Toon · 绝区零三渲二"
    bl_idname = "ZZZTOON_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "ZZZ Toon"

    def draw(self, context):
        layout = self.layout
        s = context.scene.zzz_toon

        # ------------------------------------------------------------ 1. character
        box = layout.box()
        box.label(text="角色：三渲二材质 + 描边", icon="MATERIAL")
        box.prop(s, "model_dir", text="模型目录")
        row = box.row(align=True)
        row.operator("zzz_toon.import_model", icon="IMPORT")
        row.operator("zzz_toon.apply_character", text="重新应用材质", icon="FILE_REFRESH")
        box.separator()
        col = box.column(align=True)
        col.scale_y = 1.35
        col.operator("zzz_toon.one_click", text="一键角色三渲二", icon="SHADERFX")
        box.label(text="只处理角色：不改场景、灯光、相机、世界、后处理", icon="INFO")
        box.label(text="完成后用你自己的相机 / 灯光按 F12 出图")
        box.separator()
        box.prop(s, "armature")
        box.prop(s, "pose_mode")
        box.prop(s, "hide_props")
        sub = box.column(align=True)
        sub.label(text="外观微调（改完点「重新应用材质」）")
        sub.prop(s, "outline_strength")
        sub.prop(s, "shadow_strength")
        sub.prop(s, "rim_strength")
        sub.prop(s, "hair_highlight")

        # ------------------------------------------------------ 2. texture check
        box = layout.box()
        head = box.row(align=True)
        head.label(text="贴图检查（缺失 / 黑块 / 逐部位对照）", icon="TEXTURE")
        row = box.row(align=True)
        row.operator("zzz_toon.tex_scan", text="自检贴图", icon="VIEWZOOM")
        if s.tex_scanned:
            if s.tex_issue_count:
                row.label(text=f"⚠ {s.tex_issue_count} 项异常", icon="ERROR")
            else:
                row.label(text="全部正常", icon="CHECKMARK")
        else:
            row.label(text="尚未自检", icon="INFO")

        entries = s.tex_entries
        if len(entries) == 0:
            box.label(text="点「自检贴图」后，这里会列出每个网格/材质对应的底图。", icon="INFO")
            box.label(text="贴图缺失、图片丢失、透明区导致的黑块都会被标出。")
        else:
            box.template_list(
                "ZZZTOON_UL_tex_entries",
                "",
                s,
                "tex_entries",
                s,
                "tex_active_index",
                rows=6,
                maxrows=10,
            )
            idx = int(s.tex_active_index)
            if 0 <= idx < len(entries):
                e = entries[idx]
                detail = box.box()
                dcol = detail.column(align=True)
                dcol.label(text=f"部位网格：{e.mesh or '—'}    分类：{e.kind or '—'}")
                src = f"（原材质 {e.source_material}）" if e.source_material and e.source_material != e.material else ""
                dcol.label(text=f"当前材质：{e.material}{src}")
                dcol.label(text=f"当前贴图：{e.image or '无'}", icon="IMAGE_DATA")
                if e.image_path:
                    for line in _wrap(e.image_path, 44)[:2]:
                        dcol.label(text=line)
                dcol.label(text=f"状态：{e.status or '—'}", icon="ERROR" if (e.issue_kind or e.issue_face_count) else "CHECKMARK")
                if e.detail:
                    for line in _wrap(e.detail, 44)[:4]:
                        dcol.label(text=line)
                dcol.label(text=f"面数 {e.face_count}    异常面 {e.issue_face_count}")
                if e.uv_min or e.uv_max:
                    dcol.label(text=f"UV 范围：{e.uv_min} … {e.uv_max}")
                detail.separator()
                detail.label(text="补图 / 换图：选择新图片后点击「替换贴图」")
                row = detail.row(align=True)
                row.prop(s, "tex_replace_path", text="")
                row.operator("zzz_toon.tex_replace", text="替换贴图", icon="FILE_TICK")
                row = detail.row(align=True)
                row.operator("zzz_toon.tex_open", text="在图像编辑器查看", icon="IMAGE_EDITOR")
            box.label(text="提示：粉色手指应为「粉色皮肤 / 白手套」；若显示黑块，", icon="INFO")
            box.label(text="选中该部位→选择新贴图→替换贴图即可，重新应用材质后仍保留。")

        # -------------------------------------------------------- 3. atmosphere
        box = layout.box()
        box.label(text="场景氛围（可选，仅合成器）", icon="WORLD")
        box.label(text="只加空气雾 + 冷青阴影/暖高光/暗部柔化", icon="INFO")
        box.label(text="不改模型、灯光、相机、世界与分辨率")
        box.prop(s, "atmo_fog")
        box.prop(s, "atmo_grade")
        row = box.row(align=True)
        row.scale_y = 1.15
        row.operator("zzz_toon.atmo_apply", text="应用场景氛围", icon="SHADING_RENDERED")
        row.operator("zzz_toon.atmo_remove", text="还原", icon="LOOP_BACK")
        if s.atmo_enabled:
            box.label(text="状态：场景氛围已应用（可用「还原」恢复原合成器）", icon="CHECKMARK")
        else:
            box.label(text="状态：未应用（不影响你现有的合成器与后处理）", icon="INFO")

        # ------------------------------------------------------------- status
        box = layout.box()
        box.label(text="状态", icon="INFO")
        for line in _wrap(s.last_status, 44)[:5]:
            box.label(text=line)
        row = box.row(align=True)
        row.operator("zzz_toon.remove_generated", text="移除生成内容", icon="TRASH")
        if s.last_report:
            row.operator("zzz_toon.show_report", text="查看报告", icon="TEXT")


class ZZZTOON_OT_show_report(bpy.types.Operator):
    bl_idname = "zzz_toon.show_report"
    bl_label = "查看详细报告"
    bl_description = "把最近一次贴图自检 / 处理报告写入文本编辑器"
    bl_options = {"REGISTER"}

    def execute(self, context):
        s = context.scene.zzz_toon
        text = bpy.data.texts.get("ZZZ_Toon_Report") or bpy.data.texts.new("ZZZ_Toon_Report")
        text.clear()
        text.write(s.last_status + "\n\n" + (s.last_report or "(无详细报告)"))
        if s.tex_report:
            text.write("\n\n===== 贴图自检报告 =====\n" + s.tex_report)
        try:
            win = context.window_manager.windows[0]
            area = max(win.screen.areas, key=lambda a: a.width * a.height)
            area.type = "TEXT_EDITOR"
            area.spaces.active.text = text
        except Exception:
            pass
        s.last_status = "报告已写入文本编辑器：ZZZ_Toon_Report"
        return {"FINISHED"}


CLASSES = (ZZZTOON_UL_tex_entries, ZZZTOON_PT_main, ZZZTOON_OT_show_report)
