"""ZZZ Toon Studio v2 - character toon materials & outlines (+ optional scene atmosphere).

Scope (by user request):
  * ONE-TOOL character look: import/open character + ZZZ-style cel shaders + anti-shell outline
  * Texture self-check / per-part material-texture inspector & texture replacement
  * OPTIONAL scene atmosphere: compositor-only air fog + cool-shadow / warm-highlight grading
The add-on does NOT create or move scene models, lights or cameras, and does NOT override
render resolution, colour management or the user's own post-processing / video workflow.

Modules:
  props.py          scene settings (Scene.zzz_toon) with texture rows & atmosphere params
  character.py      import, character detection, cel shaders, outlines (from v1)
  pose.py           optional auto showcase pose (skipped for actions/NLA)
  texture_check.py  per-part texture scan / missing-texture detection / replacement
  atmosphere.py     optional compositor-only scene atmosphere with backup & restore
  operators.py      model import / one-click character / texture scan & replace / atmosphere / remove
  ui.py             3D View sidebar (N > ZZZ Toon)
"""

bl_info = {
    "name": "ZZZ Toon Studio · 绝区零三渲二",
    "author": "ZZZ Toon Studio",
    "version": (2, 0, 0),
    "blender": (5, 2, 0),
    "location": "3D View > Sidebar (N) > ZZZ Toon",
    "description": "绝区零风格角色三渲二材质与描边（一键，不改场景/灯光/相机）；贴图自检与逐部位贴图替换；可选合成器场景氛围（空气雾 + 冷青阴影/暖高光）",
    "category": "Render",
}

import sys

if "bpy" in locals():
    import importlib

    for _name in ("props", "pose", "character", "texture_check", "atmosphere", "operators", "ui"):
        _mod = sys.modules.get(f"{__name__}.{_name}")
        if _mod is not None:
            try:
                importlib.reload(_mod)
            except Exception as exc:  # pragma: no cover - reload diagnostics only
                print(f"[ZZZ Toon] reload {_name} failed: {exc}")
else:
    import bpy

from . import props


def _class_list():
    classes = [props.ZZZToonTexEntry, props.ZZZToonSettings]
    for mod_name in ("operators", "ui"):
        mod = sys.modules.get(f"{__name__}.{mod_name}")
        if mod is None:
            try:
                mod = __import__(f"{__name__}.{mod_name}", fromlist=["CLASSES"])
            except Exception as exc:
                print(f"[ZZZ Toon] cannot import {mod_name}: {exc}")
                continue
        classes.extend(getattr(mod, "CLASSES", ()))
    return classes


def register():
    registered = []
    for cls in _class_list():
        try:
            bpy.utils.register_class(cls)
            registered.append(cls)
        except Exception as exc:
            print(f"[ZZZ Toon] register {cls.__name__} failed: {exc}")
    try:
        bpy.types.Scene.zzz_toon = bpy.props.PointerProperty(type=props.ZZZToonSettings)
    except Exception as exc:
        print(f"[ZZZ Toon] register scene property failed: {exc}")
    print("[ZZZ Toon] registered v2")


def unregister():
    if hasattr(bpy.types.Scene, "zzz_toon"):
        del bpy.types.Scene.zzz_toon
    for cls in reversed(_class_list()):
        try:
            bpy.utils.unregister_class(cls)
        except Exception as exc:
            print(f"[ZZZ Toon] unregister {cls.__name__} failed: {exc}")
    print("[ZZZ Toon] unregistered")
