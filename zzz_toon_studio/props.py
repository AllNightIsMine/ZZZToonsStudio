"""Property definitions for ZZZ Toon Studio v2 (character-only toon + optional scene atmosphere)."""

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)


class ZZZToonTexEntry(bpy.types.PropertyGroup):
    """One row in the texture inspector: a character part -> material -> base texture."""

    name: StringProperty(name="显示名", default="")
    material: StringProperty(name="ZZZ 材质", default="")
    source_material: StringProperty(name="原 MMD 材质", default="")
    mesh: StringProperty(name="网格", default="")
    image: StringProperty(name="当前贴图", default="")
    image_path: StringProperty(name="贴图路径", default="")
    kind: StringProperty(name="分类", default="")
    status: StringProperty(name="状态", default="")
    face_count: IntProperty(name="面数", default=0)
    issue_face_count: IntProperty(name="异常面数", default=0)
    issue_kind: StringProperty(name="异常类型", default="")
    detail: StringProperty(name="说明", default="")
    uv_min: StringProperty(name="UV 起点", default="")
    uv_max: StringProperty(name="UV 终点", default="")


class ZZZToonSettings(bpy.types.PropertyGroup):
    # ------------------------------------------------------------------ model
    model_dir: StringProperty(
        name="模型目录",
        description="包含 .pmx / .fbx / .glb 模型的文件夹，贴图可在同目录或 tex/spa 子目录",
        subtype="DIR_PATH",
        default="",
    )
    armature: PointerProperty(
        name="角色骨架",
        description="目标角色骨架；留空自动识别选中/场景中的角色",
        type=bpy.types.Object,
    )

    # -------------------------------------------------------------- character
    outline_strength: FloatProperty(
        name="描边强度",
        description="角色反壳描边粗细倍率",
        default=1.0,
        min=0.0,
        max=3.0,
        soft_max=2.0,
        step=5,
    )
    shadow_strength: FloatProperty(
        name="赛璐璐阴影",
        description="阴影色深浅（越大越有 ZZZ 式硬边明暗对比）",
        default=1.0,
        min=0.0,
        max=2.0,
        soft_max=1.6,
        step=5,
    )
    rim_strength: FloatProperty(
        name="轮廓光",
        description="角色边缘轮廓光强度",
        default=1.0,
        min=0.0,
        max=2.5,
        soft_max=1.8,
        step=5,
    )
    hair_highlight: FloatProperty(
        name="发丝高光",
        description="头发天使环高光强度",
        default=1.0,
        min=0.0,
        max=2.0,
        soft_max=1.5,
        step=5,
    )
    hide_props: BoolProperty(
        name="隐藏刚体/发丝高光壳",
        description="隐藏 MMD 物理刚体与 MMD 高光叠加壳，避免穿帮（不影响 MMD Tools 物理）",
        default=True,
    )
    pose_mode: EnumProperty(
        name="展示姿势",
        description="仅对未摆姿势且无动作的 MMD 类 T/A Pose 骨架生效；已有动作、NLA 或手动摆姿的角色保持原样",
        items=(
            ("NATURAL", "自然站姿（挥手/叉腰）", "自动把水平展开的 MMD 手臂摆成自然展示姿势；可切回保持原姿势恢复"),
            ("KEEP", "保持原姿势", "不改动角色骨架，使用模型/动作当前姿势；做 MMD 动画时推荐"),
        ),
        default="NATURAL",
    )

    # ------------------------------------------------------- texture inspector
    tex_entries: CollectionProperty(type=ZZZToonTexEntry)
    tex_active_index: IntProperty(
        name="当前部位",
        description="在下方列表选中的部位（材质）",
        default=0,
        min=0,
    )
    tex_replace_path: StringProperty(
        name="替换贴图",
        description="选择一张新的贴图文件，用于替换当前选中部位的底图",
        subtype="FILE_PATH",
        default="",
    )
    tex_scanned: BoolProperty(name="已自检", default=False)
    tex_issue_count: IntProperty(name="异常数", default=0)
    tex_report: StringProperty(name="贴图自检报告", default="")

    # ------------------------------------------------------- scene atmosphere
    atmo_enabled: BoolProperty(
        name="场景氛围",
        description="可选：仅通过合成器为当前场景添加空气雾、冷青阴影/暖高光与暗部柔化；不移动任何模型、灯光、相机",
        default=False,
    )
    atmo_fog: FloatProperty(
        name="空气雾",
        description="远景空气雾强度（0 关闭，1 最强）",
        default=0.35,
        min=0.0,
        max=1.0,
        soft_max=1.0,
        step=5,
    )
    atmo_grade: FloatProperty(
        name="阴影 / 冷暖调色",
        description="冷青阴影 + 暖高光 + 暗部提亮的强度（0 关闭，1 最强）",
        default=0.5,
        min=0.0,
        max=1.0,
        soft_max=1.0,
        step=5,
    )

    # ----------------------------------------------------------------- status
    last_status: StringProperty(name="状态", default="就绪：选择模型目录 → 导入模型 → 一键角色三渲二")
    last_report: StringProperty(name="详细报告", default="")
