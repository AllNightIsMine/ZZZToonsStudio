"""Optional relaxed showcase pose for untouched MMD-style armatures.

Only MMD humanoid bones are touched (腕/ひじ/手首/頭).  The pose is applied only when:
  * the armature exposes the expected bones,
  * the rest pose is a wide T/A pose (arms mostly horizontal),
  * the user has not already posed the armature (all target channels at rest),
  * no action is assigned.
This keeps the feature safe for arbitrary FBX/GLB or hand-posed characters.
"""

import math

import bpy
from mathutils import Matrix

# Ordered list of world-space rotations: (bone, axis, degrees).  Applying parent bones
# first lets children (elbows, wrists) inherit the upper-arm rotation.
_WAVE_POSE = (
    ("腕.L", "Y", -55.0),
    ("ひじ.L", "Y", -55.0),
    ("手首.L", "Y", -15.0),
    ("腕.R", "Y", -12.0),
    ("ひじ.R", "Y", -95.0),
    ("手首.R", "Y", 20.0),
    ("頭", "Y", -4.0),
    ("頭", "X", -2.0),
)
_REQUIRED = ("腕.L", "腕.R", "ひじ.L", "ひじ.R", "手首.L", "手首.R", "頭")
_POSE_KEY = "zzz_toon_auto_pose"


def _is_rest(armature):
    for name in _REQUIRED:
        pb = armature.pose.bones.get(name)
        if pb is None:
            return False
        mb = pb.matrix_basis
        ident = Matrix.Identity(4)
        if any(abs(mb[i][j] - ident[i][j]) > 1e-5 for i in range(4) for j in range(4)):
            return False
    return True


def _arms_wide(armature):
    """True when the rest upper arms extend more sideways than downward."""
    bone = armature.data.bones.get("腕.L")
    if bone is None:
        return False
    dx = abs(bone.tail_local.x - bone.head_local.x)
    dz = abs(bone.tail_local.z - bone.head_local.z)
    return dx > 0.12 and dx > dz * 0.8


def _rotate_world(armature, bone_name, axis, degrees):
    pb = armature.pose.bones.get(bone_name)
    if pb is None:
        return
    head = pb.head.copy()
    rot = Matrix.Rotation(math.radians(degrees), 4, axis)
    pb.matrix = Matrix.Translation(head) @ rot @ Matrix.Translation(-head) @ pb.matrix
    bpy.context.view_layer.update()


def apply_pose(context, armature, mode="NATURAL"):
    """Apply (or restore) the optional showcase pose.  Returns a short status string or ''."""
    if armature is None or getattr(armature, "type", None) != "ARMATURE":
        return ""
    try:
        applied = bool(armature.get(_POSE_KEY))
        if mode == "KEEP":
            if applied:
                for name in _REQUIRED:
                    pb = armature.pose.bones.get(name)
                    if pb is not None:
                        pb.matrix_basis = Matrix.Identity(4)
                bpy.context.view_layer.update()
                try:
                    del armature[_POSE_KEY]
                except Exception:
                    pass
                return "已恢复角色原始姿势"
            return ""
        if mode != "NATURAL" or applied:
            return ""
        ad = armature.animation_data
        if ad is not None and ad.action is not None:
            return ""
        if ad is not None and any(len(track.strips) > 0 for track in ad.nla_tracks):
            return ""
        if not all(armature.pose.bones.get(n) is not None for n in _REQUIRED):
            return ""
        if not _is_rest(armature) or not _arms_wide(armature):
            return ""
        for name, axis, deg in _WAVE_POSE:
            _rotate_world(armature, name, axis, deg)
        armature[_POSE_KEY] = "NATURAL"
        return "已应用自然站姿（可切换为保持原姿势并重新搭建恢复）"
    except Exception as exc:  # never let cosmetic posing break the render pipeline
        print(f"[ZZZ Toon] pose skipped: {exc}")
        return ""


def clear_auto_pose(armature):
    if armature is None or getattr(armature, "type", None) != "ARMATURE":
        return
    try:
        if armature.get(_POSE_KEY):
            for name in _REQUIRED:
                pb = armature.pose.bones.get(name)
                if pb is not None:
                    pb.matrix_basis = Matrix.Identity(4)
            bpy.context.view_layer.update()
            del armature[_POSE_KEY]
    except Exception:
        pass
