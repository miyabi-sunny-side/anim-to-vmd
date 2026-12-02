//! Retarget Unity Humanoid frames into standard MMD `.vmd` keyframes.
//!
//! Coordinates:
//! - Unity LH (`+X` right, `+Y` up, `+Z` forward, metres)
//! - MMD LH (`+X` left, `+Y` up, `-Z` forward, `1 MMD unit = 0.08 m`)

use crate::humanoid::{HumanBone, HumanoidFrame, decode_humanoid_frame};
use crate::math::{METRES_TO_MMD, Quat, Vec3};
use crate::unity_anim::UnityAnimClip;
use crate::vmd::{
    BoneKeyframe, DisplayIkKeyframe, IkState, LINEAR_INTERP, STEPPED_INTERP, VmdMotion,
};
use clap::ValueEnum;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum LegMode {
    /// Standard MMD foot IK (`左足ＩＫ` / `右足ＩＫ`) with `センター` root translation.
    Ik,
    /// Pure FK legs (`左足` / `左ひざ` / `左足首`) with IK explicitly disabled in VMD.
    Fk,
}

#[derive(Debug, Clone)]
pub struct RetargetConfig {
    /// Output frame rate (MMD standard is 30.0; 60.0 preserves native 60fps curves).
    pub fps: f64,
    /// Leg driving mode (`Ik` or `Fk`).
    pub leg_mode: LegMode,
    /// MMD model resting arm downward tilt in degrees (standard MMD A-pose ~30-35 deg).
    pub arm_rest_deg: f64,
    /// Standing root height of the Unity avatar in metres (used for `センター` Y offset).
    pub rest_root_y: Option<f64>,
    /// Target MMD model resting foot X half-width in metres (`左足ＩＫ` rest X).
    pub rest_foot_x: f64,
    /// Position scale multiplier from Unity metres to target MMD character scale (1.0 = native 12.5 units/m).
    pub position_scale: f64,
    /// Cut-detection threshold on hips orientation jump (degrees/frame) to emit stepped transitions.
    pub cut_threshold_deg: f64,
    /// Cut-detection threshold on root position jump (metres/frame) to emit stepped transitions.
    pub cut_pos_threshold_m: f64,
    /// Model name recorded in the VMD header (Shift-JIS, <= 20 bytes).
    pub model_name: String,
    /// Optional explicit output duration in seconds (defaults to clip `stop_time`).
    pub duration_override: Option<f64>,
    /// Whether to include finger bone tracks.
    pub include_fingers: bool,
}

impl Default for RetargetConfig {
    fn default() -> Self {
        Self {
            fps: 30.0,
            leg_mode: LegMode::Ik,
            arm_rest_deg: 33.5,
            rest_root_y: None,
            rest_foot_x: 0.0789,
            position_scale: 1.0,
            cut_threshold_deg: 25.0,
            cut_pos_threshold_m: 0.25,
            model_name: String::from("Model"),
            duration_override: None,
            include_fingers: true,
        }
    }
}

fn mmd_world_rot(frame: &HumanoidFrame, bone: HumanBone) -> Quat {
    frame
        .world_rot
        .get(&bone)
        .copied()
        .unwrap_or(Quat::IDENTITY)
        .unity_to_mmd()
}

fn local_rot_with_rest(
    parent_world: Quat,
    parent_offset: Quat,
    child_world: Quat,
    child_offset: Quat,
) -> Quat {
    let aligned_parent = (parent_world * parent_offset).normalize();
    let aligned_child = (child_world * child_offset).normalize();
    (aligned_parent.conjugate() * aligned_child).normalize()
}

struct TrackEmitter<'a> {
    prev_rot: BTreeMap<&'static str, Quat>,
    motion: &'a mut VmdMotion,
}

impl<'a> TrackEmitter<'a> {
    fn new(motion: &'a mut VmdMotion) -> Self {
        Self {
            prev_rot: BTreeMap::new(),
            motion,
        }
    }

    fn emit(&mut self, name: &'static str, frame: u32, pos: Vec3, raw_rot: Quat, cut: bool) {
        let rot = if cut {
            raw_rot.normalize()
        } else if let Some(&prev) = self.prev_rot.get(name) {
            raw_rot.normalize().align_hemisphere(prev)
        } else {
            raw_rot.normalize()
        };
        self.prev_rot.insert(name, rot);
        let mut kf = BoneKeyframe::new(name, frame, pos, rot);
        kf.interpolation = if cut { STEPPED_INTERP } else { LINEAR_INTERP };
        self.motion.bone_frames.push(kf);
    }
}

const LEFT_FINGERS: [(HumanBone, HumanBone, &str); 15] = [
    (
        HumanBone::LeftHand,
        HumanBone::LeftThumbProximal,
        "左親指０",
    ),
    (
        HumanBone::LeftThumbProximal,
        HumanBone::LeftThumbIntermediate,
        "左親指１",
    ),
    (
        HumanBone::LeftThumbIntermediate,
        HumanBone::LeftThumbDistal,
        "左親指２",
    ),
    (
        HumanBone::LeftHand,
        HumanBone::LeftIndexProximal,
        "左人指１",
    ),
    (
        HumanBone::LeftIndexProximal,
        HumanBone::LeftIndexIntermediate,
        "左人指２",
    ),
    (
        HumanBone::LeftIndexIntermediate,
        HumanBone::LeftIndexDistal,
        "左人指３",
    ),
    (
        HumanBone::LeftHand,
        HumanBone::LeftMiddleProximal,
        "左中指１",
    ),
    (
        HumanBone::LeftMiddleProximal,
        HumanBone::LeftMiddleIntermediate,
        "左中指２",
    ),
    (
        HumanBone::LeftMiddleIntermediate,
        HumanBone::LeftMiddleDistal,
        "左中指３",
    ),
    (HumanBone::LeftHand, HumanBone::LeftRingProximal, "左薬指１"),
    (
        HumanBone::LeftRingProximal,
        HumanBone::LeftRingIntermediate,
        "左薬指２",
    ),
    (
        HumanBone::LeftRingIntermediate,
        HumanBone::LeftRingDistal,
        "左薬指３",
    ),
    (
        HumanBone::LeftHand,
        HumanBone::LeftLittleProximal,
        "左小指１",
    ),
    (
        HumanBone::LeftLittleProximal,
        HumanBone::LeftLittleIntermediate,
        "左小指２",
    ),
    (
        HumanBone::LeftLittleIntermediate,
        HumanBone::LeftLittleDistal,
        "左小指３",
    ),
];

const RIGHT_FINGERS: [(HumanBone, HumanBone, &str); 15] = [
    (
        HumanBone::RightHand,
        HumanBone::RightThumbProximal,
        "右親指０",
    ),
    (
        HumanBone::RightThumbProximal,
        HumanBone::RightThumbIntermediate,
        "右親指１",
    ),
    (
        HumanBone::RightThumbIntermediate,
        HumanBone::RightThumbDistal,
        "右親指２",
    ),
    (
        HumanBone::RightHand,
        HumanBone::RightIndexProximal,
        "右人指１",
    ),
    (
        HumanBone::RightIndexProximal,
        HumanBone::RightIndexIntermediate,
        "右人指２",
    ),
    (
        HumanBone::RightIndexIntermediate,
        HumanBone::RightIndexDistal,
        "右人指３",
    ),
    (
        HumanBone::RightHand,
        HumanBone::RightMiddleProximal,
        "右中指１",
    ),
    (
        HumanBone::RightMiddleProximal,
        HumanBone::RightMiddleIntermediate,
        "右中指２",
    ),
    (
        HumanBone::RightMiddleIntermediate,
        HumanBone::RightMiddleDistal,
        "右中指３",
    ),
    (
        HumanBone::RightHand,
        HumanBone::RightRingProximal,
        "右薬指１",
    ),
    (
        HumanBone::RightRingProximal,
        HumanBone::RightRingIntermediate,
        "右薬指２",
    ),
    (
        HumanBone::RightRingIntermediate,
        HumanBone::RightRingDistal,
        "右薬指３",
    ),
    (
        HumanBone::RightHand,
        HumanBone::RightLittleProximal,
        "右小指１",
    ),
    (
        HumanBone::RightLittleProximal,
        HumanBone::RightLittleIntermediate,
        "右小指２",
    ),
    (
        HumanBone::RightLittleIntermediate,
        HumanBone::RightLittleDistal,
        "右小指３",
    ),
];

struct ArmRestOffsets {
    left: Quat,
    right: Quat,
    include_fingers: bool,
}

fn emit_arms_and_fingers(
    emitter: &mut TrackEmitter<'_>,
    fr: &HumanoidFrame,
    frame_idx: u32,
    cut: bool,
    upper_chest_mmd: Quat,
    arms: &ArmRestOffsets,
) {
    let sides = [
        (
            HumanBone::LeftShoulder,
            HumanBone::LeftUpperArm,
            HumanBone::LeftLowerArm,
            HumanBone::LeftHand,
            arms.left,
            ("左肩", "左腕", "左ひじ", "左手首"),
            &LEFT_FINGERS,
        ),
        (
            HumanBone::RightShoulder,
            HumanBone::RightUpperArm,
            HumanBone::RightLowerArm,
            HumanBone::RightHand,
            arms.right,
            ("右肩", "右腕", "右ひじ", "右手首"),
            &RIGHT_FINGERS,
        ),
    ];

    for (b_sh, b_ua, b_la, b_ha, t_arm, names, finger_table) in sides {
        let shoulder_w = mmd_world_rot(fr, b_sh);
        let upper_w = mmd_world_rot(fr, b_ua);
        let lower_w = mmd_world_rot(fr, b_la);
        let hand_w = mmd_world_rot(fr, b_ha);

        emitter.emit(
            names.0,
            frame_idx,
            Vec3::ZERO,
            local_rot_with_rest(upper_chest_mmd, Quat::IDENTITY, shoulder_w, Quat::IDENTITY),
            cut,
        );
        emitter.emit(
            names.1,
            frame_idx,
            Vec3::ZERO,
            local_rot_with_rest(shoulder_w, Quat::IDENTITY, upper_w, t_arm),
            cut,
        );
        emitter.emit(
            names.2,
            frame_idx,
            Vec3::ZERO,
            local_rot_with_rest(upper_w, t_arm, lower_w, t_arm),
            cut,
        );
        emitter.emit(
            names.3,
            frame_idx,
            Vec3::ZERO,
            local_rot_with_rest(lower_w, t_arm, hand_w, t_arm),
            cut,
        );

        if arms.include_fingers {
            for &(parent_b, child_b, mmd_name) in finger_table {
                let parent_w = mmd_world_rot(fr, parent_b);
                let child_w = mmd_world_rot(fr, child_b);
                emitter.emit(
                    mmd_name,
                    frame_idx,
                    Vec3::ZERO,
                    local_rot_with_rest(parent_w, t_arm, child_w, t_arm),
                    cut,
                );
            }
        }
    }
}

struct LegSpec {
    mode: LegMode,
    rest_foot_x: f64,
    scale: f64,
}

fn emit_legs(
    emitter: &mut TrackEmitter<'_>,
    fr: &HumanoidFrame,
    frame_idx: u32,
    cut: bool,
    hips_mmd: Quat,
    legs: &LegSpec,
) {
    let sides = [
        (
            HumanBone::LeftUpperLeg,
            HumanBone::LeftLowerLeg,
            HumanBone::LeftFoot,
            HumanBone::LeftToes,
            ("左足", "左ひざ", "左足首", "左足ＩＫ", "左足先EX"),
            fr.left_foot_pos,
            fr.left_foot_rot,
            legs.rest_foot_x,
        ),
        (
            HumanBone::RightUpperLeg,
            HumanBone::RightLowerLeg,
            HumanBone::RightFoot,
            HumanBone::RightToes,
            ("右足", "右ひざ", "右足首", "右足ＩＫ", "右足先EX"),
            fr.right_foot_pos,
            fr.right_foot_rot,
            -legs.rest_foot_x,
        ),
    ];

    for (b_ul, b_ll, b_ft, b_toes, names, foot_pos, foot_rot, side_rest_x) in sides {
        let thigh_w = mmd_world_rot(fr, b_ul);
        let shin_w = mmd_world_rot(fr, b_ll);
        let foot_w = mmd_world_rot(fr, b_ft);
        let toes_w = mmd_world_rot(fr, b_toes);

        if legs.mode == LegMode::Ik
            && let Some(fp_unity) = foot_pos
        {
            let fp_mmd = fp_unity.unity_to_mmd();
            let ik_offset = Vec3::new(fp_mmd.x - side_rest_x, fp_mmd.y, fp_mmd.z) * legs.scale;
            let ik_rot = foot_rot.map_or(foot_w, Quat::unity_to_mmd);
            emitter.emit(names.3, frame_idx, ik_offset, ik_rot, cut);
        }

        let thigh_local = (hips_mmd.conjugate() * thigh_w).normalize();
        let shin_local = (thigh_w.conjugate() * shin_w).normalize();
        let foot_local = (shin_w.conjugate() * foot_w).normalize();
        let toes_local = (foot_w.conjugate() * toes_w).normalize();
        emitter.emit(names.0, frame_idx, Vec3::ZERO, thigh_local, cut);
        emitter.emit(names.1, frame_idx, Vec3::ZERO, shin_local, cut);
        emitter.emit(names.2, frame_idx, Vec3::ZERO, foot_local, cut);
        emitter.emit(names.4, frame_idx, Vec3::ZERO, toes_local, cut);
    }
}

fn sample_frame_count(out_dur: f64, fps: f64) -> u32 {
    if !out_dur.is_finite() || !fps.is_finite() || out_dur <= 0.0 || fps <= 0.0 {
        return 1;
    }
    let steps = (out_dur * fps).round();
    if steps >= f64::from(u32::MAX - 1) {
        return u32::MAX;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let count = (steps as u32).saturating_add(1);
    count
}

/// Sample and retarget a `UnityAnimClip` into a complete `VmdMotion`.
#[must_use]
pub fn retarget_clip_to_vmd(clip: &UnityAnimClip, cfg: &RetargetConfig) -> VmdMotion {
    let src_dur = clip.duration();
    let out_dur = cfg.duration_override.unwrap_or(src_dur);
    let frame_count = sample_frame_count(out_dur, cfg.fps);

    let mut frames = Vec::with_capacity(usize::try_from(frame_count).unwrap_or(0));
    for f in 0..frame_count {
        let t_out = f64::from(f) / cfg.fps;
        let t_src = if out_dur > 1e-9 && src_dur > 1e-9 {
            clip.start_time + (t_out / out_dur) * src_dur
        } else {
            clip.start_time
        };
        frames.push(decode_humanoid_frame(clip, t_src));
    }

    retarget_frames_to_vmd(&frames, cfg)
}

/// Retarget pre-decoded `HumanoidFrame` sequence into a standard `VmdMotion`.
#[must_use]
pub fn retarget_frames_to_vmd(frames: &[HumanoidFrame], cfg: &RetargetConfig) -> VmdMotion {
    let mut motion = VmdMotion {
        model_name: cfg.model_name.clone(),
        ..Default::default()
    };
    if frames.is_empty() {
        return motion;
    }

    let rad = cfg.arm_rest_deg.to_radians();
    let arm_offsets = ArmRestOffsets {
        left: Quat::from_unit_vectors(Vec3::new(rad.cos(), -rad.sin(), 0.0), Vec3::X),
        right: Quat::from_unit_vectors(Vec3::new(-rad.cos(), -rad.sin(), 0.0), -Vec3::X),
        include_fingers: cfg.include_fingers,
    };

    let rest_root_y = cfg.rest_root_y.unwrap_or(0.9648);
    let scale = METRES_TO_MMD * cfg.position_scale;

    let mut is_cut = vec![false; frames.len()];
    for i in 1..frames.len() {
        let prev_hips = mmd_world_rot(&frames[i - 1], HumanBone::Hips);
        let cur_hips = mmd_world_rot(&frames[i], HumanBone::Hips);
        let pos_jump = frames[i - 1].root_pos.distance(frames[i].root_pos);
        if prev_hips.angle_deg(cur_hips) > cfg.cut_threshold_deg
            || pos_jump > cfg.cut_pos_threshold_m
        {
            is_cut[i] = true;
        }
    }

    let mut emitter = TrackEmitter::new(&mut motion);
    for (idx, fr) in frames.iter().enumerate() {
        let Ok(frame_idx) = u32::try_from(idx) else {
            break;
        };
        let cut = is_cut[idx];

        let root_mmd = fr.root_pos.unity_to_mmd();
        let center_offset = Vec3::new(root_mmd.x, root_mmd.y - rest_root_y, root_mmd.z) * scale;

        let hips_mmd = mmd_world_rot(fr, HumanBone::Hips);
        let spine_mmd = mmd_world_rot(fr, HumanBone::Spine);
        let uchest_mmd = mmd_world_rot(fr, HumanBone::UpperChest);
        let neck_mmd = mmd_world_rot(fr, HumanBone::Neck);
        let head_mmd = mmd_world_rot(fr, HumanBone::Head);

        emitter.emit("センター", frame_idx, center_offset, Quat::IDENTITY, cut);
        emitter.emit("下半身", frame_idx, Vec3::ZERO, hips_mmd, cut);
        emitter.emit("上半身", frame_idx, Vec3::ZERO, spine_mmd, cut);
        emitter.emit(
            "上半身2",
            frame_idx,
            Vec3::ZERO,
            (spine_mmd.conjugate() * uchest_mmd).normalize(),
            cut,
        );
        emitter.emit(
            "首",
            frame_idx,
            Vec3::ZERO,
            (uchest_mmd.conjugate() * neck_mmd).normalize(),
            cut,
        );
        emitter.emit(
            "頭",
            frame_idx,
            Vec3::ZERO,
            (neck_mmd.conjugate() * head_mmd).normalize(),
            cut,
        );

        let leg_spec = LegSpec {
            mode: cfg.leg_mode,
            rest_foot_x: cfg.rest_foot_x,
            scale,
        };
        emit_arms_and_fingers(&mut emitter, fr, frame_idx, cut, uchest_mmd, &arm_offsets);
        emit_legs(&mut emitter, fr, frame_idx, cut, hips_mmd, &leg_spec);
    }

    let ik_on = cfg.leg_mode == LegMode::Ik;
    motion.display_ik_frames.push(DisplayIkKeyframe {
        frame: 0,
        visible: true,
        ik_states: vec![
            IkState {
                bone_name: "左足ＩＫ".into(),
                enabled: ik_on,
            },
            IkState {
                bone_name: "右足ＩＫ".into(),
                enabled: ik_on,
            },
            IkState {
                bone_name: "左つま先ＩＫ".into(),
                enabled: false,
            },
            IkState {
                bone_name: "右つま先ＩＫ".into(),
                enabled: false,
            },
        ],
    });

    motion
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unity_anim::{AnimationCurve, Keyframe};

    fn const_curve(attr: &str, value: f64) -> AnimationCurve {
        AnimationCurve {
            attribute: attr.to_owned(),
            path: String::new(),
            class_id: 95,
            keyframes: vec![Keyframe {
                time: 0.0,
                value,
                in_slope: 0.0,
                out_slope: 0.0,
                tangent_mode: 0,
                weighted_mode: 0,
                in_weight: 1.0 / 3.0,
                out_weight: 1.0 / 3.0,
            }],
        }
    }

    fn hand_clip(muscles: &[(&str, f64)]) -> UnityAnimClip {
        let mut curves = BTreeMap::from([
            ("RootQ.w".into(), const_curve("RootQ.w", 1.0)),
            ("LeftHandQ.z".into(), const_curve("LeftHandQ.z", 1.0)),
            ("LeftHandQ.w".into(), const_curve("LeftHandQ.w", 0.0)),
            ("RightHandQ.w".into(), const_curve("RightHandQ.w", 1.0)),
        ]);
        for &(k, v) in muscles {
            curves.insert(k.to_owned(), const_curve(k, v));
        }
        UnityAnimClip {
            name: "FkHandTest".into(),
            source_path: "fk_hand_test.anim".into(),
            sample_rate: 60.0,
            start_time: 0.0,
            stop_time: 0.0,
            loop_time: false,
            total_keyframes: curves.len(),
            curves,
        }
    }

    struct HandFkResult {
        wrist: Vec3,
        idx1: Vec3,
        mid1: Vec3,
        rng1: Vec3,
        lit1: Vec3,
        thumb_tip: Vec3,
        idx_tip: Vec3,
        mid_tip: Vec3,
        rng_tip: Vec3,
        lit_tip: Vec3,
        palm_normal: Vec3,
    }

    // Real PMX A-pose left-hand bone rest coordinates (metres, MMD LH: +X left, +Y up, -Z front)
    // relative to 左手首; right hand is its exact X-mirror.
    fn eval_hand_fk(motion: &VmdMotion, left: bool) -> HandFkResult {
        let sx = if left { 1.0 } else { -1.0 };
        let prefix = if left { "左" } else { "右" };
        let pt = |px: f64, py: f64, pz: f64| Vec3::new(sx * px, py, pz);

        let rot_of = |suffix: &str| -> Quat {
            let name = format!("{prefix}{suffix}");
            motion
                .bone_frames
                .iter()
                .find(|kf| kf.frame == 0 && kf.bone_name == name)
                .map_or(Quat::IDENTITY, |kf| {
                    let [qx, qy, qz, qw] = kf.rotation;
                    Quat::new(f64::from(qx), f64::from(qy), f64::from(qz), f64::from(qw))
                })
        };

        let eval_chain = |h0: Vec3, h1: Vec3, h2: Vec3, t2: Vec3, n0: &str, n1: &str, n2: &str| {
            let q0 = rot_of(n0);
            let q1 = (q0 * rot_of(n1)).normalize();
            let q2 = (q1 * rot_of(n2)).normalize();
            let p0 = h0;
            let p1 = p0 + q0.rotate_vec(h1 - h0);
            let p2 = p1 + q1.rotate_vec(h2 - h1);
            let tip = p2 + q2.rotate_vec(t2 - h2);
            (p0, tip)
        };

        let (_, thumb_tip) = eval_chain(
            pt(0.01148, -0.01529, -0.02014),
            pt(0.02150, -0.03529, -0.03244),
            pt(0.03156, -0.05064, -0.04025),
            pt(0.04499, -0.07006, -0.04824),
            "親指０",
            "親指１",
            "親指２",
        );
        let (idx1, idx_tip) = eval_chain(
            pt(0.05872, -0.04358, -0.01904),
            pt(0.07808, -0.05820, -0.01905),
            pt(0.09123, -0.06925, -0.01906),
            pt(0.10769, -0.08252, -0.01905),
            "人指１",
            "人指２",
            "人指３",
        );
        let (mid1, mid_tip) = eval_chain(
            pt(0.06009, -0.04217, -0.00369),
            pt(0.08048, -0.05826, -0.00369),
            pt(0.09435, -0.06972, -0.00369),
            pt(0.11303, -0.08522, -0.00369),
            "中指１",
            "中指２",
            "中指３",
        );
        let (rng1, rng_tip) = eval_chain(
            pt(0.05696, -0.04408, 0.01136),
            pt(0.07520, -0.05922, 0.01108),
            pt(0.08861, -0.07101, 0.01122),
            pt(0.10483, -0.08516, 0.01136),
            "薬指１",
            "薬指２",
            "薬指３",
        );
        let (lit1, lit_tip) = eval_chain(
            pt(0.05125, -0.04475, 0.02444),
            pt(0.06625, -0.05863, 0.02444),
            pt(0.07669, -0.06698, 0.02444),
            pt(0.08840, -0.07739, 0.02444),
            "小指１",
            "小指２",
            "小指３",
        );

        // In MMD A-pose rest, palm faces downward-inward: (-sin(33.5), -cos(33.5), 0) for left.
        let a = 33.5_f64.to_radians();
        let palm_normal = Vec3::new(-sx * a.sin(), -a.cos(), 0.0).normalize();

        HandFkResult {
            wrist: Vec3::ZERO,
            idx1,
            mid1,
            rng1,
            lit1,
            thumb_tip,
            idx_tip,
            mid_tip,
            rng_tip,
            lit_tip,
            palm_normal,
        }
    }

    fn build_open_hand_clip(spread: f64) -> UnityAnimClip {
        let mut owned = Vec::new();
        for side in ["LeftHand", "RightHand"] {
            for fg in ["Index", "Middle", "Ring", "Little"] {
                owned.push((format!("{side}.{fg}.1 Stretched"), 0.80));
                owned.push((format!("{side}.{fg}.2 Stretched"), 0.85));
                owned.push((format!("{side}.{fg}.3 Stretched"), 0.90));
                owned.push((format!("{side}.{fg}.Spread"), spread));
            }
            owned.push((format!("{side}.Thumb.1 Stretched"), -1.15));
            owned.push((format!("{side}.Thumb.Spread"), 0.80));
            owned.push((format!("{side}.Thumb.2 Stretched"), 0.15));
            owned.push((format!("{side}.Thumb.3 Stretched"), 0.90));
        }
        let pairs: Vec<(&str, f64)> = owned.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        hand_clip(&pairs)
    }

    #[test]
    fn open_hand_vmd_fk_projects_thumb_outward_and_spreads_fingers_monotonically() {
        let cfg = RetargetConfig::default();
        let narrow = retarget_clip_to_vmd(&build_open_hand_clip(-0.80), &cfg);
        let wide = retarget_clip_to_vmd(&build_open_hand_clip(0.80), &cfg);

        for left in [true, false] {
            let side = if left { "left" } else { "right" };
            let fk_narrow = eval_hand_fk(&narrow, left);
            let fk_wide = eval_hand_fk(&wide, left);

            for (label, fk) in [("narrow", &fk_narrow), ("wide", &fk_wide)] {
                let radial_out = (fk.idx1 - fk.lit1).normalize();
                let palm_fwd = (fk.mid1 - fk.wrist).normalize();

                // Open thumb MUST protrude strictly past the index knuckle toward the thumb/radial side
                // (never tucked inward across the palm!).
                let thumb_radial = (fk.thumb_tip - fk.idx1).dot(radial_out);
                assert!(
                    thumb_radial > 0.030,
                    "{side} {label}: open thumb tucked inward (radial={:.1} mm <= 30 mm)",
                    thumb_radial * 1000.0
                );
                let thumb_idx_dist = fk.thumb_tip.distance(fk.idx_tip);
                assert!(
                    thumb_idx_dist > 0.060,
                    "{side} {label}: open thumb too close to index tip ({:.1} mm)",
                    thumb_idx_dist * 1000.0
                );

                // All 4 extended fingers must point forward and stay strictly ordered without crossing.
                for (name, knuck, tip) in [
                    ("index", fk.idx1, fk.idx_tip),
                    ("middle", fk.mid1, fk.mid_tip),
                    ("ring", fk.rng1, fk.rng_tip),
                    ("little", fk.lit1, fk.lit_tip),
                ] {
                    assert!(
                        (tip - knuck).dot(palm_fwd) > 0.030,
                        "{side} {label} {name} not extended forward"
                    );
                }
                let tips = [fk.idx_tip, fk.mid_tip, fk.rng_tip, fk.lit_tip];
                for k in 0..3 {
                    let sep = (tips[k] - tips[k + 1]).dot(radial_out);
                    assert!(
                        sep > 0.008,
                        "{side} {label}: adjacent fingers {k}/{} crossed or pinched (sep={:.1} mm)",
                        k + 1,
                        sep * 1000.0
                    );
                }
            }

            // Positive Spread (+0.80 vs -0.80) MUST widen ALL adjacent finger-tip gaps (catches sign inversions!).
            let d_im_narrow = fk_narrow.idx_tip.distance(fk_narrow.mid_tip);
            let d_im_wide = fk_wide.idx_tip.distance(fk_wide.mid_tip);
            let d_mr_narrow = fk_narrow.mid_tip.distance(fk_narrow.rng_tip);
            let d_mr_wide = fk_wide.mid_tip.distance(fk_wide.rng_tip);
            let d_rl_narrow = fk_narrow.rng_tip.distance(fk_narrow.lit_tip);
            let d_rl_wide = fk_wide.rng_tip.distance(fk_wide.lit_tip);
            assert!(
                d_im_wide > d_im_narrow + 0.005,
                "{side}: Index-Middle spread failed to widen ({:.1} -> {:.1} mm)",
                d_im_narrow * 1000.0,
                d_im_wide * 1000.0
            );
            assert!(
                d_mr_wide > d_mr_narrow + 0.003,
                "{side}: Middle-Ring spread failed to widen ({:.1} -> {:.1} mm)",
                d_mr_narrow * 1000.0,
                d_mr_wide * 1000.0
            );
            assert!(
                d_rl_wide > d_rl_narrow + 0.005,
                "{side}: Ring-Little spread failed to widen ({:.1} -> {:.1} mm)",
                d_rl_narrow * 1000.0,
                d_rl_wide * 1000.0
            );
        }
    }

    #[test]
    fn closed_fist_vmd_fk_curls_fingers_into_palm_and_wraps_thumb_inward() {
        let mut owned = Vec::new();
        for side in ["LeftHand", "RightHand"] {
            for fg in ["Index", "Middle", "Ring", "Little"] {
                owned.push((format!("{side}.{fg}.1 Stretched"), -0.95));
                owned.push((format!("{side}.{fg}.2 Stretched"), -1.45));
                owned.push((format!("{side}.{fg}.3 Stretched"), -0.40));
                owned.push((format!("{side}.{fg}.Spread"), -0.50));
            }
            owned.push((format!("{side}.Thumb.1 Stretched"), -1.12));
            owned.push((format!("{side}.Thumb.Spread"), -0.66));
            owned.push((format!("{side}.Thumb.2 Stretched"), -0.37));
            owned.push((format!("{side}.Thumb.3 Stretched"), -1.45));
        }
        let pairs: Vec<(&str, f64)> = owned.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        let cfg = RetargetConfig::default();
        let fist = retarget_clip_to_vmd(&hand_clip(&pairs), &cfg);
        let open = retarget_clip_to_vmd(&build_open_hand_clip(0.50), &cfg);

        for left in [true, false] {
            let side = if left { "left" } else { "right" };
            let fk_fist = eval_hand_fk(&fist, left);
            let fk_open = eval_hand_fk(&open, left);
            let radial_out = (fk_fist.idx1 - fk_fist.lit1).normalize();

            // All 4 fingertips must curl strictly onto the palm side and pull in close to knuckles.
            for (name, knuck, tip) in [
                ("index", fk_fist.idx1, fk_fist.idx_tip),
                ("middle", fk_fist.mid1, fk_fist.mid_tip),
                ("ring", fk_fist.rng1, fk_fist.rng_tip),
                ("little", fk_fist.lit1, fk_fist.lit_tip),
            ] {
                let palm_side = (tip - knuck).dot(fk_fist.palm_normal);
                let dist = tip.distance(knuck);
                assert!(
                    palm_side > 0.005,
                    "{side} fist {name} bent backward instead of curling into palm ({:.1} mm)",
                    palm_side * 1000.0
                );
                assert!(
                    dist < 0.045,
                    "{side} fist {name} failed to curl tightly (dist={:.1} mm)",
                    dist * 1000.0
                );
            }

            // Closed-fist thumb tip wraps inward across the fingers (> 35 mm more inward than open hand).
            let open_radial = (fk_open.thumb_tip - fk_open.idx1).dot(radial_out);
            let fist_radial = (fk_fist.thumb_tip - fk_fist.idx1).dot(radial_out);
            assert!(
                fist_radial < open_radial - 0.035,
                "{side} fist thumb did not wrap inward (open={:.1} mm, fist={:.1} mm)",
                open_radial * 1000.0,
                fist_radial * 1000.0
            );
        }
    }
}
