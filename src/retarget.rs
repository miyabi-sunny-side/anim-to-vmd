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
