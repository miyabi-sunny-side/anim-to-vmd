//! Pure-Rust Unity Humanoid (`MuscleClip`) decoder.
//!
//! Decodes Unity Humanoid `.anim` float curves (`RootT/Q`, `LeftFootT/Q`, `RightFootT/Q`,
//! `LeftHandT/Q`, `RightHandT/Q`, and all 95 `HumanTrait` body/finger muscle curves) into
//! Unity LH world-space bone orientations without any Unity runtime dependency.

use crate::math::{Quat, Vec3};
use crate::unity_anim::UnityAnimClip;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

const DEG: f64 = std::f64::consts::PI / 180.0;

fn q_spine_rest() -> Quat {
    Quat::from_basis(Vec3::Y, Vec3::Z, Vec3::X)
}

fn q_larm_rest() -> Quat {
    Quat::from_basis(-Vec3::X, -Vec3::Y, Vec3::Z)
}

fn q_rarm_rest() -> Quat {
    Quat::from_basis(Vec3::X, Vec3::Y, Vec3::Z)
}

fn q_leg_rest() -> Quat {
    Quat::from_basis(-Vec3::Y, -Vec3::Z, Vec3::X)
}

/// Unity `HumanLimit` default `(center_deg, neg_range_deg, pos_range_deg)`.
///
/// For normalized muscle `m`:
/// - `m >= 0.0` maps to `center + m * pos_range`
/// - `m <  0.0` maps to `center + m * neg_range`
#[must_use]
pub fn muscle_limit_spec(key: &str) -> (f64, f64, f64) {
    match key {
        "Spine Front-Back"
        | "Spine Left-Right"
        | "Spine Twist Left-Right"
        | "Chest Front-Back"
        | "Chest Left-Right"
        | "Chest Twist Left-Right"
        | "Neck Nod Down-Up"
        | "Neck Tilt Left-Right"
        | "Neck Turn Left-Right"
        | "Head Nod Down-Up"
        | "Head Tilt Left-Right"
        | "Head Turn Left-Right"
        | "Hand In-Out" => (0.0, 40.0, 40.0),
        "UpperChest Front-Back"
        | "UpperChest Left-Right"
        | "UpperChest Twist Left-Right"
        | "Finger.Spread"
        | "Index.Spread"
        | "Little.Spread"
        | "Thumb.1 Stretched" => (0.0, 20.0, 20.0),
        "Middle.Spread" | "Ring.Spread" => (0.0, 7.5, 7.5),
        "Shoulder Down-Up" => (0.0, 15.0, 30.0),
        "Shoulder Front-Back" => (0.0, 15.0, 15.0),
        "Arm Down-Up" | "Arm Front-Back" => (-20.0, 80.0, 80.0),
        "Arm Twist In-Out" | "Forearm Twist In-Out" | "Lower Leg Twist In-Out" => (0.0, 90.0, 90.0),
        "Forearm Stretch" | "Lower Leg Stretch" => (-80.0, 80.0, 80.0),
        "Hand Down-Up" => (0.0, 80.0, 80.0),
        "Upper Leg Front-Back" => (-20.0, 80.0, 40.0),
        "Upper Leg In-Out" | "Upper Leg Twist In-Out" => (0.0, 60.0, 60.0),
        "Foot Up-Down" | "Toes Up-Down" => (0.0, 50.0, 50.0),
        "Foot Twist In-Out" => (0.0, 30.0, 30.0),
        "Finger.1 Stretched" => (-30.0, 50.0, 50.0),
        "Finger.2 Stretched" | "Finger.3 Stretched" => (-45.0, 45.0, 45.0),
        "Thumb.Spread" => (0.0, 35.0, 38.0),
        "Thumb.2 Stretched" | "Thumb.3 Stretched" => (-15.0, 25.0, 20.0),
        _ => (0.0, 45.0, 45.0),
    }
}

/// Unity `HumanTrait` default muscle limits `(min_deg, max_deg)`.
#[must_use]
pub fn muscle_limits(key: &str) -> (f64, f64) {
    let (center, neg_range, pos_range) = muscle_limit_spec(key);
    (center - neg_range, center + pos_range)
}

/// Convert a normalized Unity muscle value (`-1..+1`) to degrees.
#[must_use]
pub fn muscle_to_deg(key: &str, m: f64) -> f64 {
    let (center, neg_range, pos_range) = muscle_limit_spec(key);
    if m >= 0.0 {
        center + m * pos_range
    } else {
        center + m * neg_range
    }
}

fn spine_q(tw_deg: f64, lr_deg: f64, fb_deg: f64) -> Quat {
    let rest = q_spine_rest();
    let local = Quat::from_swing_twist_xyz(tw_deg * DEG, lr_deg * DEG, fb_deg * DEG);
    (rest * local * rest.conjugate()).normalize()
}

/// Canonical Unity Humanoid bone identifier (`HumanBodyBones`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum HumanBone {
    Hips,
    Spine,
    Chest,
    UpperChest,
    Neck,
    Head,
    LeftShoulder,
    LeftUpperArm,
    LeftLowerArm,
    LeftHand,
    RightShoulder,
    RightUpperArm,
    RightLowerArm,
    RightHand,
    LeftUpperLeg,
    LeftLowerLeg,
    LeftFoot,
    LeftToes,
    RightUpperLeg,
    RightLowerLeg,
    RightFoot,
    RightToes,
    LeftThumbProximal,
    LeftThumbIntermediate,
    LeftThumbDistal,
    LeftIndexProximal,
    LeftIndexIntermediate,
    LeftIndexDistal,
    LeftMiddleProximal,
    LeftMiddleIntermediate,
    LeftMiddleDistal,
    LeftRingProximal,
    LeftRingIntermediate,
    LeftRingDistal,
    LeftLittleProximal,
    LeftLittleIntermediate,
    LeftLittleDistal,
    RightThumbProximal,
    RightThumbIntermediate,
    RightThumbDistal,
    RightIndexProximal,
    RightIndexIntermediate,
    RightIndexDistal,
    RightMiddleProximal,
    RightMiddleIntermediate,
    RightMiddleDistal,
    RightRingProximal,
    RightRingIntermediate,
    RightRingDistal,
    RightLittleProximal,
    RightLittleIntermediate,
    RightLittleDistal,
}

impl HumanBone {
    /// Canonical Unity `HumanBodyBones` enum name.
    #[must_use]
    pub const fn unity_name(self) -> &'static str {
        match self {
            Self::Hips => "Hips",
            Self::Spine => "Spine",
            Self::Chest => "Chest",
            Self::UpperChest => "UpperChest",
            Self::Neck => "Neck",
            Self::Head => "Head",
            Self::LeftShoulder => "LeftShoulder",
            Self::LeftUpperArm => "LeftUpperArm",
            Self::LeftLowerArm => "LeftLowerArm",
            Self::LeftHand => "LeftHand",
            Self::RightShoulder => "RightShoulder",
            Self::RightUpperArm => "RightUpperArm",
            Self::RightLowerArm => "RightLowerArm",
            Self::RightHand => "RightHand",
            Self::LeftUpperLeg => "LeftUpperLeg",
            Self::LeftLowerLeg => "LeftLowerLeg",
            Self::LeftFoot => "LeftFoot",
            Self::LeftToes => "LeftToes",
            Self::RightUpperLeg => "RightUpperLeg",
            Self::RightLowerLeg => "RightLowerLeg",
            Self::RightFoot => "RightFoot",
            Self::RightToes => "RightToes",
            Self::LeftThumbProximal => "LeftThumbProximal",
            Self::LeftThumbIntermediate => "LeftThumbIntermediate",
            Self::LeftThumbDistal => "LeftThumbDistal",
            Self::LeftIndexProximal => "LeftIndexProximal",
            Self::LeftIndexIntermediate => "LeftIndexIntermediate",
            Self::LeftIndexDistal => "LeftIndexDistal",
            Self::LeftMiddleProximal => "LeftMiddleProximal",
            Self::LeftMiddleIntermediate => "LeftMiddleIntermediate",
            Self::LeftMiddleDistal => "LeftMiddleDistal",
            Self::LeftRingProximal => "LeftRingProximal",
            Self::LeftRingIntermediate => "LeftRingIntermediate",
            Self::LeftRingDistal => "LeftRingDistal",
            Self::LeftLittleProximal => "LeftLittleProximal",
            Self::LeftLittleIntermediate => "LeftLittleIntermediate",
            Self::LeftLittleDistal => "LeftLittleDistal",
            Self::RightThumbProximal => "RightThumbProximal",
            Self::RightThumbIntermediate => "RightThumbIntermediate",
            Self::RightThumbDistal => "RightThumbDistal",
            Self::RightIndexProximal => "RightIndexProximal",
            Self::RightIndexIntermediate => "RightIndexIntermediate",
            Self::RightIndexDistal => "RightIndexDistal",
            Self::RightMiddleProximal => "RightMiddleProximal",
            Self::RightMiddleIntermediate => "RightMiddleIntermediate",
            Self::RightMiddleDistal => "RightMiddleDistal",
            Self::RightRingProximal => "RightRingProximal",
            Self::RightRingIntermediate => "RightRingIntermediate",
            Self::RightRingDistal => "RightRingDistal",
            Self::RightLittleProximal => "RightLittleProximal",
            Self::RightLittleIntermediate => "RightLittleIntermediate",
            Self::RightLittleDistal => "RightLittleDistal",
        }
    }
}

/// Decoded Unity Humanoid pose at one instant in time (Unity LH world coordinates, metres).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HumanoidFrame {
    pub time: f64,
    pub root_pos: Vec3,
    pub root_rot: Quat,
    pub world_rot: BTreeMap<HumanBone, Quat>,
    pub left_foot_pos: Option<Vec3>,
    pub left_foot_rot: Option<Quat>,
    pub right_foot_pos: Option<Vec3>,
    pub right_foot_rot: Option<Quat>,
    pub left_hand_pos: Option<Vec3>,
    pub left_hand_rot: Option<Quat>,
    pub right_hand_pos: Option<Vec3>,
    pub right_hand_rot: Option<Quat>,
    pub blend_shapes: BTreeMap<String, f64>,
}

fn decode_torso(
    clip: &UnityAnimClip,
    t: f64,
    root_rot: Quat,
    world_rot: &mut BTreeMap<HumanBone, Quat>,
) -> (Quat, Quat) {
    let g = |k: &str| clip.eval(k, t);

    let spine_twist = muscle_to_deg("Spine Twist Left-Right", g("Spine Twist Left-Right"));
    let spine_roll = muscle_to_deg("Spine Left-Right", g("Spine Left-Right"));
    let spine_bend = muscle_to_deg("Spine Front-Back", g("Spine Front-Back"));

    let chest_twist = muscle_to_deg("Chest Twist Left-Right", g("Chest Twist Left-Right"));
    let chest_roll = muscle_to_deg("Chest Left-Right", g("Chest Left-Right"));
    let chest_bend = muscle_to_deg("Chest Front-Back", g("Chest Front-Back"));

    let upper_twist = muscle_to_deg(
        "UpperChest Twist Left-Right",
        g("UpperChest Twist Left-Right"),
    );
    let upper_roll = muscle_to_deg("UpperChest Left-Right", g("UpperChest Left-Right"));
    let upper_bend = muscle_to_deg("UpperChest Front-Back", g("UpperChest Front-Back"));

    let total_twist = spine_twist + chest_twist + upper_twist;
    let total_roll = spine_roll + chest_roll + upper_roll;
    let total_bend = spine_bend + chest_bend + upper_bend;

    let hips_q =
        (root_rot * spine_q(-0.5 * total_twist, 0.5 * total_roll, 0.5 * total_bend)).normalize();
    let spine_world = (hips_q * spine_q(spine_twist, -spine_roll, -spine_bend)).normalize();
    let chest_world = (spine_world * spine_q(chest_twist, -chest_roll, -chest_bend)).normalize();
    let upper_world = (chest_world * spine_q(upper_twist, -upper_roll, -upper_bend)).normalize();
    let neck_world = (upper_world
        * spine_q(
            muscle_to_deg("Neck Turn Left-Right", g("Neck Turn Left-Right")),
            -muscle_to_deg("Neck Tilt Left-Right", g("Neck Tilt Left-Right")),
            -muscle_to_deg("Neck Nod Down-Up", g("Neck Nod Down-Up")),
        ))
    .normalize();
    let head_world = (neck_world
        * spine_q(
            muscle_to_deg("Head Turn Left-Right", g("Head Turn Left-Right")),
            -muscle_to_deg("Head Tilt Left-Right", g("Head Tilt Left-Right")),
            -muscle_to_deg("Head Nod Down-Up", g("Head Nod Down-Up")),
        ))
    .normalize();

    world_rot.insert(HumanBone::Hips, hips_q);
    world_rot.insert(HumanBone::Spine, spine_world);
    world_rot.insert(HumanBone::Chest, chest_world);
    world_rot.insert(HumanBone::UpperChest, upper_world);
    world_rot.insert(HumanBone::Neck, neck_world);
    world_rot.insert(HumanBone::Head, head_world);
    (hips_q, upper_world)
}

struct ArmSideSpec {
    prefix: &'static str,
    sign: f64,
    shoulder: HumanBone,
    upper_arm: HumanBone,
    lower_arm: HumanBone,
    hand: HumanBone,
    thumb: [HumanBone; 3],
    fingers: [(&'static str, [HumanBone; 3]); 4],
}

fn decode_arm_side(
    clip: &UnityAnimClip,
    t: f64,
    root_pos: Vec3,
    root_rot: Quat,
    upper_chest: Quat,
    spec: &ArmSideSpec,
    world_rot: &mut BTreeMap<HumanBone, Quat>,
) -> (Option<Vec3>, Quat) {
    let g = |k: &str| clip.eval(k, t);
    let side = spec.prefix;
    let sgn = spec.sign;
    let rest = if sgn < 0.0 {
        q_larm_rest()
    } else {
        q_rarm_rest()
    };
    let inv_rest = rest.conjugate();

    let shoulder_fb = muscle_to_deg(
        "Shoulder Front-Back",
        g(&format!("{side} Shoulder Front-Back")),
    );
    let shoulder_du = muscle_to_deg("Shoulder Down-Up", g(&format!("{side} Shoulder Down-Up")));
    let shoulder_loc = Quat::from_swing_twist_xyz(0.0, shoulder_fb * DEG, sgn * shoulder_du * DEG);

    let arm_twist =
        -sgn * muscle_to_deg("Arm Twist In-Out", g(&format!("{side} Arm Twist In-Out")));
    let arm_fb = muscle_to_deg("Arm Front-Back", g(&format!("{side} Arm Front-Back")));
    let arm_du = muscle_to_deg("Arm Down-Up", g(&format!("{side} Arm Down-Up")));
    let arm_loc = Quat::from_swing_twist_xyz(arm_twist * DEG, arm_fb * DEG, sgn * arm_du * DEG);

    let forearm_twist = -sgn
        * muscle_to_deg(
            "Forearm Twist In-Out",
            g(&format!("{side} Forearm Twist In-Out")),
        );
    let forearm_stretch = muscle_to_deg("Forearm Stretch", g(&format!("{side} Forearm Stretch")));
    let forearm_loc = Quat::from_swing_twist_xyz(forearm_twist * DEG, forearm_stretch * DEG, 0.0);

    let wrist_io = muscle_to_deg("Hand In-Out", g(&format!("{side} Hand In-Out")));
    let wrist_du = muscle_to_deg("Hand Down-Up", g(&format!("{side} Hand Down-Up")));
    let wrist_loc = Quat::from_swing_twist_xyz(0.0, wrist_io * DEG, sgn * wrist_du * DEG);

    let shoulder_canon = (upper_chest * rest * shoulder_loc).normalize();
    let arm_canon = (shoulder_canon * arm_loc).normalize();
    let forearm_canon = (arm_canon * forearm_loc).normalize();
    let hand_fk_canon = (forearm_canon * wrist_loc).normalize();

    world_rot.insert(spec.shoulder, (shoulder_canon * inv_rest).normalize());
    world_rot.insert(spec.upper_arm, (arm_canon * inv_rest).normalize());
    world_rot.insert(spec.lower_arm, (forearm_canon * inv_rest).normalize());

    let hand_pos = if clip.has_curve(&format!("{side}HandT.x")) {
        let local_t = Vec3::new(
            g(&format!("{side}HandT.x")),
            g(&format!("{side}HandT.y")),
            g(&format!("{side}HandT.z")),
        );
        Some(root_rot.rotate_vec(local_t) + root_pos)
    } else {
        None
    };

    let hand_canon = if clip.has_curve(&format!("{side}HandQ.w")) {
        let raw_hq = Quat::new(
            g(&format!("{side}HandQ.x")),
            g(&format!("{side}HandQ.y")),
            g(&format!("{side}HandQ.z")),
            g(&format!("{side}HandQ.w")),
        );
        if raw_hq.norm_sq() > 1e-12 {
            (root_rot * raw_hq.normalize()).normalize()
        } else {
            hand_fk_canon
        }
    } else {
        hand_fk_canon
    };

    let hand_world = (hand_canon * inv_rest).normalize();
    world_rot.insert(spec.hand, hand_world);

    decode_fingers(clip, t, spec, hand_canon, inv_rest, world_rot);
    (hand_pos, hand_world)
}

fn decode_fingers(
    clip: &UnityAnimClip,
    t: f64,
    spec: &ArmSideSpec,
    hand_canon: Quat,
    inv_rest: Quat,
    world_rot: &mut BTreeMap<HumanBone, Quat>,
) {
    // Clamp normalized finger/thumb muscle curves to [-1, +1] so source-rig calibration
    // overshoots cannot hyperextend distal phalanges or over-curl past 180 degrees.
    let gm = |k: &str| clip.eval(k, t).clamp(-1.0, 1.0);
    let side = spec.prefix;
    let sgn = spec.sign;

    for (fg_name, bones) in spec.fingers {
        let curl1 = muscle_to_deg(
            "Finger.1 Stretched",
            gm(&format!("{side}Hand.{fg_name}.1 Stretched")),
        );
        let curl2 = muscle_to_deg(
            "Finger.2 Stretched",
            gm(&format!("{side}Hand.{fg_name}.2 Stretched")),
        );
        let curl3 = muscle_to_deg(
            "Finger.3 Stretched",
            gm(&format!("{side}Hand.{fg_name}.3 Stretched")),
        );
        let (spread_key, spread_sign) = match fg_name {
            "Middle" => ("Middle.Spread", -1.0),
            "Ring" => ("Ring.Spread", 1.0),
            "Little" => ("Little.Spread", 1.0),
            _ => ("Index.Spread", -1.0),
        };
        // MCP collateral ligaments restrict lateral abduction when curled into a fist, and
        // parallel-rest PMX fingers already sit nearly touching so negative (adduction) spread
        // is gently bounded to keep fingers neat without scissoring across neighbors.
        let flex_ratio = (-curl1 / 80.0).clamp(0.0, 1.0);
        let spread_m = gm(&format!("{side}Hand.{fg_name}.Spread")).clamp(-0.15, 1.0);
        let spread = spread_sign * muscle_to_deg(spread_key, spread_m) * (1.0 - 0.75 * flex_ratio);
        let seg1 = (hand_canon * Quat::from_swing_twist_xyz(0.0, spread * DEG, sgn * curl1 * DEG))
            .normalize();
        let seg2 = (seg1 * Quat::from_swing_twist_xyz(0.0, 0.0, sgn * curl2 * DEG)).normalize();
        let seg3 = (seg2 * Quat::from_swing_twist_xyz(0.0, 0.0, sgn * curl3 * DEG)).normalize();
        world_rot.insert(bones[0], (seg1 * inv_rest).normalize());
        world_rot.insert(bones[1], (seg2 * inv_rest).normalize());
        world_rot.insert(bones[2], (seg3 * inv_rest).normalize());
    }

    // Unity's canonical T-pose thumb points ~45 deg forward, whereas standard MMD PMX rigs
    // model the resting thumb ~20 deg further inward with natural palmar elevation. Separating
    // the CMC abduction axis (168 deg roll: swings Thumb.Spread radially outward while keeping
    // natural palmar lift on open hands) from the MCP/IP flexion axis (110 deg roll: curls
    // Thumb.1/2/3 cleanly inward across the fingers in a fist) keeps both open-hand silhouettes
    // and closed fists natural and mirror-symmetric across left and right hands.
    let thumb_prox_bend = muscle_to_deg(
        "Thumb.1 Stretched",
        gm(&format!("{side}Hand.Thumb.1 Stretched")),
    ) + 20.0;
    let thumb_prox_spread = muscle_to_deg("Thumb.Spread", gm(&format!("{side}Hand.Thumb.Spread")));
    let thumb_mid_bend = muscle_to_deg(
        "Thumb.2 Stretched",
        gm(&format!("{side}Hand.Thumb.2 Stretched")),
    );
    let thumb_tip_bend = muscle_to_deg(
        "Thumb.3 Stretched",
        gm(&format!("{side}Hand.Thumb.3 Stretched")),
    );
    let thumb_base = (Quat::from_axis_angle(Vec3::Y, -30.0 * DEG)
        * Quat::from_axis_angle(Vec3::Z, -sgn * 20.0 * DEG))
    .normalize();
    let spread_frame = (thumb_base * Quat::from_axis_angle(Vec3::X, sgn * 168.0 * DEG)).normalize();
    let flex_frame = (thumb_base * Quat::from_axis_angle(Vec3::X, sgn * 110.0 * DEG)).normalize();
    let spread_axis = spread_frame.rotate_vec(Vec3::Y);
    let flex_axis = flex_frame.rotate_vec(Vec3::Z);
    let q_spread = Quat::from_axis_angle(spread_axis, thumb_prox_spread * DEG);
    let q_f1 = Quat::from_axis_angle(flex_axis, sgn * thumb_prox_bend * DEG);
    let q_f2 = Quat::from_axis_angle(flex_axis, sgn * thumb_mid_bend * DEG);
    let q_f3 = Quat::from_axis_angle(flex_axis, sgn * thumb_tip_bend * DEG);
    let th1 = (hand_canon * q_spread * q_f1).normalize();
    let th2 = (th1 * q_f2).normalize();
    let th3 = (th2 * q_f3).normalize();
    world_rot.insert(spec.thumb[0], (th1 * inv_rest).normalize());
    world_rot.insert(spec.thumb[1], (th2 * inv_rest).normalize());
    world_rot.insert(spec.thumb[2], (th3 * inv_rest).normalize());
}

struct LegSideSpec {
    prefix: &'static str,
    sign: f64,
    upper_leg: HumanBone,
    lower_leg: HumanBone,
    foot: HumanBone,
    toes: HumanBone,
}

fn decode_leg_side(
    clip: &UnityAnimClip,
    t: f64,
    root_pos: Vec3,
    root_rot: Quat,
    hips_q: Quat,
    spec: &LegSideSpec,
    world_rot: &mut BTreeMap<HumanBone, Quat>,
) -> (Option<Vec3>, Quat) {
    let g = |k: &str| clip.eval(k, t);
    let side = spec.prefix;
    let sgn = spec.sign;
    let rest = q_leg_rest();
    let inv_rest = rest.conjugate();

    let thigh_twist = -sgn
        * muscle_to_deg(
            "Upper Leg Twist In-Out",
            g(&format!("{side} Upper Leg Twist In-Out")),
        );
    let thigh_inout =
        -sgn * muscle_to_deg("Upper Leg In-Out", g(&format!("{side} Upper Leg In-Out")));
    let thigh_fb = muscle_to_deg(
        "Upper Leg Front-Back",
        g(&format!("{side} Upper Leg Front-Back")),
    );
    let shin_twist = -sgn
        * muscle_to_deg(
            "Lower Leg Twist In-Out",
            g(&format!("{side} Lower Leg Twist In-Out")),
        );
    let knee_bend = (-muscle_to_deg("Lower Leg Stretch", g(&format!("{side} Lower Leg Stretch"))))
        .clamp(0.0, 160.0);
    let ankle_twist =
        -sgn * muscle_to_deg("Foot Twist In-Out", g(&format!("{side} Foot Twist In-Out")));
    let ankle_pitch = muscle_to_deg("Foot Up-Down", g(&format!("{side} Foot Up-Down")));
    let toe_pitch = muscle_to_deg("Toes Up-Down", g(&format!("{side} Toes Up-Down")));

    let thigh_canon = (hips_q
        * rest
        * Quat::from_swing_twist_xyz(thigh_twist * DEG, thigh_inout * DEG, thigh_fb * DEG))
    .normalize();
    let shin_canon = (thigh_canon
        * Quat::from_swing_twist_xyz(shin_twist * DEG, 0.0, knee_bend * DEG))
    .normalize();
    let foot_fk_canon = (shin_canon
        * Quat::from_swing_twist_xyz(0.0, ankle_twist * DEG, ankle_pitch * DEG))
    .normalize();

    let foot_pos = if clip.has_curve(&format!("{side}FootT.x")) {
        let local_t = Vec3::new(
            g(&format!("{side}FootT.x")),
            g(&format!("{side}FootT.y")),
            g(&format!("{side}FootT.z")),
        );
        Some(root_rot.rotate_vec(local_t) + root_pos)
    } else {
        None
    };

    let foot_canon = if clip.has_curve(&format!("{side}FootQ.w")) {
        let raw_fq = Quat::new(
            g(&format!("{side}FootQ.x")),
            g(&format!("{side}FootQ.y")),
            g(&format!("{side}FootQ.z")),
            g(&format!("{side}FootQ.w")),
        );
        if raw_fq.norm_sq() > 1e-12 {
            (root_rot * raw_fq.normalize()).normalize()
        } else {
            foot_fk_canon
        }
    } else {
        foot_fk_canon
    };

    let toes_canon =
        (foot_canon * Quat::from_swing_twist_xyz(0.0, 0.0, toe_pitch * DEG)).normalize();
    let foot_world = (foot_canon * inv_rest).normalize();

    world_rot.insert(spec.upper_leg, (thigh_canon * inv_rest).normalize());
    world_rot.insert(spec.lower_leg, (shin_canon * inv_rest).normalize());
    world_rot.insert(spec.foot, foot_world);
    world_rot.insert(spec.toes, (toes_canon * inv_rest).normalize());
    (foot_pos, foot_world)
}

const LEFT_ARM_SPEC: ArmSideSpec = ArmSideSpec {
    prefix: "Left",
    sign: -1.0,
    shoulder: HumanBone::LeftShoulder,
    upper_arm: HumanBone::LeftUpperArm,
    lower_arm: HumanBone::LeftLowerArm,
    hand: HumanBone::LeftHand,
    thumb: [
        HumanBone::LeftThumbProximal,
        HumanBone::LeftThumbIntermediate,
        HumanBone::LeftThumbDistal,
    ],
    fingers: [
        (
            "Index",
            [
                HumanBone::LeftIndexProximal,
                HumanBone::LeftIndexIntermediate,
                HumanBone::LeftIndexDistal,
            ],
        ),
        (
            "Middle",
            [
                HumanBone::LeftMiddleProximal,
                HumanBone::LeftMiddleIntermediate,
                HumanBone::LeftMiddleDistal,
            ],
        ),
        (
            "Ring",
            [
                HumanBone::LeftRingProximal,
                HumanBone::LeftRingIntermediate,
                HumanBone::LeftRingDistal,
            ],
        ),
        (
            "Little",
            [
                HumanBone::LeftLittleProximal,
                HumanBone::LeftLittleIntermediate,
                HumanBone::LeftLittleDistal,
            ],
        ),
    ],
};

const RIGHT_ARM_SPEC: ArmSideSpec = ArmSideSpec {
    prefix: "Right",
    sign: 1.0,
    shoulder: HumanBone::RightShoulder,
    upper_arm: HumanBone::RightUpperArm,
    lower_arm: HumanBone::RightLowerArm,
    hand: HumanBone::RightHand,
    thumb: [
        HumanBone::RightThumbProximal,
        HumanBone::RightThumbIntermediate,
        HumanBone::RightThumbDistal,
    ],
    fingers: [
        (
            "Index",
            [
                HumanBone::RightIndexProximal,
                HumanBone::RightIndexIntermediate,
                HumanBone::RightIndexDistal,
            ],
        ),
        (
            "Middle",
            [
                HumanBone::RightMiddleProximal,
                HumanBone::RightMiddleIntermediate,
                HumanBone::RightMiddleDistal,
            ],
        ),
        (
            "Ring",
            [
                HumanBone::RightRingProximal,
                HumanBone::RightRingIntermediate,
                HumanBone::RightRingDistal,
            ],
        ),
        (
            "Little",
            [
                HumanBone::RightLittleProximal,
                HumanBone::RightLittleIntermediate,
                HumanBone::RightLittleDistal,
            ],
        ),
    ],
};

const LEFT_LEG_SPEC: LegSideSpec = LegSideSpec {
    prefix: "Left",
    sign: -1.0,
    upper_leg: HumanBone::LeftUpperLeg,
    lower_leg: HumanBone::LeftLowerLeg,
    foot: HumanBone::LeftFoot,
    toes: HumanBone::LeftToes,
};

const RIGHT_LEG_SPEC: LegSideSpec = LegSideSpec {
    prefix: "Right",
    sign: 1.0,
    upper_leg: HumanBone::RightUpperLeg,
    lower_leg: HumanBone::RightLowerLeg,
    foot: HumanBone::RightFoot,
    toes: HumanBone::RightToes,
};

/// Decode a single frame of a Unity Humanoid `.anim` clip at timestamp `t` (seconds).
#[must_use]
pub fn decode_humanoid_frame(clip: &UnityAnimClip, t: f64) -> HumanoidFrame {
    let root_pos = Vec3::new(
        clip.eval("RootT.x", t),
        clip.eval("RootT.y", t),
        clip.eval("RootT.z", t),
    );
    let raw_rq = Quat::new(
        clip.eval("RootQ.x", t),
        clip.eval("RootQ.y", t),
        clip.eval("RootQ.z", t),
        clip.eval("RootQ.w", t),
    );
    let root_rot = if raw_rq.norm_sq() > 1e-12 {
        raw_rq.normalize()
    } else {
        Quat::IDENTITY
    };

    let mut world_rot = BTreeMap::new();
    let (hips_q, upper_chest) = decode_torso(clip, t, root_rot, &mut world_rot);

    let (left_hand_pos, left_hand_q) = decode_arm_side(
        clip,
        t,
        root_pos,
        root_rot,
        upper_chest,
        &LEFT_ARM_SPEC,
        &mut world_rot,
    );
    let (right_hand_pos, right_hand_q) = decode_arm_side(
        clip,
        t,
        root_pos,
        root_rot,
        upper_chest,
        &RIGHT_ARM_SPEC,
        &mut world_rot,
    );

    let (left_foot_pos, left_foot_q) = decode_leg_side(
        clip,
        t,
        root_pos,
        root_rot,
        hips_q,
        &LEFT_LEG_SPEC,
        &mut world_rot,
    );
    let (right_foot_pos, right_foot_q) = decode_leg_side(
        clip,
        t,
        root_pos,
        root_rot,
        hips_q,
        &RIGHT_LEG_SPEC,
        &mut world_rot,
    );

    let mut blend_shapes = BTreeMap::new();
    for attr in clip.curves.keys() {
        if let Some(name) = attr.strip_prefix("blendShape.") {
            blend_shapes.insert(name.to_owned(), clip.eval(attr, t));
        }
    }

    HumanoidFrame {
        time: t,
        root_pos,
        root_rot,
        world_rot,
        left_foot_pos,
        left_foot_rot: Some(left_foot_q),
        right_foot_pos,
        right_foot_rot: Some(right_foot_q),
        left_hand_pos,
        left_hand_rot: Some(left_hand_q),
        right_hand_pos,
        right_hand_rot: Some(right_hand_q),
        blend_shapes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shoulder_down_up_is_zero_at_rest_and_piecewise_asymmetric() {
        assert!(
            muscle_to_deg("Shoulder Down-Up", 0.0).abs() < 1e-12,
            "neutral shoulder must be 0 deg"
        );
        assert!(
            (muscle_to_deg("Shoulder Down-Up", 1.0) - 30.0).abs() < 1e-12,
            "max shoulder raise must be +30 deg"
        );
        assert!(
            (muscle_to_deg("Shoulder Down-Up", -1.0) - (-15.0)).abs() < 1e-12,
            "max shoulder drop must be -15 deg"
        );
    }

    #[test]
    fn upper_leg_front_back_limits_match_calibrated_asymmetric_spec() {
        assert!(
            (muscle_to_deg("Upper Leg Front-Back", 0.0) - (-20.0)).abs() < 1e-12,
            "neutral hip flexion center mismatch"
        );
        assert!(
            (muscle_to_deg("Upper Leg Front-Back", 0.5) - 0.0).abs() < 1e-12,
            "standing hip muscle +0.5 must produce straight vertical thigh"
        );
        assert!(
            (muscle_to_deg("Upper Leg Front-Back", -1.0) - (-100.0)).abs() < 1e-12,
            "max forward leg raise mismatch"
        );
        assert!(
            (muscle_to_deg("Upper Leg Front-Back", 1.0) - 20.0).abs() < 1e-12,
            "max backward leg extension mismatch"
        );
    }

    #[test]
    fn tpose_muscles_produce_identity_world_orientations() {
        let clip = UnityAnimClip {
            name: "TPose".into(),
            source_path: "tpose.anim".into(),
            sample_rate: 60.0,
            start_time: 0.0,
            stop_time: 1.0,
            loop_time: false,
            curves: BTreeMap::from([
                ("RootQ.w".into(), const_curve("RootQ.w", 1.0)),
                (
                    "Left Arm Down-Up".into(),
                    const_curve("Left Arm Down-Up", 0.25),
                ),
                (
                    "Left Arm Front-Back".into(),
                    const_curve("Left Arm Front-Back", 0.25),
                ),
                (
                    "Left Forearm Stretch".into(),
                    const_curve("Left Forearm Stretch", 1.0),
                ),
                (
                    "Right Arm Down-Up".into(),
                    const_curve("Right Arm Down-Up", 0.25),
                ),
                (
                    "Right Arm Front-Back".into(),
                    const_curve("Right Arm Front-Back", 0.25),
                ),
                (
                    "Right Forearm Stretch".into(),
                    const_curve("Right Forearm Stretch", 1.0),
                ),
                (
                    "Left Upper Leg Front-Back".into(),
                    const_curve("Left Upper Leg Front-Back", 0.5),
                ),
                (
                    "Left Lower Leg Stretch".into(),
                    const_curve("Left Lower Leg Stretch", 1.0),
                ),
                (
                    "Right Upper Leg Front-Back".into(),
                    const_curve("Right Upper Leg Front-Back", 0.5),
                ),
                (
                    "Right Lower Leg Stretch".into(),
                    const_curve("Right Lower Leg Stretch", 1.0),
                ),
            ]),
            total_keyframes: 11,
        };
        let fr = decode_humanoid_frame(&clip, 0.0);
        for bone in [
            HumanBone::Hips,
            HumanBone::Spine,
            HumanBone::Chest,
            HumanBone::UpperChest,
            HumanBone::Neck,
            HumanBone::Head,
            HumanBone::LeftShoulder,
            HumanBone::LeftUpperArm,
            HumanBone::LeftLowerArm,
            HumanBone::LeftHand,
            HumanBone::RightShoulder,
            HumanBone::RightUpperArm,
            HumanBone::RightLowerArm,
            HumanBone::RightHand,
            HumanBone::LeftUpperLeg,
            HumanBone::LeftLowerLeg,
            HumanBone::LeftFoot,
            HumanBone::RightUpperLeg,
            HumanBone::RightLowerLeg,
            HumanBone::RightFoot,
        ] {
            let q = fr.world_rot[&bone];
            assert!(
                q.angle_deg(Quat::IDENTITY) < 1e-9,
                "expected identity T-pose for {bone:?}, got {:.4} deg",
                q.angle_deg(Quat::IDENTITY)
            );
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
            name: "HandTest".into(),
            source_path: "hand_test.anim".into(),
            sample_rate: 60.0,
            start_time: 0.0,
            stop_time: 1.0,
            loop_time: false,
            total_keyframes: curves.len(),
            curves,
        }
    }

    #[test]
    fn open_hand_fingers_and_thumb_stay_flat_without_hyperextension() {
        let clip = hand_clip(&[
            ("LeftHand.Index.1 Stretched", 0.70),
            ("LeftHand.Index.2 Stretched", 0.78),
            ("LeftHand.Index.3 Stretched", 1.25),
            ("LeftHand.Index.Spread", -0.90),
            ("LeftHand.Ring.1 Stretched", 0.80),
            ("LeftHand.Ring.2 Stretched", 0.55),
            ("LeftHand.Ring.3 Stretched", 1.25),
            ("LeftHand.Ring.Spread", -0.32),
            ("LeftHand.Thumb.1 Stretched", -1.15),
            ("LeftHand.Thumb.Spread", 0.80),
            ("LeftHand.Thumb.2 Stretched", 0.15),
            ("LeftHand.Thumb.3 Stretched", 0.90),
        ]);
        let fr = decode_humanoid_frame(&clip, 0.0);

        // Unity LH Left hand rest axes: out=-X, palm=-Y, thumb=+Z.
        let out = Vec3::new(-1.0, 0.0, 0.0);
        let palm = Vec3::new(0.0, -1.0, 0.0);
        let thumb_side = Vec3::Z;

        // Distal phalanx must not hyperextend backward beyond straight relative to intermediate.
        let idx_mid = fr.world_rot[&HumanBone::LeftIndexIntermediate];
        let idx_tip = fr.world_rot[&HumanBone::LeftIndexDistal];
        let tip_rel_angle = idx_mid.angle_deg(idx_tip);
        assert!(
            tip_rel_angle < 1.0,
            "overshot Finger.3=+1.25 should clamp to straight, got {tip_rel_angle:.2} deg bend"
        );

        // Closed-finger Spread (-0.90) must keep index neatly parallel, never splaying toward thumb.
        let idx_prox_dir = fr.world_rot[&HumanBone::LeftIndexProximal].rotate_vec(out);
        assert!(
            idx_prox_dir.dot(thumb_side) <= 0.02,
            "closed Index.Spread=-0.90 must not splay toward thumb, got thumb_side={:.3}",
            idx_prox_dir.dot(thumb_side)
        );

        // Open-hand index middle phalanx should lie flat (< 15 deg toward palm), not cup upward.
        let idx_mid_dir = idx_mid.rotate_vec(out);
        let idx_mid_palm_deg = idx_mid_dir.dot(palm).clamp(-1.0, 1.0).asin().to_degrees();
        assert!(
            idx_mid_palm_deg < 15.0 && idx_mid_palm_deg > -10.0,
            "open index middle phalanx should lie flat, got {idx_mid_palm_deg:.2} deg palmward"
        );

        // Standard anatomical PMX/MMD thumb rest direction in Unity Left T-pose.
        let rest_thumb_prox = Vec3::new(-0.760, -0.437, 0.482).normalize();
        let rest_thumb_dist = Vec3::new(-0.879, -0.352, 0.320).normalize();
        let th_prox_dir = fr.world_rot[&HumanBone::LeftThumbProximal].rotate_vec(rest_thumb_prox);
        let th_dist_dir = fr.world_rot[&HumanBone::LeftThumbDistal].rotate_vec(rest_thumb_dist);

        assert!(
            th_prox_dir.dot(palm) > 0.05 && th_prox_dir.dot(palm) < 0.40,
            "open thumb proximal must keep gentle natural palmar lift, got palm={:.3}",
            th_prox_dir.dot(palm)
        );
        assert!(
            th_dist_dir.dot(out) > 0.55,
            "open thumb distal must extend outward rather than hooking back, got out={:.3}",
            th_dist_dir.dot(out)
        );
        assert!(
            th_dist_dir.dot(thumb_side) > 0.60 && th_dist_dir.dot(thumb_side) < 0.88,
            "open thumb with Spread=+0.80 must abduct cleanly away from index without hyperextending, got thumb_side={:.3}",
            th_dist_dir.dot(thumb_side)
        );
    }

    #[test]
    fn closed_fist_thumb_wraps_inward_and_fingers_stay_within_anatomical_limits() {
        let clip = hand_clip(&[
            ("LeftHand.Index.1 Stretched", -0.85),
            ("LeftHand.Index.2 Stretched", -1.55),
            ("LeftHand.Index.3 Stretched", 0.35),
            ("LeftHand.Ring.1 Stretched", -1.00),
            ("LeftHand.Ring.2 Stretched", -1.45),
            ("LeftHand.Ring.3 Stretched", 0.40),
            ("LeftHand.Ring.Spread", -3.90),
            ("LeftHand.Thumb.1 Stretched", -1.12),
            ("LeftHand.Thumb.Spread", -0.66),
            ("LeftHand.Thumb.2 Stretched", -0.37),
            ("LeftHand.Thumb.3 Stretched", -1.50),
        ]);
        let fr = decode_humanoid_frame(&clip, 0.0);

        let out = Vec3::new(-1.0, 0.0, 0.0);
        let palm = Vec3::new(0.0, -1.0, 0.0);
        let thumb_side = Vec3::Z;

        // Overshot Finger.2=-1.55 must clamp at 90 deg local bend, never over-curling past 180 deg.
        let idx1 = fr.world_rot[&HumanBone::LeftIndexProximal];
        let idx2 = fr.world_rot[&HumanBone::LeftIndexIntermediate];
        assert!(
            idx1.angle_deg(idx2) <= 91.0,
            "Finger.2 local bend must clamp <= 90 deg, got {:.2} deg",
            idx1.angle_deg(idx2)
        );

        // Overshot Ring.Spread=-3.90 in a closed fist must stay bounded so fingers never scissor.
        let ring1_dir = fr.world_rot[&HumanBone::LeftRingProximal].rotate_vec(out);
        assert!(
            ring1_dir.dot(thumb_side).abs() < 0.15,
            "closed-fist ring finger must not twist sideways, got thumb_side={:.3}",
            ring1_dir.dot(thumb_side)
        );

        // Closed-fist thumb must curl inward across the palm, not stick high up off the palm.
        let rest_thumb_prox = Vec3::new(-0.760, -0.437, 0.482).normalize();
        let rest_thumb_dist = Vec3::new(-0.879, -0.352, 0.320).normalize();
        let th_prox_dir = fr.world_rot[&HumanBone::LeftThumbProximal].rotate_vec(rest_thumb_prox);
        let th_dist_dir = fr.world_rot[&HumanBone::LeftThumbDistal].rotate_vec(rest_thumb_dist);

        assert!(
            th_prox_dir.dot(palm) < 0.70,
            "fist thumb proximal must oppose over the index knuckle without over-lifting, got palm={:.3}",
            th_prox_dir.dot(palm)
        );
        assert!(
            th_dist_dir.dot(thumb_side) < -0.25,
            "fist thumb tip must curl inward across the fingers, got thumb_side={:.3}",
            th_dist_dir.dot(thumb_side)
        );
        assert!(
            th_dist_dir.dot(palm).abs() < 0.45,
            "fist thumb tip must wrap flush across the curled fingers, got palm={:.3}",
            th_dist_dir.dot(palm)
        );
    }

    #[test]
    fn left_and_right_hands_are_exact_mirror_images() {
        let base_muscles = [
            ("Index.1 Stretched", -0.84),
            ("Index.2 Stretched", -1.20),
            ("Index.3 Stretched", 0.37),
            ("Index.Spread", -0.50),
            ("Middle.1 Stretched", 0.67),
            ("Middle.2 Stretched", 0.74),
            ("Middle.3 Stretched", 1.15),
            ("Middle.Spread", -0.80),
            ("Thumb.1 Stretched", -1.12),
            ("Thumb.Spread", -0.66),
            ("Thumb.2 Stretched", -0.37),
            ("Thumb.3 Stretched", -1.40),
        ];
        let mut owned = Vec::new();
        for (suffix, v) in base_muscles {
            owned.push((format!("LeftHand.{suffix}"), v));
            owned.push((format!("RightHand.{suffix}"), v));
        }
        let pairs: Vec<(&str, f64)> = owned.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        let clip = hand_clip(&pairs);
        let fr = decode_humanoid_frame(&clip, 0.0);

        let bone_pairs = [
            (HumanBone::LeftThumbProximal, HumanBone::RightThumbProximal),
            (
                HumanBone::LeftThumbIntermediate,
                HumanBone::RightThumbIntermediate,
            ),
            (HumanBone::LeftThumbDistal, HumanBone::RightThumbDistal),
            (HumanBone::LeftIndexProximal, HumanBone::RightIndexProximal),
            (
                HumanBone::LeftIndexIntermediate,
                HumanBone::RightIndexIntermediate,
            ),
            (HumanBone::LeftIndexDistal, HumanBone::RightIndexDistal),
            (
                HumanBone::LeftMiddleProximal,
                HumanBone::RightMiddleProximal,
            ),
        ];
        for (lb, rb) in bone_pairs {
            let ql = fr.world_rot[&lb];
            let qr = fr.world_rot[&rb];
            // Mirror a probe vector across X: v_L = (-0.7, -0.4, 0.5) <-> v_R = (+0.7, -0.4, 0.5).
            let vl = ql.rotate_vec(Vec3::new(-0.7, -0.4, 0.5).normalize());
            let vr = qr.rotate_vec(Vec3::new(0.7, -0.4, 0.5).normalize());
            let expected_vr = Vec3::new(-vl.x, vl.y, vl.z);
            assert!(
                vr.distance(expected_vr) < 1e-9,
                "mirror symmetry broken for {lb:?}/{rb:?}: left={vl:?}, right={vr:?}"
            );
        }
    }

    fn const_curve(attr: &str, value: f64) -> crate::unity_anim::AnimationCurve {
        crate::unity_anim::AnimationCurve {
            attribute: attr.to_owned(),
            path: String::new(),
            class_id: 95,
            keyframes: vec![crate::unity_anim::Keyframe {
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
}
