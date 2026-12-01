//! Whole-skeleton motion quality & continuity audit gate.
//!
//! Audits EVERY bone across EVERY frame of a `VmdMotion` so single-frame knee flips,
//! antipodal quaternion snaps, NaN/Inf values, and unflagged discontinuities can never slip through.

use crate::math::{MMD_UNIT_METRES, Quat};
use crate::vmd::{BoneKeyframe, STEPPED_INTERP, VmdMotion};
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub struct AuditThresholds {
    /// Maximum allowed non-cut per-frame rotation jump on any bone (degrees).
    pub max_rot_deg_per_frame: f64,
    /// Maximum allowed non-cut per-frame position jump on any bone (centimetres).
    pub max_pos_cm_per_frame: f64,
    /// Require adjacent non-cut keyframes to stay in the same quaternion hemisphere (`dot >= 0`).
    pub forbid_hemisphere_flips: bool,
}

impl Default for AuditThresholds {
    fn default() -> Self {
        Self {
            max_rot_deg_per_frame: 35.0,
            max_pos_cm_per_frame: 15.0,
            forbid_hemisphere_flips: true,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct BoneStats {
    pub bone_name: String,
    pub keyframe_count: usize,
    pub max_rot_deg: f64,
    pub worst_rot_frame: u32,
    pub max_pos_cm: f64,
    pub worst_pos_frame: u32,
    pub hemisphere_flips: usize,
    pub cut_count: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct AuditViolation {
    pub bone_name: String,
    pub frame: u32,
    pub kind: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct AuditReport {
    pub total_keyframes: usize,
    pub bone_count: usize,
    pub passed: bool,
    pub bones: Vec<BoneStats>,
    pub violations: Vec<AuditViolation>,
}

fn raw_quat(kf: &BoneKeyframe) -> Quat {
    Quat::new(
        f64::from(kf.rotation[0]),
        f64::from(kf.rotation[1]),
        f64::from(kf.rotation[2]),
        f64::from(kf.rotation[3]),
    )
}

fn audit_bone_track(
    name: &str,
    track: &[&BoneKeyframe],
    thresholds: &AuditThresholds,
    violations: &mut Vec<AuditViolation>,
) -> BoneStats {
    let mut max_rot_deg = 0.0_f64;
    let mut worst_rot_frame = 0u32;
    let mut max_pos_cm = 0.0_f64;
    let mut worst_pos_frame = 0u32;
    let mut hemisphere_flips = 0usize;
    let mut cut_count = 0usize;

    for (i, kf) in track.iter().enumerate() {
        let pos = kf.pos_vec3();
        let raw_q = raw_quat(kf);
        if !pos.is_finite() || !raw_q.is_finite() {
            violations.push(AuditViolation {
                bone_name: name.to_owned(),
                frame: kf.frame,
                kind: "non_finite".into(),
                detail: format!("NaN or Inf at frame {}", kf.frame),
            });
            continue;
        }
        let norm = raw_q.norm();
        if (norm - 1.0).abs() > 1e-3 {
            violations.push(AuditViolation {
                bone_name: name.to_owned(),
                frame: kf.frame,
                kind: "non_unit_quat".into(),
                detail: format!("quaternion norm = {norm:.5}"),
            });
        }

        if i == 0 {
            continue;
        }
        if kf.interpolation == STEPPED_INTERP {
            cut_count += 1;
            continue;
        }

        let prev = track[i - 1];
        let prev_q = raw_quat(prev).normalize();
        let cur_q = raw_q.normalize();
        let dot = prev_q.dot(cur_q);
        if dot < -1e-6 {
            hemisphere_flips += 1;
            if thresholds.forbid_hemisphere_flips {
                violations.push(AuditViolation {
                    bone_name: name.to_owned(),
                    frame: kf.frame,
                    kind: "hemisphere_flip".into(),
                    detail: format!(
                        "q dot = {dot:.4} between f={} and f={}",
                        prev.frame, kf.frame
                    ),
                });
            }
        }

        let dt_frames = f64::from(kf.frame.saturating_sub(prev.frame).max(1));
        let rot_deg = prev_q.angle_deg(cur_q) / dt_frames;
        let pos_cm = prev.pos_vec3().distance(pos) * MMD_UNIT_METRES * 100.0 / dt_frames;

        if rot_deg > max_rot_deg {
            max_rot_deg = rot_deg;
            worst_rot_frame = kf.frame;
        }
        if pos_cm > max_pos_cm {
            max_pos_cm = pos_cm;
            worst_pos_frame = kf.frame;
        }

        if rot_deg > thresholds.max_rot_deg_per_frame {
            violations.push(AuditViolation {
                bone_name: name.to_owned(),
                frame: kf.frame,
                kind: "rot_spike".into(),
                detail: format!(
                    "{rot_deg:.1} deg/f > {:.1} deg/f (f={} -> f={})",
                    thresholds.max_rot_deg_per_frame, prev.frame, kf.frame
                ),
            });
        }
        if pos_cm > thresholds.max_pos_cm_per_frame {
            violations.push(AuditViolation {
                bone_name: name.to_owned(),
                frame: kf.frame,
                kind: "pos_spike".into(),
                detail: format!(
                    "{pos_cm:.2} cm/f > {:.1} cm/f (f={} -> f={})",
                    thresholds.max_pos_cm_per_frame, prev.frame, kf.frame
                ),
            });
        }
    }

    BoneStats {
        bone_name: name.to_owned(),
        keyframe_count: track.len(),
        max_rot_deg,
        worst_rot_frame,
        max_pos_cm,
        worst_pos_frame,
        hemisphere_flips,
        cut_count,
    }
}

/// Audit every bone track of a `VmdMotion` against strict continuity & sanity invariants.
#[must_use]
pub fn audit_vmd(motion: &VmdMotion, thresholds: &AuditThresholds) -> AuditReport {
    let mut by_bone: BTreeMap<&str, Vec<&BoneKeyframe>> = BTreeMap::new();
    for kf in &motion.bone_frames {
        by_bone.entry(kf.bone_name.as_str()).or_default().push(kf);
    }

    let mut bones = Vec::with_capacity(by_bone.len());
    let mut violations = Vec::new();
    for (name, mut track) in by_bone {
        track.sort_by_key(|k| k.frame);
        bones.push(audit_bone_track(name, &track, thresholds, &mut violations));
    }

    AuditReport {
        total_keyframes: motion.bone_frames.len(),
        bone_count: bones.len(),
        passed: violations.is_empty(),
        bones,
        violations,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Vec3;

    #[test]
    fn audit_catches_58_deg_knee_spike_and_hemisphere_flip() {
        let q0 = Quat::IDENTITY;
        let q1 = Quat::from_axis_angle(Vec3::Y, 58.0_f64.to_radians());
        let q2 = Quat::new(-q1.x, -q1.y, -q1.z, -q1.w);
        let motion = VmdMotion {
            bone_frames: vec![
                BoneKeyframe::new("右ひざ", 0, Vec3::ZERO, q0),
                BoneKeyframe::new("右ひざ", 1, Vec3::ZERO, q1),
                BoneKeyframe::new("右ひざ", 2, Vec3::ZERO, q2),
            ],
            ..Default::default()
        };
        let report = audit_vmd(&motion, &AuditThresholds::default());
        assert!(
            !report.passed,
            "audit must fail on 58 deg knee jump and hemisphere flip"
        );
        assert!(
            report.violations.iter().any(|v| v.kind == "rot_spike"),
            "expected rot_spike violation"
        );
        assert!(
            report
                .violations
                .iter()
                .any(|v| v.kind == "hemisphere_flip"),
            "expected hemisphere_flip violation"
        );
    }

    #[test]
    fn audit_allows_explicit_stepped_cut() {
        let q0 = Quat::IDENTITY;
        let q1 = Quat::from_axis_angle(Vec3::Y, std::f64::consts::PI);
        let mut kf1 = BoneKeyframe::new("下半身", 1, Vec3::ZERO, q1);
        kf1.interpolation = STEPPED_INTERP;
        let motion = VmdMotion {
            bone_frames: vec![BoneKeyframe::new("下半身", 0, Vec3::ZERO, q0), kf1],
            ..Default::default()
        };
        let report = audit_vmd(&motion, &AuditThresholds::default());
        assert!(report.passed, "explicit stepped cut should not be flagged");
        assert_eq!(report.bones[0].cut_count, 1, "expected 1 recorded cut");
    }
}
