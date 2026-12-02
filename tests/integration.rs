//! Clean-room integration tests for `anim-to-vmd`:
//! synthetic animations, A-pose FK verification, 360-degree spin continuity,
//! jump-cut stepped interpolation, archive/CLI end-to-end tests, and corrupt-input guards.

use anim_to_vmd::{
    audit::{AuditThresholds, audit_vmd},
    humanoid::{HumanBone, decode_humanoid_frame},
    math::{Quat, Vec3},
    retarget::{LegMode, RetargetConfig, retarget_clip_to_vmd},
    unity_anim::parse_anim_yaml,
    vmd::{STEPPED_INTERP, VMD_MAGIC_V2, VmdError, VmdMotion},
};
use flate2::{Compression, write::GzEncoder};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::process::Command;
use tempfile::TempDir;

fn append_curve(buf: &mut String, attr: &str, pts: &[(f64, f64)]) {
    append_curve_with_slopes(buf, attr, pts, false);
}

fn append_curve_with_slopes(buf: &mut String, attr: &str, pts: &[(f64, f64)], stepped: bool) {
    buf.push_str(
        "  - serializedVersion: 2\n    curve:\n      serializedVersion: 2\n      m_Curve:\n",
    );
    let slope = if stepped { "Infinity" } else { "0" };
    for &(t, v) in pts {
        let _ = writeln!(
            buf,
            "      - serializedVersion: 3\n        time: {t}\n        value: {v}\n        inSlope: {slope}\n        outSlope: {slope}\n        tangentMode: 0\n        weightedMode: 0\n        inWeight: 0.33333334\n        outWeight: 0.33333334"
        );
    }
    let _ = writeln!(
        buf,
        "      m_PreInfinity: 2\n      m_PostInfinity: 2\n      m_RotationOrder: 4\n    attribute: {attr}\n    path: \n    classID: 95"
    );
}

fn build_synthetic_wave_anim() -> String {
    let mut s = String::from(
        "%YAML 1.1\n%TAG !u! tag:unity3d.com,2011:\n--- !u!74 &7400000\nAnimationClip:\n  m_Name: SyntheticWave\n  m_SampleRate: 60\n  m_FloatCurves:\n",
    );
    let specs: &[(&str, &[(f64, f64)])] = &[
        ("RootT.x", &[(0.0, -0.05), (0.5, 0.05), (1.0, -0.05)]),
        ("RootT.y", &[(0.0, 0.92), (0.5, 0.88), (1.0, 0.92)]),
        ("RootT.z", &[(0.0, 0.0), (1.0, 0.0)]),
        ("RootQ.x", &[(0.0, 0.0), (1.0, 0.0)]),
        ("RootQ.y", &[(0.0, 0.0), (1.0, 0.0)]),
        ("RootQ.z", &[(0.0, 0.0), (1.0, 0.0)]),
        ("RootQ.w", &[(0.0, 1.0), (1.0, 1.0)]),
        ("Left Arm Down-Up", &[(0.0, 0.2), (0.5, 0.8), (1.0, 0.2)]),
        ("Right Arm Down-Up", &[(0.0, 0.2), (0.5, 0.8), (1.0, 0.2)]),
        (
            "Left Lower Leg Stretch",
            &[(0.0, 0.7), (0.5, 1.08), (1.0, 0.7)],
        ),
        (
            "Right Lower Leg Stretch",
            &[(0.0, 0.9), (0.5, 0.5), (1.0, 0.9)],
        ),
        ("LeftFootT.x", &[(0.0, -0.10), (1.0, -0.10)]),
        ("LeftFootT.y", &[(0.0, -0.92), (1.0, -0.92)]),
        ("LeftFootT.z", &[(0.0, 0.0), (1.0, 0.0)]),
        ("RightFootT.x", &[(0.0, 0.10), (1.0, 0.10)]),
        ("RightFootT.y", &[(0.0, -0.92), (1.0, -0.92)]),
        ("RightFootT.z", &[(0.0, 0.0), (1.0, 0.0)]),
    ];
    for &(attr, pts) in specs {
        append_curve(&mut s, attr, pts);
    }
    s.push_str(
        "  m_AnimationClipSettings:\n    m_StartTime: 0\n    m_StopTime: 1.0\n    m_LoopTime: 1\n",
    );
    s
}

#[test]
fn synthetic_anim_retargets_cleanly_in_both_ik_and_fk_modes() {
    let yaml = build_synthetic_wave_anim();
    let clip = parse_anim_yaml(&yaml, "synthetic_wave.anim").unwrap();

    for leg_mode in [LegMode::Ik, LegMode::Fk] {
        let cfg = RetargetConfig {
            fps: 60.0,
            leg_mode,
            ..Default::default()
        };
        let vmd = retarget_clip_to_vmd(&clip, &cfg);
        let bytes = vmd.to_bytes().unwrap();
        let roundtrip = VmdMotion::from_bytes(&bytes).unwrap();
        assert_eq!(
            roundtrip.bone_frames.len(),
            vmd.bone_frames.len(),
            "keyframe count mismatch after roundtrip"
        );

        let report = audit_vmd(
            &roundtrip,
            &AuditThresholds {
                max_rot_deg_per_frame: 10.0,
                max_pos_cm_per_frame: 3.0,
                forbid_hemisphere_flips: true,
            },
        );
        assert!(
            report.passed,
            "synthetic wave audit failed in {leg_mode:?}: {:?}",
            report.violations
        );

        let ik_state = &roundtrip.display_ik_frames[0].ik_states;
        let expected_ik = leg_mode == LegMode::Ik;
        assert!(
            ik_state
                .iter()
                .any(|s| s.bone_name == "左足ＩＫ" && s.enabled == expected_ik),
            "expected 左足ＩＫ enabled={expected_ik} in {leg_mode:?}"
        );
    }
}

#[test]
fn knee_hyperextension_muscle_over_one_never_flips_direction() {
    let yaml = build_synthetic_wave_anim();
    let clip = parse_anim_yaml(&yaml, "synthetic_wave.anim").unwrap();
    let mut prev: Option<Quat> = None;
    for i in 0..=60 {
        let t = f64::from(i) / 60.0;
        let fr = decode_humanoid_frame(&clip, t);
        let q = *fr.world_rot.get(&HumanBone::LeftLowerLeg).unwrap();
        if let Some(p) = prev {
            let deg = p.angle_deg(q);
            assert!(
                deg < 5.0,
                "hyperextension caused knee discontinuity at i={i}: {deg:.2} deg"
            );
        }
        prev = Some(q);
    }
}

#[test]
fn a_pose_arm_alignment_matches_tpose_and_raised_arms_in_three_js_fk() {
    // At t=0: T-pose (Arm Down-Up = +0.25 => 0 deg, Arm Front-Back = +0.25 => 0 deg).
    // At t=1: Arms raised +90 deg straight up (Arm Down-Up = +1.375 => -20 + 1.375*80 = +90 deg).
    let mut s = String::from(
        "%YAML 1.1\n%TAG !u! tag:unity3d.com,2011:\n--- !u!74 &7400000\nAnimationClip:\n  m_Name: ArmCheck\n  m_SampleRate: 60\n  m_FloatCurves:\n",
    );
    append_curve(&mut s, "RootQ.w", &[(0.0, 1.0), (1.0, 1.0)]);
    append_curve(&mut s, "Left Arm Down-Up", &[(0.0, 0.25), (1.0, 1.375)]);
    append_curve(&mut s, "Right Arm Down-Up", &[(0.0, 0.25), (1.0, 1.375)]);
    append_curve(&mut s, "Left Arm Front-Back", &[(0.0, 0.25), (1.0, 0.25)]);
    append_curve(&mut s, "Right Arm Front-Back", &[(0.0, 0.25), (1.0, 0.25)]);
    append_curve(&mut s, "Left Forearm Stretch", &[(0.0, 1.0), (1.0, 1.0)]);
    append_curve(&mut s, "Right Forearm Stretch", &[(0.0, 1.0), (1.0, 1.0)]);
    s.push_str(
        "  m_AnimationClipSettings:\n    m_StartTime: 0\n    m_StopTime: 1.0\n    m_LoopTime: 0\n",
    );

    let clip = parse_anim_yaml(&s, "arm_check.anim").unwrap();
    let rest_deg = 33.5_f64;
    let vmd = retarget_clip_to_vmd(
        &clip,
        &RetargetConfig {
            fps: 10.0,
            arm_rest_deg: rest_deg,
            include_fingers: false,
            ..Default::default()
        },
    );

    let find_q = |name: &str, frame: u32| -> Quat {
        vmd.bone_frames
            .iter()
            .find(|kf| kf.bone_name == name && kf.frame == frame)
            .unwrap()
            .rot_quat()
            .mmd_to_three()
    };

    let rad = rest_deg.to_radians();
    let left_rest_dir = Vec3::new(rad.cos(), -rad.sin(), 0.0);
    let right_rest_dir = Vec3::new(-rad.cos(), -rad.sin(), 0.0);

    // Frame 0 (T-pose): left arm points +X, right arm points -X in Three.js (+X left)
    let l0 = find_q("左腕", 0).rotate_vec(left_rest_dir);
    let r0 = find_q("右腕", 0).rotate_vec(right_rest_dir);
    assert!(
        l0.distance(Vec3::X) < 1e-4,
        "T-pose left arm should point +X, got {l0:?}"
    );
    assert!(
        r0.distance(-Vec3::X) < 1e-4,
        "T-pose right arm should point -X, got {r0:?}"
    );

    // Frame 10 (t=1.0, +90 deg up): both arms point straight up +Y
    let l1 = find_q("左腕", 10).rotate_vec(left_rest_dir);
    let r1 = find_q("右腕", 10).rotate_vec(right_rest_dir);
    assert!(
        l1.distance(Vec3::Y) < 1e-4,
        "raised left arm should point +Y, got {l1:?}"
    );
    assert!(
        r1.distance(Vec3::Y) < 1e-4,
        "raised right arm should point +Y, got {r1:?}"
    );
}

#[test]
fn full_360_degree_root_spin_maintains_hemisphere_continuity() {
    let mut s = String::from(
        "%YAML 1.1\n%TAG !u! tag:unity3d.com,2011:\n--- !u!74 &7400000\nAnimationClip:\n  m_Name: FullSpin\n  m_SampleRate: 60\n  m_FloatCurves:\n",
    );
    let n = 60usize;
    let mut qy = Vec::with_capacity(n + 1);
    let mut qw = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let t = (f64::from(u32::try_from(i).unwrap())) / 30.0;
        let angle = std::f64::consts::TAU * (t / 2.0);
        qy.push((t, (angle * 0.5).sin()));
        qw.push((t, (angle * 0.5).cos()));
    }
    append_curve(&mut s, "RootQ.x", &[(0.0, 0.0), (2.0, 0.0)]);
    append_curve(&mut s, "RootQ.y", &qy);
    append_curve(&mut s, "RootQ.z", &[(0.0, 0.0), (2.0, 0.0)]);
    append_curve(&mut s, "RootQ.w", &qw);
    s.push_str(
        "  m_AnimationClipSettings:\n    m_StartTime: 0\n    m_StopTime: 2.0\n    m_LoopTime: 1\n",
    );

    let clip = parse_anim_yaml(&s, "full_spin.anim").unwrap();
    let vmd = retarget_clip_to_vmd(
        &clip,
        &RetargetConfig {
            fps: 60.0,
            include_fingers: false,
            ..Default::default()
        },
    );
    let report = audit_vmd(
        &vmd,
        &AuditThresholds {
            max_rot_deg_per_frame: 10.0,
            max_pos_cm_per_frame: 5.0,
            forbid_hemisphere_flips: true,
        },
    );
    assert!(
        report.passed,
        "360-deg spin should have zero hemisphere flips or spikes: {:?}",
        report.violations
    );
}

#[test]
fn jump_cut_emits_stepped_interpolation_and_passes_audit() {
    let mut s = String::from(
        "%YAML 1.1\n%TAG !u! tag:unity3d.com,2011:\n--- !u!74 &7400000\nAnimationClip:\n  m_Name: JumpCut\n  m_SampleRate: 60\n  m_FloatCurves:\n",
    );
    append_curve_with_slopes(
        &mut s,
        "RootQ.y",
        &[(0.0, 0.0), (0.5, 1.0), (1.0, 1.0)],
        true,
    );
    append_curve_with_slopes(
        &mut s,
        "RootQ.w",
        &[(0.0, 1.0), (0.5, 0.0), (1.0, 0.0)],
        true,
    );
    append_curve_with_slopes(
        &mut s,
        "RootT.x",
        &[(0.0, 0.0), (0.5, 0.8), (1.0, 0.8)],
        true,
    );
    append_curve_with_slopes(&mut s, "RootT.y", &[(0.0, 0.9), (1.0, 0.9)], true);
    s.push_str(
        "  m_AnimationClipSettings:\n    m_StartTime: 0\n    m_StopTime: 1.0\n    m_LoopTime: 0\n",
    );

    let clip = parse_anim_yaml(&s, "jump_cut.anim").unwrap();
    let vmd = retarget_clip_to_vmd(
        &clip,
        &RetargetConfig {
            fps: 30.0,
            include_fingers: false,
            ..Default::default()
        },
    );
    let report = audit_vmd(&vmd, &AuditThresholds::default());
    assert!(
        report.passed,
        "stepped jump cut must pass audit: {:?}",
        report.violations
    );
    let by_bone: BTreeMap<&str, usize> = report
        .bones
        .iter()
        .map(|b| (b.bone_name.as_str(), b.cut_count))
        .collect();
    assert_eq!(by_bone["下半身"], 1, "expected 1 cut on 下半身");
    assert_eq!(by_bone["センター"], 1, "expected 1 cut on センター");
    assert!(
        vmd.bone_frames
            .iter()
            .any(|kf| kf.bone_name == "下半身" && kf.interpolation == STEPPED_INTERP),
        "expected STEPPED_INTERP keyframe on cut boundary"
    );
}

#[test]
fn corrupt_vmd_header_and_bogus_counts_return_clean_errors() {
    assert!(
        matches!(
            VmdMotion::from_bytes(b"not a vmd file at all!!!!!!!!!!"),
            Err(VmdError::InvalidHeader)
        ),
        "bad magic should return InvalidHeader"
    );

    let mut bogus = Vec::new();
    bogus.extend_from_slice(VMD_MAGIC_V2);
    bogus.extend_from_slice(&[0u8; 20]);
    bogus.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    assert!(
        matches!(
            VmdMotion::from_bytes(&bogus),
            Err(VmdError::TruncatedSection { .. })
        ),
        "huge bone count in tiny buffer must return TruncatedSection instead of OOM"
    );
}

fn build_synthetic_zip(
    dir: &std::path::Path,
) -> Result<std::path::PathBuf, Box<dyn std::error::Error>> {
    let anim_yaml = build_synthetic_wave_anim();
    let mut pkg_bytes = Vec::new();
    {
        let gz = GzEncoder::new(&mut pkg_bytes, Compression::default());
        let mut tar = tar::Builder::new(gz);
        let pathname = b"Assets/Synthetic/Wave.anim\n";
        let mut h1 = tar::Header::new_gnu();
        h1.set_size(u64::try_from(pathname.len())?);
        h1.set_cksum();
        tar.append_data(&mut h1, "deadbeef01/pathname", &pathname[..])?;

        let asset = anim_yaml.as_bytes();
        let mut h2 = tar::Header::new_gnu();
        h2.set_size(u64::try_from(asset.len())?);
        h2.set_cksum();
        tar.append_data(&mut h2, "deadbeef01/asset", asset)?;
        tar.into_inner()?.finish()?;
    }

    let zip_path = dir.join("synthetic_pack.zip");
    {
        let f = std::fs::File::create(&zip_path)?;
        let mut zw = zip::ZipWriter::new(f);
        let opts = zip::write::SimpleFileOptions::default();
        zw.start_file("bundle.unitypackage", opts)?;
        zw.write_all(&pkg_bytes)?;
        zw.finish()?;
    }
    Ok(zip_path)
}

#[test]
fn cli_inspect_convert_and_verify_work_end_to_end_on_zip_unitypackage() {
    let dir = TempDir::new().unwrap();
    let zip_path = build_synthetic_zip(dir.path()).unwrap();
    let bin = env!("CARGO_BIN_EXE_anim-to-vmd");
    let vmd_out = dir.path().join("wave.vmd");

    let inspect = Command::new(bin)
        .args(["inspect", zip_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        inspect.status.success(),
        "inspect failed: {}",
        String::from_utf8_lossy(&inspect.stderr)
    );
    let inspect_stdout = String::from_utf8_lossy(&inspect.stdout);
    assert!(
        inspect_stdout.contains("Assets/Synthetic/Wave.anim"),
        "inspect output missing clip path: {inspect_stdout}"
    );

    let convert = Command::new(bin)
        .args([
            "convert",
            zip_path.to_str().unwrap(),
            "--clip",
            "Wave.anim",
            "--fps",
            "60",
            "-o",
            vmd_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        convert.status.success(),
        "convert failed: {}",
        String::from_utf8_lossy(&convert.stderr)
    );

    let verify = Command::new(bin)
        .args(["verify", vmd_out.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(
        verify.status.success(),
        "verify failed: {}",
        String::from_utf8_lossy(&verify.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&verify.stdout).unwrap();
    assert_eq!(
        report["passed"].as_bool(),
        Some(true),
        "CLI verify JSON must report passed=true"
    );
}

#[test]
fn cli_convert_defaults_to_persistent_motions_directory_when_out_omitted() {
    let dir = TempDir::new().unwrap();
    let zip_path = build_synthetic_zip(dir.path()).unwrap();
    let bin = env!("CARGO_BIN_EXE_anim-to-vmd");

    let custom_dir = dir.path().join("persistent_motions");
    let convert_env = Command::new(bin)
        .env("ANIM_TO_VMD_OUT_DIR", &custom_dir)
        .args([
            "convert",
            zip_path.to_str().unwrap(),
            "--clip",
            "Wave.anim",
            "--fps",
            "60",
        ])
        .output()
        .unwrap();
    assert!(
        convert_env.status.success(),
        "convert without --out (ANIM_TO_VMD_OUT_DIR) failed: {}",
        String::from_utf8_lossy(&convert_env.stderr)
    );
    let expected_env_vmd = custom_dir.join("SyntheticWave.vmd");
    assert!(
        expected_env_vmd.is_file(),
        "expected persistent VMD at {}",
        expected_env_vmd.display()
    );

    let xdg_dir = dir.path().join("xdg_data");
    let convert_xdg = Command::new(bin)
        .env_remove("ANIM_TO_VMD_OUT_DIR")
        .env("XDG_DATA_HOME", &xdg_dir)
        .args([
            "convert",
            zip_path.to_str().unwrap(),
            "--clip",
            "Wave.anim",
            "--fps",
            "60",
        ])
        .output()
        .unwrap();
    assert!(
        convert_xdg.status.success(),
        "convert without --out (XDG_DATA_HOME) failed: {}",
        String::from_utf8_lossy(&convert_xdg.stderr)
    );
    let expected_xdg_vmd = xdg_dir.join("anim-to-vmd/motions/SyntheticWave.vmd");
    assert!(
        expected_xdg_vmd.is_file(),
        "expected XDG persistent VMD at {}",
        expected_xdg_vmd.display()
    );
}
