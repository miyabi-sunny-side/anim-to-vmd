//! `anim-to-vmd`: Single-binary CLI for converting Unity Humanoid `.anim` / `.unitypackage`
//! motion clips into standard MMD `.vmd` files with built-in whole-skeleton continuity auditing.

use anim_to_vmd::{
    audit::{AuditThresholds, audit_vmd},
    retarget::{LegMode, RetargetConfig, retarget_clip_to_vmd},
    unity_anim::{list_anim_entries, load_anim, parse_anim_yaml},
    vmd::VmdMotion,
};
use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(name = "anim-to-vmd", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Args)]
struct ConvertArgs {
    /// Path to input `.anim`, `.unitypackage`, or `.zip`
    input: PathBuf,
    /// Output `.vmd` path
    #[arg(short, long)]
    out: PathBuf,
    /// Substring/suffix to select a specific `.anim` inside an archive
    #[arg(long)]
    clip: Option<String>,
    /// Output frame rate (30 = MMD standard, 60 = native 60fps)
    #[arg(long, default_value_t = 30.0)]
    fps: f64,
    /// Leg retargeting mode (`ik` or `fk`)
    #[arg(long, value_enum, default_value_t = LegMode::Ik)]
    legs: LegMode,
    /// Target MMD model resting arm downward angle in degrees
    #[arg(long, default_value_t = 33.5)]
    arm_rest_deg: f64,
    /// Target MMD model resting foot X half-width in metres (`左足ＩＫ` rest X)
    #[arg(long, default_value_t = 0.0789)]
    foot_rest_x: f64,
    /// Optional Unity standing root Y in metres (auto-read from `--standing-clip` if provided)
    #[arg(long)]
    rest_root_y: Option<f64>,
    /// Optional clip filter for a standing pose inside the same archive to calibrate rest root Y
    #[arg(long)]
    standing_clip: Option<String>,
    /// Position scale multiplier from Unity metres to target MMD model scale
    #[arg(long, default_value_t = 1.0)]
    scale: f64,
    /// Optional duration override in seconds (e.g. 8.20)
    #[arg(long)]
    duration: Option<f64>,
    /// Model name stored in VMD header (Shift-JIS, <= 20 bytes)
    #[arg(long, default_value = "Model")]
    model_name: String,
    /// Exclude finger bone tracks
    #[arg(long)]
    no_fingers: bool,
    /// Maximum allowed non-cut bone rotation jump in deg/frame for built-in audit gate
    #[arg(long, default_value_t = 35.0)]
    max_rot_deg: f64,
    /// Maximum allowed non-cut bone position jump in cm/frame for built-in audit gate
    #[arg(long, default_value_t = 15.0)]
    max_pos_cm: f64,
    /// Skip failing on audit violations (still prints report)
    #[arg(long)]
    allow_audit_warnings: bool,
}

#[derive(Subcommand)]
enum Command {
    /// Convert a Unity Humanoid `.anim`, `.unitypackage`, or `.zip` clip into a `.vmd` file.
    Convert(ConvertArgs),
    /// Inspect `.anim` clips inside a `.anim`, `.unitypackage`, or `.zip` archive.
    Inspect { input: PathBuf },
    /// Audit an existing `.vmd` file for rotation/position spikes, hemisphere flips, and NaNs.
    Verify {
        vmd_path: PathBuf,
        #[arg(long, default_value_t = 35.0)]
        max_rot_deg: f64,
        #[arg(long, default_value_t = 15.0)]
        max_pos_cm: f64,
        #[arg(long)]
        json: bool,
    },
}

fn run_convert(args: &ConvertArgs) -> Result<()> {
    let anim = load_anim(&args.input, args.clip.as_deref())
        .with_context(|| format!("failed to load anim from {}", args.input.display()))?;
    let resolved_rest_y = if let Some(y) = args.rest_root_y {
        Some(y)
    } else if let Some(st_filter) = args.standing_clip.as_deref() {
        let st = load_anim(&args.input, Some(st_filter))?;
        Some(st.eval("RootT.y", st.start_time))
    } else {
        None
    };

    let cfg = RetargetConfig {
        fps: args.fps,
        leg_mode: args.legs,
        arm_rest_deg: args.arm_rest_deg,
        rest_root_y: resolved_rest_y,
        rest_foot_x: args.foot_rest_x,
        position_scale: args.scale,
        model_name: args.model_name.clone(),
        duration_override: args.duration,
        include_fingers: !args.no_fingers,
        ..Default::default()
    };
    let vmd = retarget_clip_to_vmd(&anim, &cfg);
    let thresholds = AuditThresholds {
        max_rot_deg_per_frame: args.max_rot_deg,
        max_pos_cm_per_frame: args.max_pos_cm,
        forbid_hemisphere_flips: true,
    };
    let report = audit_vmd(&vmd, &thresholds);
    let bytes = vmd.to_bytes().context("failed to serialize VMD")?;
    if let Some(parent) = args.out.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(&args.out, &bytes)
        .with_context(|| format!("failed to write {}", args.out.display()))?;

    println!(
        "Wrote {} ({} bytes, {} bone keyframes across {} bones, fps={})",
        args.out.display(),
        bytes.len(),
        report.total_keyframes,
        report.bone_count,
        args.fps
    );
    if !report.passed {
        eprintln!(
            "AUDIT FAILED: {} violation(s) detected:",
            report.violations.len()
        );
        for v in report.violations.iter().take(20) {
            eprintln!(
                "  [{}] {} @f={}: {}",
                v.kind, v.bone_name, v.frame, v.detail
            );
        }
        if !args.allow_audit_warnings {
            bail!(
                "motion audit failed with {} violations",
                report.violations.len()
            );
        }
    }
    Ok(())
}

fn run_inspect(input: &Path) -> Result<()> {
    let entries = list_anim_entries(input)?;
    println!(
        "Found {} .anim clip(s) in {}:",
        entries.len(),
        input.display()
    );
    for entry in entries {
        let parsed = parse_anim_yaml(&entry.content, &entry.pathname)?;
        println!(
            "  {} | name={} | rate={}fps | stop={:.4}s | loop={} | curves={} | keyframes={}",
            entry.pathname,
            parsed.name,
            parsed.sample_rate,
            parsed.stop_time,
            parsed.loop_time,
            parsed.curves.len(),
            parsed.total_keyframes
        );
    }
    Ok(())
}

fn run_verify(vmd_path: &Path, max_rot_deg: f64, max_pos_cm: f64, json: bool) -> Result<()> {
    let bytes =
        fs::read(vmd_path).with_context(|| format!("failed to read {}", vmd_path.display()))?;
    let vmd = VmdMotion::from_bytes(&bytes)?;
    let thresholds = AuditThresholds {
        max_rot_deg_per_frame: max_rot_deg,
        max_pos_cm_per_frame: max_pos_cm,
        forbid_hemisphere_flips: true,
    };
    let report = audit_vmd(&vmd, &thresholds);
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "VMD Audit: {} ({} bones, {} keyframes) -> {}",
            vmd_path.display(),
            report.bone_count,
            report.total_keyframes,
            if report.passed { "PASS" } else { "FAIL" }
        );
        for b in &report.bones {
            println!(
                "  {:12} kfs={:4} maxRot={:6.2}deg(@{:4}) maxPos={:6.2}cm(@{:4}) cuts={} flips={}",
                b.bone_name,
                b.keyframe_count,
                b.max_rot_deg,
                b.worst_rot_frame,
                b.max_pos_cm,
                b.worst_pos_frame,
                b.cut_count,
                b.hemisphere_flips
            );
        }
        for v in report.violations.iter().take(30) {
            eprintln!(
                "  VIOLATION [{}] {} @f={}: {}",
                v.kind, v.bone_name, v.frame, v.detail
            );
        }
    }
    if !report.passed {
        bail!(
            "VMD verification failed with {} violations",
            report.violations.len()
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Convert(args) => run_convert(&args),
        Command::Inspect { input } => run_inspect(&input),
        Command::Verify {
            vmd_path,
            max_rot_deg,
            max_pos_cm,
            json,
        } => run_verify(&vmd_path, max_rot_deg, max_pos_cm, json),
    }
}
