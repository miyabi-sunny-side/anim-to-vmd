//! Lossless Unity YAML `.anim` / `.unitypackage` / `.zip` parser and curve evaluator.
//!
//! Handles:
//! - Standard cubic Hermite tangents (`weightedMode == 0`)
//! - Weighted cubic Bezier tangents (`weightedMode != 0`, solved via Newton-Raphson)
//! - Constant / stepped tangents (`inSlope` or `outSlope` is `Infinity`, `-Infinity`, or `NaN`)
//! - Strict lossless keyframe count verification against raw YAML lines

use flate2::read::GzDecoder;
use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::fs;
use std::io::{Cursor, Read};
use std::path::Path;
use tar::Archive;
use thiserror::Error;
use zip::ZipArchive;

#[derive(Debug, Error)]
pub enum AnimError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("ZIP archive error: {0}")]
    Zip(#[from] zip::result::ZipError),
    #[error("no .anim clip found matching filter {filter:?} in {source_name}")]
    ClipNotFound {
        source_name: String,
        filter: Option<String>,
    },
    #[error("no m_FloatCurves section found in .anim clip")]
    MissingFloatCurves,
    #[error("keyframe parser mismatch: parsed {parsed} keyframes vs {raw} raw YAML entries")]
    KeyframeCountMismatch { parsed: usize, raw: usize },
    #[error("invalid float value in YAML: {0}")]
    InvalidFloat(String),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Keyframe {
    pub time: f64,
    pub value: f64,
    pub in_slope: f64,
    pub out_slope: f64,
    pub tangent_mode: u32,
    pub weighted_mode: u8,
    pub in_weight: f64,
    pub out_weight: f64,
}

#[derive(Debug, Clone)]
pub struct AnimationCurve {
    pub attribute: String,
    pub path: String,
    pub class_id: u32,
    pub keyframes: Vec<Keyframe>,
}

impl AnimationCurve {
    /// Evaluate the curve at time `t` using Unity's exact `AnimationCurve` interpolation rules.
    #[must_use]
    pub fn evaluate(&self, t: f64) -> f64 {
        let pts = &self.keyframes;
        if pts.is_empty() {
            return 0.0;
        }
        if t <= pts[0].time {
            return pts[0].value;
        }
        let last = pts.len() - 1;
        if t >= pts[last].time {
            return pts[last].value;
        }
        let mut lo = 0usize;
        let mut hi = last;
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if pts[mid].time <= t {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let k0 = pts[lo];
        let k1 = pts[hi];

        if !k0.out_slope.is_finite() || !k1.in_slope.is_finite() {
            return k0.value;
        }
        let dt = k1.time - k0.time;
        if dt <= 1e-12 {
            return k0.value;
        }

        let use_out_w = (k0.weighted_mode & 2) != 0;
        let use_in_w = (k1.weighted_mode & 1) != 0;
        if !use_out_w && !use_in_w {
            let u = (t - k0.time) / dt;
            let u2 = u * u;
            let u3 = u2 * u;
            return (2.0 * u3 - 3.0 * u2 + 1.0) * k0.value
                + (u3 - 2.0 * u2 + u) * dt * k0.out_slope
                + (-2.0 * u3 + 3.0 * u2) * k1.value
                + (u3 - u2) * dt * k1.in_slope;
        }

        let w0 = if use_out_w {
            k0.out_weight.clamp(0.0, 1.0)
        } else {
            1.0 / 3.0
        };
        let w1 = if use_in_w {
            k1.in_weight.clamp(0.0, 1.0)
        } else {
            1.0 / 3.0
        };
        eval_weighted_bezier(k0, k1, dt, w0, w1, t - k0.time)
    }
}

/// Evaluate Unity's weighted cubic Bezier curve between `k0` and `k1`.
fn eval_weighted_bezier(
    k0: Keyframe,
    k1: Keyframe,
    dt: f64,
    w0: f64,
    w1: f64,
    x_target: f64,
) -> f64 {
    let x1 = w0 * dt;
    let x2 = (1.0 - w1) * dt;
    let y1 = k0.value + k0.out_slope * w0 * dt;
    let y2 = k1.value - k1.in_slope * w1 * dt;

    let mut u = (x_target / dt).clamp(0.0, 1.0);
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    for _ in 0..16 {
        let om = 1.0 - u;
        let x = 3.0 * om * om * u * x1 + 3.0 * om * u * u * x2 + u * u * u * dt;
        let err = x - x_target;
        if err.abs() < 1e-11 {
            break;
        }
        if err < 0.0 {
            lo = u;
        } else {
            hi = u;
        }
        let dx = 3.0 * om * om * x1 + 6.0 * om * u * (x2 - x1) + 3.0 * u * u * (dt - x2);
        if dx.abs() > 1e-12 {
            let next = u - err / dx;
            u = if next > lo && next < hi {
                next
            } else {
                0.5 * (lo + hi)
            };
        } else {
            u = 0.5 * (lo + hi);
        }
    }
    let om = 1.0 - u;
    om * om * om * k0.value + 3.0 * om * om * u * y1 + 3.0 * om * u * u * y2 + u * u * u * k1.value
}

#[derive(Debug, Clone)]
pub struct UnityAnimClip {
    pub name: String,
    pub source_path: String,
    pub sample_rate: f64,
    pub start_time: f64,
    pub stop_time: f64,
    pub loop_time: bool,
    pub curves: BTreeMap<String, AnimationCurve>,
    pub total_keyframes: usize,
}

impl UnityAnimClip {
    #[must_use]
    pub fn eval(&self, attr: &str, t: f64) -> f64 {
        self.curves.get(attr).map_or(0.0, |c| c.evaluate(t))
    }

    #[must_use]
    pub fn has_curve(&self, attr: &str) -> bool {
        self.curves.contains_key(attr)
    }

    #[must_use]
    pub fn duration(&self) -> f64 {
        (self.stop_time - self.start_time).max(0.0)
    }
}

#[derive(Debug, Clone)]
pub struct ArchiveClipEntry {
    pub pathname: String,
    pub content: String,
}

fn parse_yaml_f64(raw: &str) -> Result<f64, AnimError> {
    let s = raw.trim();
    match s {
        "Infinity" | "+Infinity" | ".inf" | "+.inf" => Ok(f64::INFINITY),
        "-Infinity" | "-.inf" => Ok(f64::NEG_INFINITY),
        "NaN" | ".nan" => Ok(f64::NAN),
        _ => s
            .parse::<f64>()
            .map_err(|_| AnimError::InvalidFloat(s.to_owned())),
    }
}

struct KeyframeBuilder {
    active: bool,
    has_time: bool,
    time: f64,
    value: f64,
    in_slope: f64,
    out_slope: f64,
    tangent_mode: u32,
    weighted_mode: u8,
    in_weight: f64,
    out_weight: f64,
}

impl KeyframeBuilder {
    fn new() -> Self {
        Self {
            active: false,
            has_time: false,
            time: 0.0,
            value: 0.0,
            in_slope: 0.0,
            out_slope: 0.0,
            tangent_mode: 0,
            weighted_mode: 0,
            in_weight: 1.0 / 3.0,
            out_weight: 1.0 / 3.0,
        }
    }

    fn start(&mut self, out: &mut Vec<Keyframe>) {
        self.flush(out);
        *self = Self::new();
        self.active = true;
    }

    fn flush(&mut self, out: &mut Vec<Keyframe>) {
        if self.active && self.has_time {
            out.push(Keyframe {
                time: self.time,
                value: self.value,
                in_slope: self.in_slope,
                out_slope: self.out_slope,
                tangent_mode: self.tangent_mode,
                weighted_mode: self.weighted_mode,
                in_weight: self.in_weight,
                out_weight: self.out_weight,
            });
        }
        self.active = false;
        self.has_time = false;
    }

    fn parse_field(&mut self, trimmed: &str) -> Result<bool, AnimError> {
        if let Some(v) = trimmed.strip_prefix("time:") {
            self.time = parse_yaml_f64(v)?;
            self.has_time = true;
            return Ok(true);
        }
        if let Some(v) = trimmed.strip_prefix("value:") {
            self.value = parse_yaml_f64(v)?;
            return Ok(true);
        }
        if let Some(v) = trimmed.strip_prefix("inSlope:") {
            self.in_slope = parse_yaml_f64(v)?;
            return Ok(true);
        }
        if let Some(v) = trimmed.strip_prefix("outSlope:") {
            self.out_slope = parse_yaml_f64(v)?;
            return Ok(true);
        }
        if let Some(v) = trimmed.strip_prefix("tangentMode:") {
            self.tangent_mode = v.trim().parse().unwrap_or(0);
            return Ok(true);
        }
        if let Some(v) = trimmed.strip_prefix("weightedMode:") {
            self.weighted_mode = v.trim().parse().unwrap_or(0);
            return Ok(true);
        }
        if let Some(v) = trimmed.strip_prefix("inWeight:") {
            self.in_weight = parse_yaml_f64(v)?;
            return Ok(true);
        }
        if let Some(v) = trimmed.strip_prefix("outWeight:") {
            self.out_weight = parse_yaml_f64(v)?;
            return Ok(true);
        }
        Ok(false)
    }
}

struct ClipHeader {
    name: String,
    sample_rate: f64,
    start_time: f64,
    stop_time: f64,
    loop_time: bool,
}

fn parse_clip_header(yaml: &str, source_path: &str) -> Result<ClipHeader, AnimError> {
    let mut header = ClipHeader {
        name: String::new(),
        sample_rate: 60.0,
        start_time: 0.0,
        stop_time: 0.0,
        loop_time: false,
    };
    for line in yaml.lines() {
        let trimmed = line.trim();
        if header.name.is_empty()
            && let Some(v) = trimmed.strip_prefix("m_Name:")
        {
            v.trim().trim_matches('"').clone_into(&mut header.name);
        } else if let Some(v) = trimmed.strip_prefix("m_SampleRate:") {
            header.sample_rate = parse_yaml_f64(v)?;
        } else if let Some(v) = trimmed.strip_prefix("m_StartTime:") {
            header.start_time = parse_yaml_f64(v)?;
        } else if let Some(v) = trimmed.strip_prefix("m_StopTime:") {
            header.stop_time = parse_yaml_f64(v)?;
        } else if let Some(v) = trimmed.strip_prefix("m_LoopTime:") {
            header.loop_time = v.trim() == "1" || v.trim() == "true";
        }
    }
    if header.name.is_empty() {
        Path::new(source_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("clip")
            .clone_into(&mut header.name);
    }
    Ok(header)
}

/// Parse a Unity YAML `.anim` document losslessly.
///
/// # Errors
/// Returns `AnimError` if `m_FloatCurves` is missing or if any keyframe fails to parse.
pub fn parse_anim_yaml(yaml: &str, source_path: &str) -> Result<UnityAnimClip, AnimError> {
    let header = parse_clip_header(yaml, source_path)?;
    let float_start = yaml
        .find("m_FloatCurves:")
        .ok_or(AnimError::MissingFloatCurves)?;
    let editor_start = yaml[float_start..]
        .find("\n  m_PPtrCurves:")
        .or_else(|| yaml[float_start..].find("\n  m_EditorCurves:"))
        .map_or(yaml.len(), |off| float_start + off);
    let sec = &yaml[float_start..editor_start];

    let mut raw_time_count = 0usize;
    let mut curves: BTreeMap<String, AnimationCurve> = BTreeMap::new();
    let mut total_keyframes = 0usize;
    let mut cur_keyframes: Vec<Keyframe> = Vec::new();
    let mut cur_attr: Option<String> = None;
    let mut cur_path = String::new();
    let mut builder = KeyframeBuilder::new();

    for line in sec.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("time:") {
            raw_time_count += 1;
        }
        if trimmed.starts_with("- serializedVersion:") && line.starts_with("      -") {
            builder.start(&mut cur_keyframes);
            continue;
        }
        if builder.active {
            if builder.parse_field(trimmed)? {
                continue;
            }
            if trimmed.starts_with("m_PreInfinity:") {
                builder.flush(&mut cur_keyframes);
            }
        }
        if let Some(v) = trimmed.strip_prefix("attribute:") {
            cur_attr = Some(v.trim().trim_matches('"').to_owned());
        } else if let Some(v) = trimmed.strip_prefix("path:") {
            v.trim().trim_matches('"').clone_into(&mut cur_path);
        } else if let Some(v) = trimmed.strip_prefix("classID:") {
            let class_id = v.trim().parse().unwrap_or(0);
            if let Some(attr) = cur_attr.take() {
                total_keyframes += cur_keyframes.len();
                let kfs = std::mem::take(&mut cur_keyframes);
                if !kfs.is_empty() {
                    curves.entry(attr.clone()).or_insert(AnimationCurve {
                        attribute: attr,
                        path: std::mem::take(&mut cur_path),
                        class_id,
                        keyframes: kfs,
                    });
                }
            }
        }
    }

    if total_keyframes != raw_time_count {
        return Err(AnimError::KeyframeCountMismatch {
            parsed: total_keyframes,
            raw: raw_time_count,
        });
    }

    Ok(UnityAnimClip {
        name: header.name,
        source_path: source_path.to_owned(),
        sample_rate: header.sample_rate,
        start_time: header.start_time,
        stop_time: header.stop_time,
        loop_time: header.loop_time,
        curves,
        total_keyframes,
    })
}

fn has_ext_ci(path: &str, ext: &str) -> bool {
    Path::new(path)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

fn read_unitypackage_bytes(bytes: &[u8]) -> Result<Vec<ArchiveClipEntry>, AnimError> {
    let gz = GzDecoder::new(Cursor::new(bytes));
    let mut tar = Archive::new(gz);
    let mut assets: BTreeMap<String, (Option<String>, Option<Vec<u8>>)> = BTreeMap::new();

    for entry in tar.entries()? {
        let mut entry = entry?;
        let path_str = entry.path()?.to_string_lossy().replace('\\', "/");
        let parts: Vec<&str> = path_str
            .trim_start_matches("./")
            .split('/')
            .filter(|s| !s.is_empty())
            .collect();
        if parts.len() != 2 {
            continue;
        }
        let guid = parts[0].to_owned();
        let kind = parts[1];
        if kind == "pathname" {
            let mut s = String::new();
            entry.read_to_string(&mut s)?;
            let first_line = s.lines().next().unwrap_or("").trim().to_owned();
            assets.entry(guid).or_insert((None, None)).0 = Some(first_line);
        } else if kind == "asset" {
            let mut buf = Vec::new();
            entry.read_to_end(&mut buf)?;
            assets.entry(guid).or_insert((None, None)).1 = Some(buf);
        }
    }

    let mut out = Vec::new();
    for (pathname, asset) in assets.into_values() {
        if let (Some(p), Some(raw)) = (pathname, asset)
            && has_ext_ci(&p, "anim")
        {
            out.push(ArchiveClipEntry {
                pathname: p,
                content: String::from_utf8_lossy(&raw).into_owned(),
            });
        }
    }
    out.sort_by(|a, b| a.pathname.cmp(&b.pathname));
    Ok(out)
}

/// List all `.anim` clips inside a `.anim`, `.unitypackage`, or `.zip` file.
///
/// # Errors
/// Returns `AnimError` on I/O or archive decompression failure.
pub fn list_anim_entries(path: &Path) -> Result<Vec<ArchiveClipEntry>, AnimError> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if ext == "anim" {
        let content = fs::read_to_string(path)?;
        return Ok(vec![ArchiveClipEntry {
            pathname: path.display().to_string(),
            content,
        }]);
    }

    if ext == "unitypackage" {
        let bytes = fs::read(path)?;
        return read_unitypackage_bytes(&bytes);
    }

    if ext == "zip" {
        let file = fs::File::open(path)?;
        let mut archive = ZipArchive::new(file)?;
        let mut out = Vec::new();
        for i in 0..archive.len() {
            let mut f = archive.by_index(i)?;
            let name = f.name().to_owned();
            if has_ext_ci(&name, "unitypackage") {
                let mut buf = Vec::new();
                f.read_to_end(&mut buf)?;
                out.extend(read_unitypackage_bytes(&buf)?);
            } else if has_ext_ci(&name, "anim") {
                let mut content = String::new();
                f.read_to_string(&mut content)?;
                out.push(ArchiveClipEntry {
                    pathname: name,
                    content,
                });
            }
        }
        out.sort_by(|a, b| a.pathname.cmp(&b.pathname));
        return Ok(out);
    }

    let content = fs::read_to_string(path)?;
    Ok(vec![ArchiveClipEntry {
        pathname: path.display().to_string(),
        content,
    }])
}

/// Load and parse a single `.anim` clip from a `.anim`, `.unitypackage`, or `.zip`.
/// If `clip_filter` is `None` and multiple clips exist, selects the largest clip.
///
/// # Errors
/// Returns `AnimError` if no matching clip is found or parsing fails.
pub fn load_anim(path: &Path, clip_filter: Option<&str>) -> Result<UnityAnimClip, AnimError> {
    let entries = list_anim_entries(path)?;
    let mut matches: Vec<ArchiveClipEntry> = entries
        .into_iter()
        .filter(|e| clip_filter.is_none_or(|f| e.pathname.ends_with(f) || e.pathname.contains(f)))
        .collect();
    if matches.is_empty() {
        return Err(AnimError::ClipNotFound {
            source_name: path.display().to_string(),
            filter: clip_filter.map(ToOwned::to_owned),
        });
    }
    matches.sort_by_key(|entry| Reverse(entry.content.len()));
    let chosen = &matches[0];
    parse_anim_yaml(&chosen.content, &chosen.pathname)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_YAML: &str = r"%YAML 1.1
%TAG !u! tag:unity3d.com,2011:
--- !u!74 &7400000
AnimationClip:
  m_Name: SyntheticTest
  m_SampleRate: 60
  m_FloatCurves:
  - serializedVersion: 2
    curve:
      serializedVersion: 2
      m_Curve:
      - serializedVersion: 3
        time: 0
        value: 1.5
        inSlope: Infinity
        outSlope: Infinity
        tangentMode: 103
        weightedMode: 0
        inWeight: 0.33333334
        outWeight: 0.33333334
      - serializedVersion: 3
        time: 1.0
        value: 9.0
        inSlope: 0
        outSlope: 0
        tangentMode: 0
        weightedMode: 0
        inWeight: 0.33333334
        outWeight: 0.33333334
      - serializedVersion: 3
        time: 2.0
        value: 11.0
        inSlope: 2.0
        outSlope: 2.0
        tangentMode: 0
        weightedMode: 0
        inWeight: 0.33333334
        outWeight: 0.33333334
      m_PreInfinity: 2
      m_PostInfinity: 2
      m_RotationOrder: 4
    attribute: RootT.x
    path: 
    classID: 95
  m_AnimationClipSettings:
    m_StartTime: 0
    m_StopTime: 2.0
    m_LoopTime: 1
";

    #[test]
    fn parses_stepped_infinity_and_hermite_losslessly() {
        let clip = parse_anim_yaml(SAMPLE_YAML, "synthetic.anim").unwrap();
        assert_eq!(clip.name, "SyntheticTest", "clip name mismatch");
        assert_eq!(clip.total_keyframes, 3, "expected 3 parsed keyframes");
        assert!(clip.loop_time, "expected loop_time true");

        assert!(
            (clip.eval("RootT.x", 0.0) - 1.5).abs() < 1e-12,
            "t=0 mismatch"
        );
        assert!(
            (clip.eval("RootT.x", 0.5) - 1.5).abs() < 1e-12,
            "t=0.5 stepped hold failed"
        );
        assert!(
            (clip.eval("RootT.x", 0.9999) - 1.5).abs() < 1e-12,
            "t=0.9999 stepped hold failed"
        );
        assert!(
            (clip.eval("RootT.x", 1.0) - 9.0).abs() < 1e-12,
            "t=1.0 jump failed"
        );

        let mid = clip.eval("RootT.x", 1.5);
        assert!(
            (mid - 9.75).abs() < 1e-12,
            "Hermite midpoint expected 9.75, got {mid}"
        );
    }

    #[test]
    fn weighted_bezier_matches_hermite_at_one_third_weights() {
        let c_unweighted = AnimationCurve {
            attribute: "a".into(),
            path: String::new(),
            class_id: 95,
            keyframes: vec![
                Keyframe {
                    time: 0.0,
                    value: 0.2,
                    in_slope: 0.0,
                    out_slope: 1.4,
                    tangent_mode: 0,
                    weighted_mode: 0,
                    in_weight: 1.0 / 3.0,
                    out_weight: 1.0 / 3.0,
                },
                Keyframe {
                    time: 0.8,
                    value: -0.7,
                    in_slope: -0.6,
                    out_slope: 0.0,
                    tangent_mode: 0,
                    weighted_mode: 0,
                    in_weight: 1.0 / 3.0,
                    out_weight: 1.0 / 3.0,
                },
            ],
        };
        let mut c_weighted = c_unweighted.clone();
        c_weighted.keyframes[0].weighted_mode = 3;
        c_weighted.keyframes[1].weighted_mode = 3;

        for i in 0..=20 {
            let t = f64::from(i) * 0.04;
            let a = c_unweighted.evaluate(t);
            let b = c_weighted.evaluate(t);
            assert!(
                (a - b).abs() < 1e-9,
                "weighted 1/3 should match Hermite at t={t}: {a} vs {b}"
            );
        }
    }
}
