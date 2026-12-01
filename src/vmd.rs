//! Standard MMD Vocaloid Motion Data (`.vmd`, version 0002) binary encoder and decoder.
//!
//! Coordinates follow MMD's native left-handed Y-up convention (`+X` left, `+Y` up, `-Z` forward,
//! `1 MMD unit = 0.08 m`, frame rate = 30 FPS by MMD convention, though any frame index `u32` is supported).

use crate::math::{Quat, Vec3};
use encoding_rs::SHIFT_JIS;
use std::io::{Cursor, Read, Write};
use thiserror::Error;

pub const VMD_MAGIC_V2: &[u8; 30] = b"Vocaloid Motion Data 0002\0\0\0\0\0";

/// Standard linear interpolation table (64 bytes, 4 channels x 16 bytes with `(20, 20) -> (107, 107)`).
pub const LINEAR_INTERP: [u8; 64] = {
    let mut t = [0u8; 64];
    // MMD stores 4 copies (X, Y, Z, R) of the 4 Bezier control points (x1, y1, x2, y2) = (20, 20, 107, 107)
    // in a 4x4x4 interleaved layout where bytes [0..16] start at X, [16..32] at Y, [32..48] at Z, [48..64] at R.
    // Specifically: for channel c in 0..4, X1=c, Y1=c+4, X2=c+8, Y2=c+12 in the base 16-byte block.
    let base: [u8; 16] = [
        20, 20, 20, 20, // x1 for X, Y, Z, R
        20, 20, 20, 20, // y1 for X, Y, Z, R
        107, 107, 107, 107, // x2 for X, Y, Z, R
        107, 107, 107, 107, // y2 for X, Y, Z, R
    ];
    let mut i = 0;
    while i < 64 {
        t[i] = base[i % 16];
        i += 1;
    }
    t
};

/// Stepped (hold) interpolation table for crisp jump-cut boundaries.
pub const STEPPED_INTERP: [u8; 64] = {
    let mut t = [0u8; 64];
    let base: [u8; 16] = [
        127, 127, 127, 127, // x1
        0, 0, 0, 0, // y1
        127, 127, 127, 127, // x2
        0, 0, 0, 0, // y2
    ];
    let mut i = 0;
    while i < 64 {
        t[i] = base[i % 16];
        i += 1;
    }
    t
};

#[derive(Debug, Error)]
pub enum VmdError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("unsupported or invalid VMD header magic")]
    InvalidHeader,
    #[error(
        "corrupt or truncated VMD section: declared {count} records ({record_size} bytes each) exceed remaining {remaining} bytes"
    )]
    TruncatedSection {
        count: usize,
        record_size: usize,
        remaining: usize,
    },
    #[error("track exceeds VMD u32 keyframe limit ({0})")]
    TooManyKeyframes(usize),
    #[error("bone or morph name '{name}' exceeds {max_bytes} bytes in Shift-JIS ({actual} bytes)")]
    NameTooLong {
        name: String,
        max_bytes: usize,
        actual: usize,
    },
    #[error("bone or morph name '{0}' contains characters unrepresentable in Shift-JIS")]
    UnencodableShiftJis(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct BoneKeyframe {
    pub bone_name: String,
    pub frame: u32,
    pub position: [f32; 3],
    pub rotation: [f32; 4],
    pub interpolation: [u8; 64],
}

impl BoneKeyframe {
    #[must_use]
    pub fn new(bone_name: impl Into<String>, frame: u32, pos: Vec3, rot: Quat) -> Self {
        Self {
            bone_name: bone_name.into(),
            frame,
            position: pos.to_f32_array(),
            rotation: rot.normalize().to_f32_array(),
            interpolation: LINEAR_INTERP,
        }
    }

    #[must_use]
    pub fn pos_vec3(&self) -> Vec3 {
        Vec3::new(
            f64::from(self.position[0]),
            f64::from(self.position[1]),
            f64::from(self.position[2]),
        )
    }

    #[must_use]
    pub fn rot_quat(&self) -> Quat {
        Quat::new(
            f64::from(self.rotation[0]),
            f64::from(self.rotation[1]),
            f64::from(self.rotation[2]),
            f64::from(self.rotation[3]),
        )
        .normalize()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MorphKeyframe {
    pub morph_name: String,
    pub frame: u32,
    pub weight: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct IkState {
    pub bone_name: String,
    pub enabled: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DisplayIkKeyframe {
    pub frame: u32,
    pub visible: bool,
    pub ik_states: Vec<IkState>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VmdMotion {
    pub model_name: String,
    pub bone_frames: Vec<BoneKeyframe>,
    pub morph_frames: Vec<MorphKeyframe>,
    pub display_ik_frames: Vec<DisplayIkKeyframe>,
}

impl Default for VmdMotion {
    fn default() -> Self {
        Self {
            model_name: String::from("Model"),
            bone_frames: Vec::new(),
            morph_frames: Vec::new(),
            display_ik_frames: Vec::new(),
        }
    }
}

fn encode_fixed_sjis<const N: usize>(s: &str) -> Result<[u8; N], VmdError> {
    let (encoded, _, had_errors) = SHIFT_JIS.encode(s);
    if had_errors {
        return Err(VmdError::UnencodableShiftJis(s.to_owned()));
    }
    if encoded.len() > N {
        return Err(VmdError::NameTooLong {
            name: s.to_owned(),
            max_bytes: N,
            actual: encoded.len(),
        });
    }
    let mut buf = [0u8; N];
    buf[..encoded.len()].copy_from_slice(&encoded);
    Ok(buf)
}

fn decode_fixed_sjis(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let (decoded, _, _) = SHIFT_JIS.decode(&bytes[..end]);
    decoded.into_owned()
}

fn read_u32(r: &mut impl Read) -> Result<u32, VmdError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_f32(r: &mut impl Read) -> Result<f32, VmdError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

fn checked_u32_len(len: usize) -> Result<u32, VmdError> {
    u32::try_from(len).map_err(|_| VmdError::TooManyKeyframes(len))
}

fn check_remaining(r: &Cursor<&[u8]>, count: usize, record_size: usize) -> Result<(), VmdError> {
    let pos = usize::try_from(r.position()).unwrap_or(usize::MAX);
    let remaining = r.get_ref().len().saturating_sub(pos);
    let needed = count
        .checked_mul(record_size)
        .ok_or(VmdError::TruncatedSection {
            count,
            record_size,
            remaining,
        })?;
    if needed > remaining {
        return Err(VmdError::TruncatedSection {
            count,
            record_size,
            remaining,
        });
    }
    Ok(())
}

impl VmdMotion {
    /// Serialize this motion into a standard MMD `.vmd` v0002 byte buffer.
    ///
    /// # Errors
    /// Returns `VmdError` if any bone/morph name cannot be encoded in fixed-width Shift-JIS
    /// or if a track exceeds VMD's `u32` count limit.
    pub fn to_bytes(&self) -> Result<Vec<u8>, VmdError> {
        let mut out = Vec::with_capacity(
            50 + 4 + self.bone_frames.len() * 111 + 4 + self.morph_frames.len() * 23 + 32,
        );
        out.write_all(VMD_MAGIC_V2)?;
        let model_buf: [u8; 20] = encode_fixed_sjis(&self.model_name)?;
        out.write_all(&model_buf)?;

        // Bone keyframes (111 bytes each)
        out.write_all(&checked_u32_len(self.bone_frames.len())?.to_le_bytes())?;
        for kf in &self.bone_frames {
            let name_buf: [u8; 15] = encode_fixed_sjis(&kf.bone_name)?;
            out.write_all(&name_buf)?;
            out.write_all(&kf.frame.to_le_bytes())?;
            for p in kf.position {
                out.write_all(&p.to_le_bytes())?;
            }
            for q in kf.rotation {
                out.write_all(&q.to_le_bytes())?;
            }
            out.write_all(&kf.interpolation)?;
        }

        // Morph keyframes (23 bytes each)
        out.write_all(&checked_u32_len(self.morph_frames.len())?.to_le_bytes())?;
        for mf in &self.morph_frames {
            let name_buf: [u8; 15] = encode_fixed_sjis(&mf.morph_name)?;
            out.write_all(&name_buf)?;
            out.write_all(&mf.frame.to_le_bytes())?;
            out.write_all(&mf.weight.to_le_bytes())?;
        }

        // Camera (0), Light (0), Self-shadow (0)
        out.write_all(&0u32.to_le_bytes())?;
        out.write_all(&0u32.to_le_bytes())?;
        out.write_all(&0u32.to_le_bytes())?;

        // Model visibility & IK on/off keyframes
        out.write_all(&checked_u32_len(self.display_ik_frames.len())?.to_le_bytes())?;
        for df in &self.display_ik_frames {
            out.write_all(&df.frame.to_le_bytes())?;
            out.write_all(&[u8::from(df.visible)])?;
            out.write_all(&checked_u32_len(df.ik_states.len())?.to_le_bytes())?;
            for ik in &df.ik_states {
                let ik_buf: [u8; 20] = encode_fixed_sjis(&ik.bone_name)?;
                out.write_all(&ik_buf)?;
                out.write_all(&[u8::from(ik.enabled)])?;
            }
        }

        Ok(out)
    }

    /// Parse a standard MMD `.vmd` v0002 byte slice.
    ///
    /// # Errors
    /// Returns `VmdError` if header magic is invalid or file is truncated.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, VmdError> {
        let mut r = Cursor::new(bytes);
        let mut magic = [0u8; 30];
        r.read_exact(&mut magic)?;
        if !magic.starts_with(b"Vocaloid Motion Data 0002") {
            return Err(VmdError::InvalidHeader);
        }
        let mut model_buf = [0u8; 20];
        r.read_exact(&mut model_buf)?;
        let model_name = decode_fixed_sjis(&model_buf);

        let bone_count = read_u32(&mut r)? as usize;
        check_remaining(&r, bone_count, 111)?;
        let mut bone_frames = Vec::with_capacity(bone_count);
        for _ in 0..bone_count {
            let mut name_buf = [0u8; 15];
            r.read_exact(&mut name_buf)?;
            let frame = read_u32(&mut r)?;
            let position = [read_f32(&mut r)?, read_f32(&mut r)?, read_f32(&mut r)?];
            let rotation = [
                read_f32(&mut r)?,
                read_f32(&mut r)?,
                read_f32(&mut r)?,
                read_f32(&mut r)?,
            ];
            let mut interpolation = [0u8; 64];
            r.read_exact(&mut interpolation)?;
            bone_frames.push(BoneKeyframe {
                bone_name: decode_fixed_sjis(&name_buf),
                frame,
                position,
                rotation,
                interpolation,
            });
        }

        let total_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        let mut morph_frames = Vec::new();
        if r.position() + 4 <= total_len {
            let morph_count = read_u32(&mut r)? as usize;
            check_remaining(&r, morph_count, 23)?;
            morph_frames.reserve(morph_count);
            for _ in 0..morph_count {
                let mut name_buf = [0u8; 15];
                r.read_exact(&mut name_buf)?;
                let frame = read_u32(&mut r)?;
                let weight = read_f32(&mut r)?;
                morph_frames.push(MorphKeyframe {
                    morph_name: decode_fixed_sjis(&name_buf),
                    frame,
                    weight,
                });
            }
        }

        // Skip camera (61 bytes each), light (28 bytes each), self-shadow (9 bytes each) if present
        let mut display_ik_frames = Vec::new();
        if r.position() + 4 <= total_len {
            let cam_count = read_u32(&mut r)? as usize;
            check_remaining(&r, cam_count, 61)?;
            r.set_position(r.position() + u64::try_from(cam_count * 61).unwrap_or(u64::MAX));
        }
        if r.position() + 4 <= total_len {
            let light_count = read_u32(&mut r)? as usize;
            check_remaining(&r, light_count, 28)?;
            r.set_position(r.position() + u64::try_from(light_count * 28).unwrap_or(u64::MAX));
        }
        if r.position() + 4 <= total_len {
            let shadow_count = read_u32(&mut r)? as usize;
            check_remaining(&r, shadow_count, 9)?;
            r.set_position(r.position() + u64::try_from(shadow_count * 9).unwrap_or(u64::MAX));
        }
        if r.position() + 4 <= total_len {
            let disp_count = read_u32(&mut r)? as usize;
            check_remaining(&r, disp_count, 9)?;
            for _ in 0..disp_count {
                let frame = read_u32(&mut r)?;
                let mut vis = [0u8; 1];
                r.read_exact(&mut vis)?;
                let ik_count = read_u32(&mut r)? as usize;
                check_remaining(&r, ik_count, 21)?;
                let mut ik_states = Vec::with_capacity(ik_count);
                for _ in 0..ik_count {
                    let mut ik_buf = [0u8; 20];
                    r.read_exact(&mut ik_buf)?;
                    let mut en = [0u8; 1];
                    r.read_exact(&mut en)?;
                    ik_states.push(IkState {
                        bone_name: decode_fixed_sjis(&ik_buf),
                        enabled: en[0] != 0,
                    });
                }
                display_ik_frames.push(DisplayIkKeyframe {
                    frame,
                    visible: vis[0] != 0,
                    ik_states,
                });
            }
        }

        Ok(Self {
            model_name,
            bone_frames,
            morph_frames,
            display_ik_frames,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vmd_binary_roundtrip_japanese_bones_morphs_and_ik() {
        let motion = VmdMotion {
            model_name: "テストモデル".into(),
            bone_frames: vec![
                BoneKeyframe::new(
                    "センター",
                    0,
                    Vec3::new(0.5, 1.25, -0.3),
                    Quat::from_axis_angle(Vec3::Y, 0.4),
                ),
                BoneKeyframe::new(
                    "左足ＩＫ",
                    15,
                    Vec3::new(1.0, 0.0, -0.2),
                    Quat::from_axis_angle(Vec3::X, -0.25),
                ),
                BoneKeyframe::new("左親指０", 30, Vec3::ZERO, Quat::IDENTITY),
            ],
            morph_frames: vec![MorphKeyframe {
                morph_name: "まばたき".into(),
                frame: 12,
                weight: 0.75,
            }],
            display_ik_frames: vec![DisplayIkKeyframe {
                frame: 0,
                visible: true,
                ik_states: vec![
                    IkState {
                        bone_name: "左足ＩＫ".into(),
                        enabled: true,
                    },
                    IkState {
                        bone_name: "右足ＩＫ".into(),
                        enabled: false,
                    },
                ],
            }],
        };

        let bytes = motion.to_bytes().unwrap();
        let decoded = VmdMotion::from_bytes(&bytes).unwrap();
        assert_eq!(decoded, motion, "VMD round-trip must be lossless");
    }

    #[test]
    fn rejects_overlong_shift_jis_bone_name() {
        let motion = VmdMotion {
            bone_frames: vec![BoneKeyframe::new(
                "すごく長いボーン名テスト",
                0,
                Vec3::ZERO,
                Quat::IDENTITY,
            )],
            ..Default::default()
        };
        assert!(
            matches!(motion.to_bytes(), Err(VmdError::NameTooLong { .. })),
            "expected NameTooLong error for >15-byte Shift-JIS name"
        );
    }
}
