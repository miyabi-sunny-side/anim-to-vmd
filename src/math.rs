//! Core 3D vector, quaternion, and coordinate-system math in f64 precision.
//!
//! Coordinate systems used across the pipeline:
//! - Unity (LH): +X right, +Y up, +Z forward
//! - MMD / PMX / VMD (LH): +X left, +Y up, -Z forward (180 deg turn around +Y from Unity; 1 unit = 0.08 m)
//! - Three.js / glTF (RH): +X left, +Y up, +Z forward (Z-reflection of MMD, X-reflection of Unity)

use serde::{Deserialize, Serialize};
use std::ops::{Add, Mul, Neg, Sub};

/// Exact PMX/VMD unit scale in metres (`1 MMD unit = 0.08 m`, `12.5 units = 1 m`).
pub const MMD_UNIT_METRES: f64 = 0.08;
pub const METRES_TO_MMD: f64 = 1.0 / MMD_UNIT_METRES;

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    pub const X: Self = Self {
        x: 1.0,
        y: 0.0,
        z: 0.0,
    };
    pub const Y: Self = Self {
        x: 0.0,
        y: 1.0,
        z: 0.0,
    };
    pub const Z: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 1.0,
    };

    #[must_use]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[must_use]
    pub fn from_array(a: [f64; 3]) -> Self {
        Self::new(a[0], a[1], a[2])
    }

    #[must_use]
    pub fn to_array(self) -> [f64; 3] {
        [self.x, self.y, self.z]
    }

    #[must_use]
    pub fn to_f32_array(self) -> [f32; 3] {
        #[allow(clippy::cast_possible_truncation)]
        [self.x as f32, self.y as f32, self.z as f32]
    }

    #[must_use]
    pub fn dot(self, rhs: Self) -> f64 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    #[must_use]
    pub fn cross(self, rhs: Self) -> Self {
        Self::new(
            self.y * rhs.z - self.z * rhs.y,
            self.z * rhs.x - self.x * rhs.z,
            self.x * rhs.y - self.y * rhs.x,
        )
    }

    #[must_use]
    pub fn length_sq(self) -> f64 {
        self.dot(self)
    }

    #[must_use]
    pub fn length(self) -> f64 {
        self.length_sq().sqrt()
    }

    #[must_use]
    pub fn distance(self, rhs: Self) -> f64 {
        (self - rhs).length()
    }

    #[must_use]
    pub fn normalize(self) -> Self {
        let len = self.length();
        if len > 1e-12 {
            self * (1.0 / len)
        } else {
            Self::ZERO
        }
    }

    #[must_use]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    #[must_use]
    pub fn lerp(self, rhs: Self, t: f64) -> Self {
        Self::new(
            self.x + (rhs.x - self.x) * t,
            self.y + (rhs.y - self.y) * t,
            self.z + (rhs.z - self.z) * t,
        )
    }

    /// Unity LH (`+X` right, `+Y` up, `+Z` forward) to MMD LH (`+X` left, `+Y` up, `-Z` forward).
    /// This is a proper 180-degree rotation around +Y (`det = +1`).
    #[must_use]
    pub fn unity_to_mmd(self) -> Self {
        Self::new(-self.x, self.y, -self.z)
    }

    /// MMD LH (`+X` left, `+Y` up, `-Z` forward) to Three.js RH (`+X` left, `+Y` up, `+Z` forward).
    #[must_use]
    pub fn mmd_to_three(self) -> Self {
        Self::new(self.x, self.y, -self.z)
    }

    /// Unity LH directly to Three.js RH (`+X` left, `+Y` up, `+Z` forward).
    #[must_use]
    pub fn unity_to_three(self) -> Self {
        Self::new(-self.x, self.y, self.z)
    }
}

impl Add for Vec3 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl Sub for Vec3 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl Mul<f64> for Vec3 {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        Self::new(self.x * rhs, self.y * rhs, self.z * rhs)
    }
}

impl Neg for Vec3 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

/// Unit quaternion stored in `(x, y, z, w)` order.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Quat {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub w: f64,
}

impl Default for Quat {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Quat {
    pub const IDENTITY: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };

    #[must_use]
    pub const fn new(x: f64, y: f64, z: f64, w: f64) -> Self {
        Self { x, y, z, w }
    }

    #[must_use]
    pub fn from_array(a: [f64; 4]) -> Self {
        Self::new(a[0], a[1], a[2], a[3])
    }

    #[must_use]
    pub fn to_array(self) -> [f64; 4] {
        [self.x, self.y, self.z, self.w]
    }

    #[must_use]
    pub fn to_f32_array(self) -> [f32; 4] {
        #[allow(clippy::cast_possible_truncation)]
        [self.x as f32, self.y as f32, self.z as f32, self.w as f32]
    }

    #[must_use]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite() && self.w.is_finite()
    }

    #[must_use]
    pub fn norm_sq(self) -> f64 {
        self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w
    }

    #[must_use]
    pub fn norm(self) -> f64 {
        self.norm_sq().sqrt()
    }

    #[must_use]
    pub fn normalize(self) -> Self {
        let n = self.norm();
        if n > 1e-12 {
            Self::new(self.x / n, self.y / n, self.z / n, self.w / n)
        } else {
            Self::IDENTITY
        }
    }

    #[must_use]
    pub fn conjugate(self) -> Self {
        Self::new(-self.x, -self.y, -self.z, self.w)
    }

    #[must_use]
    pub fn dot(self, rhs: Self) -> f64 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z + self.w * rhs.w
    }

    #[must_use]
    pub fn rotate_vec(self, v: Vec3) -> Vec3 {
        let qv = Vec3::new(self.x, self.y, self.z);
        let t = qv.cross(v) * 2.0;
        v + t * self.w + qv.cross(t)
    }

    #[must_use]
    pub fn from_axis_angle(axis: Vec3, rad: f64) -> Self {
        let u = axis.normalize();
        if u.length_sq() < 1e-12 {
            return Self::IDENTITY;
        }
        let half = rad * 0.5;
        let (s, c) = half.sin_cos();
        Self::new(u.x * s, u.y * s, u.z * s, c)
    }

    /// Construct quaternion from an orthonormal right-handed 3x3 basis `(ex, ey, ez)` as columns.
    #[must_use]
    pub fn from_basis(ex: Vec3, ey: Vec3, ez: Vec3) -> Self {
        let m00 = ex.x;
        let m01 = ey.x;
        let m02 = ez.x;
        let m10 = ex.y;
        let m11 = ey.y;
        let m12 = ez.y;
        let m20 = ex.z;
        let m21 = ey.z;
        let m22 = ez.z;
        let tr = m00 + m11 + m22;
        let q = if tr > 0.0 {
            let s = (tr + 1.0).sqrt() * 2.0;
            Self::new((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s)
        } else if m00 > m11 && m00 > m22 {
            let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
            Self::new(0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s)
        } else if m11 > m22 {
            let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
            Self::new((m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s)
        } else {
            let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
            Self::new((m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s)
        };
        q.normalize()
    }

    /// Shortest-arc rotation carrying unit vector `from` onto unit vector `to`.
    #[must_use]
    pub fn from_unit_vectors(from: Vec3, to: Vec3) -> Self {
        let a = from.normalize();
        let b = to.normalize();
        let d = a.dot(b);
        if d > 1.0 - 1e-12 {
            return Self::IDENTITY;
        }
        if d < -1.0 + 1e-12 {
            let ortho = if a.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
            let axis = a.cross(ortho).normalize();
            return Self::new(axis.x, axis.y, axis.z, 0.0);
        }
        let c = a.cross(b);
        Self::new(c.x, c.y, c.z, 1.0 + d).normalize()
    }

    /// Swing-twist quaternion used by Unity Mecanim (`swing` around Y/Z, then `twist` around X).
    /// `rx`, `ry`, `rz` are in radians.
    #[must_use]
    pub fn from_swing_twist_xyz(rx: f64, ry: f64, rz: f64) -> Self {
        let swing_angle = ry.hypot(rz);
        let q_swing = if swing_angle > 1e-10 {
            let s = (swing_angle * 0.5).sin() / swing_angle;
            Self::new(0.0, ry * s, rz * s, (swing_angle * 0.5).cos())
        } else {
            Self::IDENTITY
        };
        let (sx, cx) = (rx * 0.5).sin_cos();
        let q_twist = Self::new(sx, 0.0, 0.0, cx);
        (q_swing * q_twist).normalize()
    }

    /// Unsigned geodesic angle between two unit quaternions in radians (`[0, pi]`).
    #[must_use]
    pub fn angle_rad(self, rhs: Self) -> f64 {
        let d = self.normalize().dot(rhs.normalize()).abs().min(1.0);
        2.0 * d.acos()
    }

    /// Unsigned geodesic angle in degrees (`[0, 180]`).
    #[must_use]
    pub fn angle_deg(self, rhs: Self) -> f64 {
        self.angle_rad(rhs).to_degrees()
    }

    /// Ensure `self` lies in the same hemisphere as `reference` (`dot >= 0`).
    #[must_use]
    pub fn align_hemisphere(self, reference: Self) -> Self {
        if self.dot(reference) < 0.0 {
            Self::new(-self.x, -self.y, -self.z, -self.w)
        } else {
            self
        }
    }

    /// Shortest-arc spherical linear interpolation.
    #[must_use]
    pub fn slerp(self, rhs: Self, t: f64) -> Self {
        let a = self.normalize();
        let b = rhs.normalize().align_hemisphere(a);
        let dot = a.dot(b).clamp(-1.0, 1.0);
        if dot > 0.999_995 {
            return Self::new(
                a.x + (b.x - a.x) * t,
                a.y + (b.y - a.y) * t,
                a.z + (b.z - a.z) * t,
                a.w + (b.w - a.w) * t,
            )
            .normalize();
        }
        let theta = dot.acos();
        let sin_theta = theta.sin();
        let w0 = ((1.0 - t) * theta).sin() / sin_theta;
        let w1 = (t * theta).sin() / sin_theta;
        Self::new(
            a.x * w0 + b.x * w1,
            a.y * w0 + b.y * w1,
            a.z * w0 + b.z * w1,
            a.w * w0 + b.w * w1,
        )
        .normalize()
    }

    /// Unity LH (`+X` right, `+Y` up, `+Z` fwd) to MMD VMD LH (`+X` left, `+Y` up, `-Z` fwd).
    #[must_use]
    pub fn unity_to_mmd(self) -> Self {
        let q = self.normalize();
        Self::new(-q.x, q.y, -q.z, q.w)
    }

    /// MMD VMD LH to Three.js RH (matches Three.js `mmdparser.leftToRightQuaternion`).
    #[must_use]
    pub fn mmd_to_three(self) -> Self {
        let q = self.normalize();
        Self::new(-q.x, -q.y, q.z, q.w)
    }

    /// Unity LH directly to Three.js RH (reflection across YZ plane: `x -> -x`).
    #[must_use]
    pub fn unity_to_three(self) -> Self {
        let q = self.normalize();
        Self::new(q.x, -q.y, -q.z, q.w)
    }
}

impl Mul for Quat {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
            self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_vec_close(a: Vec3, b: Vec3, tol: f64) {
        assert!(
            a.distance(b) < tol,
            "expected {a:?} close to {b:?} (dist = {})",
            a.distance(b)
        );
    }

    #[test]
    fn coordinate_conversions_commute_with_rotation() {
        // Deterministic pseudo-random samples covering all octants
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_f64 = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            #[allow(clippy::cast_precision_loss)]
            let u = ((seed >> 11) as f64) / ((1u64 << 53) as f64);
            u * 2.0 - 1.0
        };

        for _ in 0..100 {
            let q_u = Quat::new(next_f64(), next_f64(), next_f64(), next_f64()).normalize();
            let v_u = Vec3::new(next_f64(), next_f64(), next_f64());

            // 1. Unity -> MMD -> Three equals Unity -> Three for both vectors and quaternions
            assert_vec_close(
                v_u.unity_to_mmd().mmd_to_three(),
                v_u.unity_to_three(),
                1e-12,
            );
            let q_via_mmd = q_u.unity_to_mmd().mmd_to_three();
            let q_direct = q_u.unity_to_three();
            assert!(
                q_via_mmd.angle_deg(q_direct) < 1e-9,
                "Unity->MMD->Three quaternion mismatch: {} deg",
                q_via_mmd.angle_deg(q_direct)
            );

            // 2. Rotation commutes with Unity -> MMD (proper 180-deg Y rotation)
            let lhs_mmd = q_u.unity_to_mmd().rotate_vec(v_u.unity_to_mmd());
            let rhs_mmd = q_u.rotate_vec(v_u).unity_to_mmd();
            assert_vec_close(lhs_mmd, rhs_mmd, 1e-12);

            // 3. Rotation commutes with Unity -> Three (X reflection)
            let lhs_three = q_u.unity_to_three().rotate_vec(v_u.unity_to_three());
            let rhs_three = q_u.rotate_vec(v_u).unity_to_three();
            assert_vec_close(lhs_three, rhs_three, 1e-12);
        }
    }

    #[test]
    fn from_basis_roundtrips_basis_vectors() {
        let ex = Vec3::new(0.0, -1.0, 0.0);
        let ey = Vec3::new(0.0, 0.0, -1.0);
        let ez = Vec3::new(1.0, 0.0, 0.0);
        let q = Quat::from_basis(ex, ey, ez);
        assert_vec_close(q.rotate_vec(Vec3::X), ex, 1e-12);
        assert_vec_close(q.rotate_vec(Vec3::Y), ey, 1e-12);
        assert_vec_close(q.rotate_vec(Vec3::Z), ez, 1e-12);
    }

    #[test]
    fn slerp_midpoint_and_hemisphere() {
        let a = Quat::IDENTITY;
        let b = Quat::from_axis_angle(Vec3::Y, std::f64::consts::FRAC_PI_2);
        let b_neg = Quat::new(-b.x, -b.y, -b.z, -b.w);
        let mid = a.slerp(b_neg, 0.5);
        let expected = Quat::from_axis_angle(Vec3::Y, std::f64::consts::FRAC_PI_4);
        assert!(
            mid.angle_deg(expected) < 1e-9,
            "slerp midpoint angle err: {} deg",
            mid.angle_deg(expected)
        );
    }
}
