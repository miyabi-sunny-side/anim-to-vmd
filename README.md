# anim-to-vmd

Single-binary Pure Rust CLI that converts Unity Humanoid `.anim`, `.unitypackage`, and `.zip` motion clips into standard MikuMikuDance (`.vmd` v0002) files without requiring Unity at runtime, paired with a built-in whole-skeleton continuity audit.

## Why This Tool Exists

Unity Humanoid `.anim` files do not store bone transform Euler angles or quaternions directly. Instead, they store normalized Mecanim `m_FloatCurves` covering root transforms, world IK goals (`FootT/Q` and `HandT/Q`), and 95 `HumanTrait` muscle channels in `[-1, 1]`. Converting them cleanly to MMD `.vmd` requires exact curve evaluation for cubic Hermite splines, weighted cubic Bezier curves (`weightedMode != 0`), and stepped jump cuts (`inSlope` or `outSlope` set to `Infinity`, `-Infinity`, or `NaN`). It also requires consistent coordinate transforms across Unity (left-handed, metres), MMD PMX/VMD (left-handed, `1 unit = 0.08 m`), and downstream Three.js or glTF consumers (right-handed), plus rest-pose reconciliation between Unity Humanoid T-pose and MMD A-pose arms (`--arm-rest-deg`), quaternion hemisphere alignment (`dot(q[t-1], q[t]) >= 0`), and stepped cut detection so SLERP never spins the long way around or smears across cuts.

`anim-to-vmd` handles the entire pipeline in a standalone static executable with zero Unity Editor dependency and audits every bone across every frame before declaring a conversion valid.

## Download

Prebuilt single-binary archives and SHA-256 checksums are published on [GitHub Releases](https://github.com/miyabi-sunny-side/anim-to-vmd/releases).

| Platform | Target | Archive |
| --- | --- | --- |
| Linux x86_64 (static musl) | `x86_64-unknown-linux-musl` | `anim-to-vmd-linux-x86_64.tar.gz` |
| macOS Apple Silicon | `aarch64-apple-darwin` | `anim-to-vmd-macos-aarch64.tar.gz` |
| Windows x86_64 | `x86_64-pc-windows-msvc` | `anim-to-vmd-windows-x86_64.zip` |

## Build From Source

Requires Rust 1.96+ (pinned in `rust-toolchain.toml`).

```bash
cargo build --release
```

The binary is written to `target/release/anim-to-vmd`.

## Usage

### Inspect Clips in an Archive

List all `.anim` clips inside a `.anim`, `.unitypackage`, or `.zip` archive along with sample rate, duration, curve count, and total keyframe count.

```bash
anim-to-vmd inspect motion.unitypackage
```

### Convert to `.vmd`

```bash
anim-to-vmd convert motion.zip \
  --clip "Dance.anim" \
  --standing-clip "Standing.anim" \
  --fps 60 \
  --legs ik \
  --arm-rest-deg 33.5
```

When `-o` / `--out` is omitted, the converted `.vmd` is saved persistently as `<clip>.vmd` inside `$ANIM_TO_VMD_OUT_DIR` (or `$XDG_DATA_HOME/anim-to-vmd/motions`, defaulting to `~/.local/share/anim-to-vmd/motions`).

| Option | Default | Description |
| --- | --- | --- |
| `-o, --out <FILE>` | persistent motions dir | Explicit output `.vmd` path (overrides `ANIM_TO_VMD_OUT_DIR` / XDG data dir) |
| `--clip <SUBSTR>` | largest clip | Select a specific `.anim` entry inside an archive |
| `--standing-clip <SUBSTR>` | none | Read standing `RootT.y` from a reference pose clip in the same archive |
| `--rest-root-y <METRES>` | `0.9648` | Explicit standing root height in metres for `センター` Y offset |
| `--fps <FPS>` | `30` | Output sample rate (use `60` to preserve native 60fps curves) |
| `--legs <ik\|fk>` | `ik` | Drive `左足ＩＫ`/`右足ＩＫ` targets (`ik`) or pure FK legs (`fk`) |
| `--arm-rest-deg <DEG>` | `33.5` | Target MMD model resting arm angle below horizontal |
| `--foot-rest-x <METRES>` | `0.0789` | Target MMD model resting foot X half-width |
| `--scale <FACTOR>` | `1.0` | Position scale multiplier from Unity metres to target MMD scale |
| `--duration <SEC>` | clip length | Override output duration in seconds |
| `--model-name <NAME>` | `Model` | Model name stored in VMD header (Shift-JIS, up to 20 bytes) |
| `--no-fingers` | off | Omit finger bone tracks |
| `--max-rot-deg <DEG>` | `35.0` | Built-in audit threshold for non-cut rotation speed |
| `--max-pos-cm <CM>` | `15.0` | Built-in audit threshold for non-cut translation speed |
| `--allow-audit-warnings` | off | Write the `.vmd` and exit 0 even when audit thresholds trigger |

### Audit an Existing `.vmd`

Check every bone track across every frame for NaN/Inf values, non-unit quaternions, quaternion hemisphere flips, and non-cut rotation or translation spikes.

```bash
anim-to-vmd verify dance.vmd
anim-to-vmd verify dance.vmd --json
```

## Technical Notes

### Coordinate System Conversions

All internal math runs in `f64` before final VMD `f32` serialization in `src/math.rs`.

| Space | Handedness | Axes | Scale |
| --- | --- | --- | --- |
| Unity | Left-handed | `+X` right, `+Y` up, `+Z` forward | metres |
| MMD (PMX / VMD) | Left-handed | `+X` left, `+Y` up, `-Z` forward | `1 unit = 0.08 m` (`12.5 units/m`) |
| Three.js / glTF | Right-handed | `+X` left, `+Y` up, `+Z` forward | metres |

Because Unity to MMD is a proper 180-degree rotation around `+Y` (`det = +1`), vectors transform as `(-x, y, -z)` and unit quaternions transform as `(-x, y, -z, w)`. MMD to Three.js is a Z-axis reflection (`(x, y, -z)` and `(-x, -y, z, w)`), matching Three.js `mmdparser`. Both transforms commute with quaternion rotation and with each other, so `mmd_to_three(unity_to_mmd(q)) == unity_to_three(q)`.

### Curve Evaluation and Muscle Decoding

`src/unity_anim.rs` parses `m_FloatCurves` and verifies parsed keyframe counts against raw YAML `time:` entries so malformed or truncated clips fail fast instead of silently dropping frames. Weighted Bezier segments solve horizontal time mapping via bracketed Newton-Raphson, and non-finite slopes evaluate as constant stepped holds.

`src/humanoid.rs` applies `Swing(Y, Z) * Twist(X)` in canonical limb bases (`Q_SPINE`, `Q_LARM`, `Q_RARM`, `Q_LEG`) with piecewise asymmetric limits where Unity's `HumanLimit` is asymmetric around its neutral center (such as `Shoulder Down-Up` at `[-15, +30]` around `0` and `Upper Leg Front-Back` at `[-100, +20]` around `-20`). Knee flexion is clamped to `>= 0` so hyperextension muscles above `1.0` never invert knee direction. Whenever `LeftFootT/Q`, `RightFootT/Q`, `LeftHandT/Q`, or `RightHandT/Q` exist in the clip, world foot and wrist orientations come directly from `RootT + RootQ * local_T` and `RootQ * local_Q` without FK accumulation drift.

### MMD Retargeting and Continuity Auditing

`src/retarget.rs` emits `センター`, `下半身`, `上半身`, `上半身2`, `首`, `頭`, shoulders, arms, hands, 30 finger bones, legs (`左足`, `左ひざ`, `左足首`, `左足先EX` and right mirror), `左足ＩＫ`/`右足ＩＫ`, and `DisplayIkKeyframe` IK switches. Local arm rotations reconcile Unity T-pose against MMD A-pose via `Q_local = (Q_parent * Q_rest_parent)^-1 * (Q_child * Q_rest_child)`.

`src/audit.rs` detects abrupt hips orientation jumps or root teleports, emits `STEPPED_INTERP` (`(127, 0, 127, 0)`) on cut frames, aligns all non-cut adjacent quaternions to the same hemisphere (`dot >= 0`), and validates every bone track across every frame.

## Development

Run all local checks before committing.

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

All tests in `tests/integration.rs` use synthetic in-memory `.anim` fixtures and clean-room archive generation. No third-party or commercial motion assets are included in this repository.

## License

MIT. See [LICENSE](LICENSE).
