//! ITU-R BS.2051 2D/3D Vector Base Amplitude Panning (VBAP) reference loudspeaker layouts.

use serde::{Deserialize, Serialize};

use crate::bs1770_5_position_weight;

/// Supported ITU-R BS.2051 reference loudspeaker rendering layouts for ADM spatial QC.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum ReferenceLoudspeakerConfig {
    /// 5.1 ITU-R BS.2051 System B (`0+5+0`: L, R, C, LFE, Ls, Rs).
    Layout5_1,
    /// 7.1 ITU-R BS.2051 (`0+7+0`: L, R, C, LFE, Lss, Rss, Lrs, Rrs).
    Layout7_1,
    /// 7.1.4 ITU-R BS.2051 System H (`4+7+0`: 7.1 bed + Ltf, Rtf, Ltr, Rtr).
    #[default]
    Layout7_1_4,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct SpeakerSpec {
    pub(crate) label: &'static str,
    pub(crate) azimuth_deg: f64,
    pub(crate) elevation_deg: f64,
    pub(crate) is_lfe: bool,
}

const fn spk(
    label: &'static str,
    azimuth_deg: f64,
    elevation_deg: f64,
    is_lfe: bool,
) -> SpeakerSpec {
    SpeakerSpec {
        label,
        azimuth_deg,
        elevation_deg,
        is_lfe,
    }
}

const SPEAKERS_5_1: [SpeakerSpec; 6] = [
    spk("M+030", 30.0, 0.0, false),
    spk("M-030", -30.0, 0.0, false),
    spk("M+000", 0.0, 0.0, false),
    spk("LFE", 0.0, 0.0, true),
    spk("M+110", 110.0, 0.0, false),
    spk("M-110", -110.0, 0.0, false),
];

const SPEAKERS_7_1: [SpeakerSpec; 8] = [
    spk("M+030", 30.0, 0.0, false),
    spk("M-030", -30.0, 0.0, false),
    spk("M+000", 0.0, 0.0, false),
    spk("LFE", 0.0, 0.0, true),
    spk("M+090", 90.0, 0.0, false),
    spk("M-090", -90.0, 0.0, false),
    spk("M+135", 135.0, 0.0, false),
    spk("M-135", -135.0, 0.0, false),
];

const SPEAKERS_7_1_4: [SpeakerSpec; 12] = [
    spk("M+030", 30.0, 0.0, false),
    spk("M-030", -30.0, 0.0, false),
    spk("M+000", 0.0, 0.0, false),
    spk("LFE", 0.0, 0.0, true),
    spk("M+090", 90.0, 0.0, false),
    spk("M-090", -90.0, 0.0, false),
    spk("M+135", 135.0, 0.0, false),
    spk("M-135", -135.0, 0.0, false),
    spk("U+030", 30.0, 30.0, false),
    spk("U-030", -30.0, 30.0, false),
    spk("U+110", 110.0, 30.0, false),
    spk("U-110", -110.0, 30.0, false),
];

const VIRTUAL_ZENITH_IDX: usize = 12;

const TRIANGLES_7_1_4: [[usize; 3]; 15] = [
    [2, 0, 8],
    [2, 8, 9],
    [2, 9, 1],
    [0, 4, 8],
    [4, 10, 8],
    [4, 6, 10],
    [6, 7, 10],
    [7, 11, 10],
    [7, 5, 11],
    [5, 1, 9],
    [5, 11, 9],
    [8, 9, VIRTUAL_ZENITH_IDX],
    [8, 10, VIRTUAL_ZENITH_IDX],
    [10, 11, VIRTUAL_ZENITH_IDX],
    [11, 9, VIRTUAL_ZENITH_IDX],
];

impl ReferenceLoudspeakerConfig {
    /// Human-readable ITU-R BS.2051 specification identifier for QC reports.
    pub fn description(self) -> &'static str {
        match self {
            Self::Layout5_1 => "ITU-R BS.2051-3 System B (0+5+0 / 5.1)",
            Self::Layout7_1 => "ITU-R BS.2051-3 (0+7+0 / 7.1)",
            Self::Layout7_1_4 => "ITU-R BS.2051-3 System H (4+7+0 / 7.1.4)",
        }
    }

    pub fn channel_count(self) -> usize {
        self.speakers().len()
    }

    pub fn speaker_labels(self) -> Vec<String> {
        self.speakers()
            .iter()
            .map(|s| s.label.to_string())
            .collect()
    }

    /// ITU-R BS.1770-5 Annex 3 speaker-position power weights `g_i` for this reference layout.
    pub fn bs1770_5_weights(self) -> Vec<f64> {
        self.speakers()
            .iter()
            .map(|s| bs1770_5_position_weight(s.azimuth_deg, s.elevation_deg, s.is_lfe))
            .collect()
    }

    pub(crate) fn speakers(self) -> &'static [SpeakerSpec] {
        match self {
            Self::Layout5_1 => &SPEAKERS_5_1,
            Self::Layout7_1 => &SPEAKERS_7_1,
            Self::Layout7_1_4 => &SPEAKERS_7_1_4,
        }
    }

    fn horizontal_ring(self) -> &'static [usize] {
        match self {
            Self::Layout5_1 => &[2, 0, 4, 5, 1],
            Self::Layout7_1 | Self::Layout7_1_4 => &[2, 0, 4, 6, 7, 5, 1],
        }
    }
}

fn adm_dir_vec(azimuth_deg: f64, elevation_deg: f64) -> [f64; 3] {
    let az = azimuth_deg.to_radians();
    let el = elevation_deg.clamp(-90.0, 90.0).to_radians();
    let ce = el.cos();
    [-ce * az.sin(), ce * az.cos(), el.sin()]
}

fn l2_normalize_gains(gains: &mut [f64]) {
    let sum_sq: f64 = gains.iter().map(|g| g * g).sum();
    if sum_sq > 1e-18 {
        let inv = 1.0 / sum_sq.sqrt();
        for g in gains {
            *g *= inv;
        }
    }
}

fn solve_2d_horizontal(ring: &[usize], specs: &[SpeakerSpec], azimuth_deg: f64) -> Vec<f64> {
    let mut gains = vec![0.0_f64; specs.len()];
    let [tx, ty, _] = adm_dir_vec(azimuth_deg, 0.0);
    let t_norm = (tx * tx + ty * ty).sqrt().max(1e-12);
    let (ux, uy) = (tx / t_norm, ty / t_norm);
    for win in 0..ring.len() {
        let (ia, ib) = (ring[win], ring[(win + 1) % ring.len()]);
        let ([ax, ay, _], [bx, by, _]) = (
            adm_dir_vec(specs[ia].azimuth_deg, 0.0),
            adm_dir_vec(specs[ib].azimuth_deg, 0.0),
        );
        let det = ax * by - ay * bx;
        if det.abs() < 1e-9 {
            continue;
        }
        let (ga, gb) = ((ux * by - uy * bx) / det, (ax * uy - ay * ux) / det);
        if ga >= -1e-6 && gb >= -1e-6 {
            gains[ia] = ga.max(0.0);
            gains[ib] = gb.max(0.0);
            l2_normalize_gains(&mut gains);
            return gains;
        }
    }
    let best = *ring
        .iter()
        .max_by(|&&a, &&b| {
            let va = adm_dir_vec(specs[a].azimuth_deg, 0.0);
            let vb = adm_dir_vec(specs[b].azimuth_deg, 0.0);
            (va[0] * ux + va[1] * uy).total_cmp(&(vb[0] * ux + vb[1] * uy))
        })
        .unwrap_or(&0);
    gains[best] = 1.0;
    gains
}

fn det3(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    a[0] * (b[1] * c[2] - b[2] * c[1]) - b[0] * (a[1] * c[2] - a[2] * c[1])
        + c[0] * (a[1] * b[2] - a[2] * b[1])
}

fn solve_3d_hull_gains(specs: &[SpeakerSpec], azimuth_deg: f64, elevation_deg: f64) -> Vec<f64> {
    let mut gains = vec![0.0_f64; specs.len()];
    let u = adm_dir_vec(azimuth_deg, elevation_deg);
    let node_vec = |idx: usize| -> [f64; 3] {
        if idx == VIRTUAL_ZENITH_IDX {
            [0.0, 0.0, 1.0]
        } else {
            adm_dir_vec(specs[idx].azimuth_deg, specs[idx].elevation_deg)
        }
    };
    let (mut best_slack, mut best_tri, mut best_w) =
        (f64::NEG_INFINITY, TRIANGLES_7_1_4[0], [0.0; 3]);
    for &tri in &TRIANGLES_7_1_4 {
        let (v0, v1, v2) = (node_vec(tri[0]), node_vec(tri[1]), node_vec(tri[2]));
        let d = det3(v0, v1, v2);
        if d.abs() < 1e-9 {
            continue;
        }
        let w = [
            det3(u, v1, v2) / d,
            det3(v0, u, v2) / d,
            det3(v0, v1, u) / d,
        ];
        let min_w = w[0].min(w[1]).min(w[2]);
        if min_w > best_slack {
            best_slack = min_w;
            best_tri = tri;
            best_w = w;
        }
    }
    for (idx, w) in best_tri.iter().zip(best_w) {
        let clamped = w.max(0.0);
        if *idx == VIRTUAL_ZENITH_IDX {
            for g in &mut gains[8..12] {
                *g += 0.5 * clamped;
            }
        } else {
            gains[*idx] += clamped;
        }
    }
    l2_normalize_gains(&mut gains);
    gains
}

/// Computes energy-preserving (`sum(g^2) == 1.0`, LFE `== 0.0`) VBAP loudspeaker gains.
pub fn compute_vbap_gains(
    target: ReferenceLoudspeakerConfig,
    azimuth_deg: f64,
    elevation_deg: f64,
) -> Vec<f64> {
    let specs = target.speakers();
    if matches!(target, ReferenceLoudspeakerConfig::Layout7_1_4) && elevation_deg > 0.0 {
        solve_3d_hull_gains(specs, azimuth_deg, elevation_deg)
    } else {
        solve_2d_horizontal(target.horizontal_ring(), specs, azimuth_deg)
    }
}
