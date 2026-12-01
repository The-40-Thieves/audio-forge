//! Shared ITU-R BS.2076 / BS.2094 ADM data types and standard BS.2051 speaker/common-ID lookup tables.

use serde::{Deserialize, Serialize};

/// ITU-R BS.2076 ADM `typeDefinition` classification.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum AdmTypeDefinition {
    DirectSpeakers,
    Objects,
    Matrix,
    Hoa,
    Binaural,
    Unknown(String),
}

/// Speaker label and spherical coordinates (degrees) for a `DirectSpeakers` channel.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AdmSpeakerPosition {
    pub label: String,
    pub azimuth_deg: f64,
    pub elevation_deg: f64,
    pub is_lfe: bool,
}

/// One time-varying spatial metadata block inside an `Objects` `audioChannelFormat`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AdmObjectBlock {
    pub start_secs: f64,
    pub duration_secs: Option<f64>,
    pub azimuth_deg: f64,
    pub elevation_deg: f64,
    pub distance: f64,
    pub gain: f64,
    pub jump_position: bool,
    pub interpolation_secs: Option<f64>,
}

/// Resolved audio semantics for one WAV/RF64 track.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum AdmTrackKind {
    DirectSpeaker(AdmSpeakerPosition),
    Object {
        object_gain: f64,
        blocks: Vec<AdmObjectBlock>,
    },
    Unsupported(AdmTypeDefinition),
}

/// Validated `chna` + `axml` association binding one WAV track (`1`-based) to ADM metadata.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AdmTrackAssociation {
    pub track_index: u16,
    pub uid: String,
    pub object_id: Option<String>,
    pub binaural_render_mode: Option<String>,
    pub kind: AdmTrackKind,
}

/// High-level programme taxonomy derived strictly from ADM `axml` + `chna` metadata.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum AdmProgrammeKind {
    ChannelBedOnly,
    ObjectOnly,
    MixedBedAndObjects,
    MissingAdm,
    UnsupportedOrMalformed,
}

/// Raw 40-byte EBU Tech 3364 / ITU-R BS.2076 `chna` audioID entry.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChnaAudioId {
    pub track_index: u16,
    pub uid: String,
    pub track_ref: String,
    pub pack_ref: String,
}

/// Converts ADM Cartesian `(X, Y, Z)` (`+Y` front, `-X` left, `+Z` up) to spherical `(az_deg, el_deg, dist)`.
pub(crate) fn cartesian_to_spherical_deg(x: f64, y: f64, z: f64) -> (f64, f64, f64) {
    let dist = (x * x + y * y + z * z).sqrt();
    if dist < 1e-12 {
        return (0.0, 0.0, 0.0);
    }
    let az = (-x).atan2(y).to_degrees();
    let el = (z / dist).clamp(-1.0, 1.0).asin().to_degrees();
    (az, el, dist)
}

pub(crate) fn parse_type_def(
    type_def: Option<&str>,
    type_label: Option<&str>,
    id: &str,
) -> Option<AdmTypeDefinition> {
    if let Some(td) = type_def {
        return Some(match td.trim().to_ascii_lowercase().as_str() {
            "directspeakers" => AdmTypeDefinition::DirectSpeakers,
            "objects" => AdmTypeDefinition::Objects,
            "matrix" => AdmTypeDefinition::Matrix,
            "hoa" | "highorderambisonics" | "higherorderambisonics" => AdmTypeDefinition::Hoa,
            "binaural" => AdmTypeDefinition::Binaural,
            other => AdmTypeDefinition::Unknown(other.to_string()),
        });
    }
    match type_label.map(str::trim) {
        Some("0001") => Some(AdmTypeDefinition::DirectSpeakers),
        Some("0002") => Some(AdmTypeDefinition::Matrix),
        Some("0003") => Some(AdmTypeDefinition::Objects),
        Some("0004") => Some(AdmTypeDefinition::Hoa),
        Some("0005") => Some(AdmTypeDefinition::Binaural),
        _ => infer_type_from_common_id(id),
    }
}

pub(crate) fn infer_type_from_common_id(id: &str) -> Option<AdmTypeDefinition> {
    let code = id.split("_").nth(1)?;
    if code.starts_with("0001") {
        Some(AdmTypeDefinition::DirectSpeakers)
    } else if code.starts_with("0002") {
        Some(AdmTypeDefinition::Matrix)
    } else if code.starts_with("0003") {
        Some(AdmTypeDefinition::Objects)
    } else if code.starts_with("0004") {
        Some(AdmTypeDefinition::Hoa)
    } else if code.starts_with("0005") {
        Some(AdmTypeDefinition::Binaural)
    } else {
        None
    }
}

pub(crate) fn spk(
    label: &str,
    azimuth_deg: f64,
    elevation_deg: f64,
    is_lfe: bool,
) -> AdmSpeakerPosition {
    AdmSpeakerPosition {
        label: label.to_string(),
        azimuth_deg,
        elevation_deg,
        is_lfe,
    }
}

const SPEAKER_ALIASES: &[(&[&str], &str, f64, f64, bool)] = &[
    (
        &["L", "FL", "M+030", "LEFT", "FRONTLEFT"],
        "M+030",
        30.0,
        0.0,
        false,
    ),
    (
        &["R", "FR", "M-030", "RIGHT", "FRONTRIGHT"],
        "M-030",
        -30.0,
        0.0,
        false,
    ),
    (
        &["C", "FC", "M+000", "M-000", "CENTRE", "CENTER"],
        "M+000",
        0.0,
        0.0,
        false,
    ),
    (&["LFE", "LFE1", "LFE2", "SUB"], "LFE", 0.0, 0.0, true),
    (
        &["LS", "SL", "M+110", "LEFT_SURROUND", "SURROUNDLEFT"],
        "M+110",
        110.0,
        0.0,
        false,
    ),
    (
        &["RS", "SR", "M-110", "RIGHT_SURROUND", "SURROUNDRIGHT"],
        "M-110",
        -110.0,
        0.0,
        false,
    ),
    (&["LSS", "M+090", "SIDELEFT"], "M+090", 90.0, 0.0, false),
    (&["RSS", "M-090", "SIDERIGHT"], "M-090", -90.0, 0.0, false),
    (
        &["LRS", "BL", "LB", "M+135", "BACKLEFT"],
        "M+135",
        135.0,
        0.0,
        false,
    ),
    (
        &["RRS", "BR", "RB", "M-135", "BACKRIGHT"],
        "M-135",
        -135.0,
        0.0,
        false,
    ),
    (
        &["BC", "M+180", "M-180", "BACKCENTRE"],
        "M+180",
        180.0,
        0.0,
        false,
    ),
    (
        &["LTF", "VHL", "U+030", "TOPFRONTLEFT"],
        "U+030",
        30.0,
        30.0,
        false,
    ),
    (
        &["RTF", "VHR", "U-030", "TOPFRONTRIGHT"],
        "U-030",
        -30.0,
        30.0,
        false,
    ),
    (&["U+045"], "U+045", 45.0, 30.0, false),
    (&["U-045"], "U-045", -45.0, 30.0, false),
    (&["U+090", "LTM", "TOPSIDELEFT"], "U+090", 90.0, 30.0, false),
    (
        &["U-090", "RTM", "TOPSIDERIGHT"],
        "U-090",
        -90.0,
        30.0,
        false,
    ),
    (
        &["LTR", "U+110", "TOPSURROUNDLEFT"],
        "U+110",
        110.0,
        30.0,
        false,
    ),
    (
        &["RTR", "U-110", "TOPSURROUNDRIGHT"],
        "U-110",
        -110.0,
        30.0,
        false,
    ),
    (&["U+135", "TOPBACKLEFT"], "U+135", 135.0, 30.0, false),
    (&["U-135", "TOPBACKRIGHT"], "U-135", -135.0, 30.0, false),
    (&["U+000", "TOPFRONTCENTRE"], "U+000", 0.0, 30.0, false),
    (&["U+180", "TOPBACKCENTRE"], "U+180", 180.0, 30.0, false),
    (&["T+000", "TOPCENTRE"], "T+000", 0.0, 90.0, false),
];

const COMMON_DEF_CHANNELS: &[(&str, &str, f64, f64, bool)] = &[
    ("00010001", "M+030", 30.0, 0.0, false),
    ("00010002", "M-030", -30.0, 0.0, false),
    ("00010003", "M+000", 0.0, 0.0, false),
    ("00010004", "LFE", 0.0, 0.0, true),
    ("00010017", "LFE", 0.0, 0.0, true),
    ("00010018", "LFE", 0.0, 0.0, true),
    ("00010005", "M+110", 110.0, 0.0, false),
    ("00010006", "M-110", -110.0, 0.0, false),
    ("00010007", "M+022", 22.5, 0.0, false),
    ("00010008", "M-022", -22.5, 0.0, false),
    ("00010009", "M+180", 180.0, 0.0, false),
    ("0001000a", "M+090", 90.0, 0.0, false),
    ("0001000b", "M-090", -90.0, 0.0, false),
    ("0001000c", "T+000", 0.0, 90.0, false),
    ("0001000d", "U+030", 30.0, 30.0, false),
    ("0001000e", "U+000", 0.0, 30.0, false),
    ("0001000f", "U-030", -30.0, 30.0, false),
    ("00010010", "U+110", 110.0, 30.0, false),
    ("00010011", "U+180", 180.0, 30.0, false),
    ("00010012", "U-110", -110.0, 30.0, false),
    ("00010013", "U+090", 90.0, 30.0, false),
    ("00010014", "U-090", -90.0, 30.0, false),
    ("00010015", "U+135", 135.0, 30.0, false),
    ("00010016", "U-135", -135.0, 30.0, false),
];

/// Resolves standard ITU-R BS.2051 / ADM speaker labels (`M+030`, `L`, `LFE`, `U+030`, etc.).
pub(crate) fn lookup_speaker_label(raw: &str) -> Option<AdmSpeakerPosition> {
    let upper = raw.trim().to_ascii_uppercase();
    SPEAKER_ALIASES
        .iter()
        .find(|(keys, ..)| keys.iter().any(|&k| k == upper))
        .map(|(_, lbl, az, el, lfe)| {
            let out_lbl = if *lfe && upper.starts_with("LFE") {
                &upper
            } else {
                *lbl
            };
            spk(out_lbl, *az, *el, *lfe)
        })
        .or_else(|| parse_bs2051_label(&upper))
}

fn parse_bs2051_label(upper: &str) -> Option<AdmSpeakerPosition> {
    let (el, rest) = if let Some(r) = upper.strip_prefix("M") {
        (0.0, r)
    } else if let Some(r) = upper.strip_prefix("U") {
        (30.0, r)
    } else if let Some(r) = upper.strip_prefix("B") {
        (-15.0, r)
    } else {
        (90.0, upper.strip_prefix("T")?)
    };
    let az: f64 = rest.parse().ok()?;
    if !az.is_finite() || az.abs() > 180.0 {
        return None;
    }
    Some(spk(upper, az, el, false))
}

/// Resolves ITU-R BS.2094 common definition `AC_0001xxxx` (or derived `AT_0001xxxx_01`).
pub(crate) fn lookup_common_channel_id(id: &str) -> Option<AdmSpeakerPosition> {
    let lower = id.split("_").nth(1)?.to_ascii_lowercase();
    COMMON_DEF_CHANNELS
        .iter()
        .find(|(code, ..)| *code == lower)
        .map(|(_, lbl, az, el, lfe)| spk(lbl, *az, *el, *lfe))
}
