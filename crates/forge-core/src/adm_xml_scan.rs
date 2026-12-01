//! Bounded low-level XML attribute, timecode, and markup scanning helpers for ADM `axml`.

use std::collections::HashMap;

use crate::adm_defs::AdmTypeDefinition;

const DOUBLE_QUOTE_BYTE: u8 = 0x22;
const SINGLE_QUOTE_BYTE: u8 = 0x27;

#[derive(Debug, Default)]
pub(crate) struct RawBlock {
    pub start_secs: f64,
    pub duration_secs: Option<f64>,
    pub speaker_label: Option<String>,
    pub cartesian: bool,
    pub az_or_x: f64,
    pub el_or_y: f64,
    pub dist_or_z: Option<f64>,
    pub gain: f64,
    pub jump_position: bool,
    pub interpolation_secs: Option<f64>,
}

#[derive(Debug, Default)]
pub(crate) struct XmlAudioObject {
    pub gain: f64,
    pub binaural_mode: Option<String>,
    pub pack_refs: Vec<String>,
    pub uid_refs: Vec<String>,
    pub object_refs: Vec<String>,
}

#[derive(Debug, Default)]
pub(crate) struct XmlPackFormat {
    pub type_def: Option<AdmTypeDefinition>,
    pub channel_refs: Vec<String>,
    pub pack_refs: Vec<String>,
}

#[derive(Debug, Default)]
pub(crate) struct XmlChannelFormat {
    pub type_def: Option<AdmTypeDefinition>,
    pub blocks: Vec<RawBlock>,
}

#[derive(Debug, Default)]
pub(crate) struct XmlTrackUid {
    pub track_ref: Option<String>,
    pub channel_ref: Option<String>,
    pub pack_ref: Option<String>,
}

#[derive(Debug, Default)]
pub(crate) struct ParsedAxml {
    pub programmes: Vec<(String, Vec<String>)>,
    pub contents: HashMap<String, Vec<String>>,
    pub objects: HashMap<String, XmlAudioObject>,
    pub pack_formats: HashMap<String, XmlPackFormat>,
    pub channel_formats: HashMap<String, XmlChannelFormat>,
    pub track_formats: HashMap<String, String>,
    pub stream_formats: HashMap<String, (Option<String>, Option<String>)>,
    pub track_uids: HashMap<String, XmlTrackUid>,
    pub binaural_modes: Vec<String>,
}

pub(crate) fn unescape_xml(text: &str) -> String {
    text.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
}

pub(crate) fn local_name(name: &str) -> &str {
    name.rsplit(":").next().unwrap_or(name)
}

pub(crate) fn push_unique(vec: &mut Vec<String>, val: &str) {
    let trimmed = val.trim();
    if !trimmed.is_empty() && !vec.iter().any(|x| x == trimmed) {
        vec.push(trimmed.to_string());
    }
}

pub(crate) fn attr_get<'a>(attrs: &'a [(String, String)], key: &str) -> Option<&'a str> {
    attrs
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.as_str())
}

pub(crate) fn attr_str(attrs: &[(String, String)], key: &str) -> String {
    attr_get(attrs, key).unwrap_or("").to_string()
}

pub(crate) fn parse_gain_value(raw: &str, is_db: bool) -> Result<f64, String> {
    let v: f64 = raw
        .trim()
        .parse()
        .map_err(|_| format!("Invalid ADM <gain> value '{raw}'"))?;
    if !v.is_finite() {
        return Err("Non-finite ADM <gain> value".to_string());
    }
    Ok(if is_db { 10.0_f64.powf(v / 20.0) } else { v })
}

/// Parses ITU-R BS.2076 ADM timestamps (`HH:MM:SS.fffff` or `HH:MM:SS.fffffSxxxxx`).
pub(crate) fn parse_adm_timecode(raw: &str) -> Result<f64, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(0.0);
    }
    let main_part = trimmed.split("S").next().unwrap_or(trimmed);
    let mut parts = main_part.split(":");
    let hh: f64 = parts
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("Invalid ADM timecode '{raw}'"))?;
    let mm: f64 = parts
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("Invalid ADM timecode '{raw}'"))?;
    let ss: f64 = parts
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("Invalid ADM timecode '{raw}'"))?;
    if parts.next().is_some() || !hh.is_finite() || !mm.is_finite() || !ss.is_finite() {
        return Err(format!("Invalid ADM timecode '{raw}'"));
    }
    let base = hh * 3600.0 + mm * 60.0 + ss;
    if let Some(sub) = trimmed.split("S").nth(1) {
        let mut sub_parts = sub.split("/");
        let num: f64 = sub_parts
            .next()
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| format!("Invalid ADM rational timecode '{raw}'"))?;
        let den: f64 = sub_parts.next().and_then(|s| s.parse().ok()).unwrap_or(1.0);
        if den <= 0.0 || !num.is_finite() || !den.is_finite() {
            return Err(format!("Invalid ADM rational timecode '{raw}'"));
        }
        return Ok((base + num / den).max(0.0));
    }
    Ok(base.max(0.0))
}

fn skip_ws(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

fn read_single_attr(
    rest: &str,
    bytes: &[u8],
    mut i: usize,
) -> Result<(String, String, usize), String> {
    let name_start = i;
    while i < bytes.len() && bytes[i] != b'=' && !bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    let key = rest[name_start..i].trim().to_string();
    i = skip_ws(bytes, i);
    if i >= bytes.len() || bytes[i] != b'=' {
        return Err(format!("Malformed XML attribute near '{key}'"));
    }
    i = skip_ws(bytes, i + 1);
    let quote = *bytes
        .get(i)
        .filter(|&&b| b == DOUBLE_QUOTE_BYTE || b == SINGLE_QUOTE_BYTE)
        .ok_or_else(|| format!("Missing quote for XML attribute '{key}'"))?;
    i += 1;
    let val_start = i;
    while i < bytes.len() && bytes[i] != quote {
        i += 1;
    }
    if i >= bytes.len() {
        return Err(format!("Unclosed attribute value for '{key}'"));
    }
    Ok((key, unescape_xml(&rest[val_start..i]), i + 1))
}

pub(crate) fn parse_attributes(rest: &str) -> Result<(Vec<(String, String)>, bool), String> {
    let mut attrs = Vec::new();
    let bytes = rest.as_bytes();
    let mut i = skip_ws(bytes, 0);
    while i < bytes.len() {
        if bytes[i] == b'/' && i + 1 == bytes.len() {
            return Ok((attrs, true));
        }
        let (k, v, next) = read_single_attr(rest, bytes, i)?;
        attrs.push((k, v));
        i = skip_ws(bytes, next);
    }
    Ok((attrs, false))
}

pub(crate) fn find_unquoted_gt(s: &str, start: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut quote: Option<u8> = None;
    let mut i = start;
    while i < bytes.len() {
        let b = bytes[i];
        match quote {
            Some(q) if b == q => quote = None,
            None if b == DOUBLE_QUOTE_BYTE || b == SINGLE_QUOTE_BYTE => quote = Some(b),
            None if b == b'>' => return Some(i),
            _ => {}
        }
        i += 1;
    }
    None
}

pub(crate) fn skip_special_markup(xml: &str, start: usize) -> Result<Option<usize>, String> {
    let rest = &xml[start..];
    for (prefix, end_tok, err) in [
        ("<!--", "-->", "Unclosed XML comment in ADM axml"),
        ("<?", "?>", "Unclosed XML declaration in ADM axml"),
        ("<![CDATA[", "]]>", "Unclosed CDATA in ADM axml"),
        ("<!", ">", "Unclosed DOCTYPE/markup in ADM axml"),
    ] {
        if rest.starts_with(prefix) {
            let end = rest.find(end_tok).ok_or(err)?;
            return Ok(Some(start + end + end_tok.len()));
        }
    }
    Ok(None)
}
