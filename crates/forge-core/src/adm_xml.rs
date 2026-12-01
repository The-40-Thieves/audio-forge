//! Bounded pure-Rust ITU-R BS.2076 / BS.2094 ADM `axml` element parser.

use crate::adm_defs::parse_type_def;
pub(crate) use crate::adm_xml_scan::{
    ParsedAxml, RawBlock, XmlAudioObject, XmlChannelFormat, XmlPackFormat, XmlTrackUid,
};
use crate::adm_xml_scan::{
    attr_get, attr_str, find_unquoted_gt, local_name, parse_adm_timecode, parse_attributes,
    parse_gain_value, push_unique, skip_special_markup, unescape_xml,
};

const MAX_ADM_ELEMENTS: usize = 131_072;
const MAX_ADM_BLOCKS_PER_CHANNEL: usize = 65_536;
const MAX_XML_DEPTH: usize = 64;

#[derive(Debug)]
struct ActiveBlock {
    start_secs: f64,
    duration_secs: Option<f64>,
    speaker_label: Option<String>,
    cartesian: bool,
    az: f64,
    el: f64,
    dist: f64,
    x: f64,
    y: f64,
    z: f64,
    gain: f64,
    jump_position: bool,
    interpolation_secs: Option<f64>,
}

impl ActiveBlock {
    fn into_raw(self) -> RawBlock {
        let (az_or_x, el_or_y, dist_or_z) = if self.cartesian {
            (self.x, self.y, Some(self.z))
        } else {
            (self.az, self.el, Some(self.dist))
        };
        RawBlock {
            start_secs: self.start_secs,
            duration_secs: self.duration_secs,
            speaker_label: self.speaker_label,
            cartesian: self.cartesian,
            az_or_x,
            el_or_y,
            dist_or_z,
            gain: self.gain,
            jump_position: self.jump_position,
            interpolation_secs: self.interpolation_secs,
        }
    }
}

#[derive(Debug, Default)]
struct ParserState {
    parsed: ParsedAxml,
    current_prog: Option<(String, Vec<String>)>,
    current_content: Option<(String, Vec<String>)>,
    current_object: Option<(String, XmlAudioObject)>,
    current_pack: Option<(String, XmlPackFormat)>,
    current_channel: Option<(String, XmlChannelFormat)>,
    current_block: Option<ActiveBlock>,
    current_track_fmt: Option<(String, Option<String>)>,
    current_stream_fmt: Option<(String, Option<String>, Option<String>)>,
    current_uid: Option<(String, XmlTrackUid)>,
    last_position_coord: Option<String>,
    last_gain_db: bool,
}

fn open_object_node(state: &mut ParserState, attrs: &[(String, String)]) {
    let mut obj = XmlAudioObject {
        gain: 1.0,
        ..Default::default()
    };
    if let Some(m) = attr_get(attrs, "binauralRenderMode") {
        push_unique(&mut state.parsed.binaural_modes, m);
        obj.binaural_mode = Some(m.trim().to_string());
    }
    state.current_object = Some((attr_str(attrs, "audioObjectID"), obj));
}

fn open_format_node(state: &mut ParserState, tag: &str, attrs: &[(String, String)]) -> bool {
    match tag {
        "audioPackFormat" => {
            let id = attr_str(attrs, "audioPackFormatID");
            let td = parse_type_def(
                attr_get(attrs, "typeDefinition"),
                attr_get(attrs, "typeLabel"),
                &id,
            );
            state.current_pack = Some((
                id,
                XmlPackFormat {
                    type_def: td,
                    ..Default::default()
                },
            ));
        }
        "audioChannelFormat" => {
            let id = attr_str(attrs, "audioChannelFormatID");
            let td = parse_type_def(
                attr_get(attrs, "typeDefinition"),
                attr_get(attrs, "typeLabel"),
                &id,
            );
            state.current_channel = Some((
                id,
                XmlChannelFormat {
                    type_def: td,
                    blocks: Vec::new(),
                },
            ));
        }
        _ => return false,
    }
    true
}

fn start_hierarchy_element(state: &mut ParserState, tag: &str, attrs: &[(String, String)]) -> bool {
    match tag {
        "audioProgramme" => {
            state.current_prog = Some((attr_str(attrs, "audioProgrammeID"), Vec::new()));
        }
        "audioContent" => {
            state.current_content = Some((attr_str(attrs, "audioContentID"), Vec::new()));
        }
        "audioObject" => open_object_node(state, attrs),
        _ => return open_format_node(state, tag, attrs),
    }
    true
}

fn start_element(
    state: &mut ParserState,
    tag: &str,
    attrs: &[(String, String)],
) -> Result<(), String> {
    if start_hierarchy_element(state, tag, attrs) {
        return Ok(());
    }
    match tag {
        "audioBlockFormat" => start_block_element(state, attrs)?,
        "audioTrackFormat" => {
            state.current_track_fmt = Some((attr_str(attrs, "audioTrackFormatID"), None));
        }
        "audioStreamFormat" => {
            state.current_stream_fmt = Some((attr_str(attrs, "audioStreamFormatID"), None, None));
        }
        "audioTrackUID" => {
            state.current_uid = Some((attr_str(attrs, "UID"), XmlTrackUid::default()));
        }
        "position" => {
            state.last_position_coord = attr_get(attrs, "coordinate").map(str::to_ascii_lowercase);
        }
        "gain" => {
            state.last_gain_db =
                attr_get(attrs, "gainUnit").is_some_and(|u| u.eq_ignore_ascii_case("db"));
        }
        "jumpPosition" => {
            if let Some(blk) = &mut state.current_block {
                blk.interpolation_secs = attr_get(attrs, "interpolationLength")
                    .map(parse_adm_timecode)
                    .transpose()?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn start_block_element(state: &mut ParserState, attrs: &[(String, String)]) -> Result<(), String> {
    let start_secs = attr_get(attrs, "rtime")
        .map(parse_adm_timecode)
        .transpose()?
        .unwrap_or(0.0);
    let duration_secs = attr_get(attrs, "duration")
        .map(parse_adm_timecode)
        .transpose()?;
    state.current_block = Some(ActiveBlock {
        start_secs,
        duration_secs,
        speaker_label: None,
        cartesian: false,
        az: 0.0,
        el: 0.0,
        dist: 1.0,
        x: 0.0,
        y: 1.0,
        z: 0.0,
        gain: 1.0,
        jump_position: false,
        interpolation_secs: None,
    });
    Ok(())
}

fn apply_ref_element_text(state: &mut ParserState, tag: &str, val: &str) -> bool {
    match tag {
        "audioContentIDRef" => {
            if let Some((_, refs)) = &mut state.current_prog {
                push_unique(refs, val);
            }
        }
        "audioObjectIDRef" => apply_object_ref(state, val),
        "audioPackFormatIDRef" => apply_pack_ref(state, val),
        "audioChannelFormatIDRef" => apply_channel_ref(state, val),
        "audioTrackUIDRef" => {
            if let Some((_, obj)) = &mut state.current_object {
                push_unique(&mut obj.uid_refs, val);
            }
        }
        "audioTrackFormatIDRef" => {
            if let Some((_, uid)) = &mut state.current_uid {
                uid.track_ref = Some(val.to_string());
            }
        }
        "audioStreamFormatIDRef" => {
            if let Some((_, sref)) = &mut state.current_track_fmt {
                *sref = Some(val.to_string());
            }
        }
        "binauralRenderMode" => apply_binaural_text(state, val),
        _ => return false,
    }
    true
}

fn apply_element_text(state: &mut ParserState, tag: &str, text: &str) -> Result<(), String> {
    let val = text.trim();
    if !val.is_empty()
        && !apply_ref_element_text(state, tag, val)
        && matches!(
            tag,
            "speakerLabel" | "cartesian" | "position" | "gain" | "jumpPosition"
        )
    {
        apply_block_or_object_field(state, tag, val)?;
    }
    Ok(())
}

fn apply_object_ref(state: &mut ParserState, val: &str) {
    if let Some((_, refs)) = &mut state.current_content {
        push_unique(refs, val);
    } else if let Some((_, obj)) = &mut state.current_object {
        push_unique(&mut obj.object_refs, val);
    }
}

fn apply_binaural_text(state: &mut ParserState, val: &str) {
    push_unique(&mut state.parsed.binaural_modes, val);
    if let Some((_, obj)) = &mut state.current_object {
        obj.binaural_mode = Some(val.to_string());
    }
}

fn apply_pack_ref(state: &mut ParserState, val: &str) {
    if let Some((_, obj)) = &mut state.current_object {
        push_unique(&mut obj.pack_refs, val);
    } else if let Some((_, pack)) = &mut state.current_pack {
        push_unique(&mut pack.pack_refs, val);
    } else if let Some((_, _, pack_ref)) = &mut state.current_stream_fmt {
        *pack_ref = Some(val.to_string());
    } else if let Some((_, uid)) = &mut state.current_uid {
        uid.pack_ref = Some(val.to_string());
    }
}

fn apply_channel_ref(state: &mut ParserState, val: &str) {
    if let Some((_, pack)) = &mut state.current_pack {
        push_unique(&mut pack.channel_refs, val);
    } else if let Some((_, ch_ref, _)) = &mut state.current_stream_fmt {
        *ch_ref = Some(val.to_string());
    } else if let Some((_, uid)) = &mut state.current_uid {
        uid.channel_ref = Some(val.to_string());
    }
}

fn apply_position_coord(
    blk: &mut ActiveBlock,
    coord: Option<&str>,
    val: &str,
) -> Result<(), String> {
    let num: f64 = val
        .parse()
        .map_err(|_| format!("Invalid ADM <position> coordinate '{val}'"))?;
    if !num.is_finite() {
        return Err("Non-finite ADM <position> coordinate".to_string());
    }
    match coord {
        Some("azimuth") => blk.az = num,
        Some("elevation") => blk.el = num,
        Some("distance") => blk.dist = num,
        Some("x") => blk.x = num,
        Some("y") => blk.y = num,
        Some("z") => blk.z = num,
        _ => {}
    }
    Ok(())
}

fn apply_block_or_object_field(
    state: &mut ParserState,
    tag: &str,
    val: &str,
) -> Result<(), String> {
    if tag == "gain" {
        let g = parse_gain_value(val, state.last_gain_db)?;
        if let Some(blk) = &mut state.current_block {
            blk.gain = g;
        } else if let Some((_, obj)) = &mut state.current_object {
            obj.gain = g;
        }
        return Ok(());
    }
    let Some(blk) = &mut state.current_block else {
        return Ok(());
    };
    let flag = val == "1" || val.eq_ignore_ascii_case("true");
    match tag {
        "speakerLabel" => blk.speaker_label = Some(val.to_string()),
        "cartesian" => blk.cartesian = flag,
        "jumpPosition" => blk.jump_position = flag,
        "position" => apply_position_coord(blk, state.last_position_coord.as_deref(), val)?,
        _ => {}
    }
    Ok(())
}

fn end_hierarchy_element(state: &mut ParserState, tag: &str) -> bool {
    match tag {
        "audioProgramme" => {
            if let Some(p) = state.current_prog.take() {
                state.parsed.programmes.push(p);
            }
        }
        "audioContent" => {
            if let Some((id, refs)) = state.current_content.take() {
                state.parsed.contents.insert(id, refs);
            }
        }
        "audioObject" => {
            if let Some((id, obj)) = state.current_object.take() {
                state.parsed.objects.insert(id, obj);
            }
        }
        "audioPackFormat" => {
            if let Some((id, pack)) = state.current_pack.take() {
                state.parsed.pack_formats.insert(id, pack);
            }
        }
        "audioChannelFormat" => {
            if let Some((id, ch)) = state.current_channel.take() {
                state.parsed.channel_formats.insert(id, ch);
            }
        }
        _ => return false,
    }
    true
}

fn end_element(state: &mut ParserState, tag: &str) -> Result<(), String> {
    if end_hierarchy_element(state, tag) {
        return Ok(());
    }
    match tag {
        "audioBlockFormat" => {
            if let Some(blk) = state.current_block.take()
                && let Some((_, ch)) = &mut state.current_channel
            {
                if ch.blocks.len() >= MAX_ADM_BLOCKS_PER_CHANNEL {
                    return Err(
                        "ADM audioChannelFormat exceeds MAX_ADM_BLOCKS_PER_CHANNEL".to_string()
                    );
                }
                ch.blocks.push(blk.into_raw());
            }
        }
        "audioTrackFormat" => {
            if let Some((id, Some(sref))) = state.current_track_fmt.take() {
                state.parsed.track_formats.insert(id, sref);
            }
        }
        "audioStreamFormat" => {
            if let Some((id, ch, pack)) = state.current_stream_fmt.take() {
                state.parsed.stream_formats.insert(id, (ch, pack));
            }
        }
        "audioTrackUID" => {
            if let Some((id, uid)) = state.current_uid.take() {
                state.parsed.track_uids.insert(id, uid);
            }
        }
        "position" => state.last_position_coord = None,
        "gain" => state.last_gain_db = false,
        _ => {}
    }
    Ok(())
}

fn process_closing_tag(
    inside: &str,
    stack: &mut Vec<String>,
    state: &mut ParserState,
) -> Result<bool, String> {
    let Some(close_raw) = inside.strip_prefix("/") else {
        return Ok(false);
    };
    let close_tag = local_name(close_raw.trim());
    let expected = stack
        .pop()
        .ok_or_else(|| format!("Unexpected closing </{close_tag}>"))?;
    if expected != close_tag {
        return Err(format!(
            "Mismatched closing </{close_tag}> (expected </{expected}>)"
        ));
    }
    end_element(state, close_tag)?;
    Ok(true)
}

fn step_xml_tag(
    xml: &str,
    lt: usize,
    stack: &mut Vec<String>,
    state: &mut ParserState,
) -> Result<usize, String> {
    if let Some(next_pos) = skip_special_markup(xml, lt)? {
        return Ok(next_pos);
    }
    let gt = find_unquoted_gt(xml, lt + 1).ok_or("Unclosed XML tag in ADM axml")?;
    let inside = xml[lt + 1..gt].trim();
    if process_closing_tag(inside, stack, state)? {
        return Ok(gt + 1);
    }
    let mut split = inside.splitn(2, char::is_whitespace);
    let raw_name = split.next().unwrap_or("");
    let tag_name = local_name(raw_name.trim_end_matches("/"));
    if tag_name.is_empty() {
        return Err("Empty XML tag name in ADM axml".to_string());
    }
    let (attrs, attrs_self_close) = split
        .next()
        .map(|s| parse_attributes(s.trim()))
        .transpose()?
        .unwrap_or((Vec::new(), false));
    start_element(state, tag_name, &attrs)?;
    if raw_name.ends_with("/") || attrs_self_close {
        end_element(state, tag_name)?;
    } else if stack.len() >= MAX_XML_DEPTH {
        return Err("ADM axml nesting depth exceeds limit".to_string());
    } else {
        stack.push(tag_name.to_string());
    }
    Ok(gt + 1)
}

pub(crate) fn parse_adm_axml_document(xml: &str) -> Result<ParsedAxml, String> {
    let mut state = ParserState::default();
    let mut stack: Vec<String> = Vec::new();
    let (mut pos, mut elements) = (0usize, 0usize);
    while pos < xml.len() {
        let Some(rel_lt) = xml[pos..].find("<") else {
            break;
        };
        let lt = pos + rel_lt;
        if lt > pos
            && let Some(top) = stack.last()
        {
            apply_element_text(&mut state, top, &unescape_xml(&xml[pos..lt]))?;
        }
        elements += 1;
        if elements > MAX_ADM_ELEMENTS {
            return Err("ADM axml exceeds MAX_ADM_ELEMENTS".to_string());
        }
        pos = step_xml_tag(xml, lt, &mut stack, &mut state)?;
    }
    if !stack.is_empty() {
        return Err(format!(
            "Unclosed XML element <{}> in ADM axml",
            stack.join(">/<")
        ));
    }
    if elements == 0 {
        return Err("ADM axml contains no XML elements".to_string());
    }
    Ok(state.parsed)
}
