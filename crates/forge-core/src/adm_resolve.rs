//! Graph resolver linking `chna` track entries to parsed `axml` hierarchy objects and blocks.

use std::collections::{HashMap, HashSet};

use crate::adm_defs::{
    AdmObjectBlock, AdmSpeakerPosition, AdmTrackAssociation, AdmTrackKind, AdmTypeDefinition,
    ChnaAudioId, cartesian_to_spherical_deg, infer_type_from_common_id, lookup_common_channel_id,
    lookup_speaker_label, spk,
};
use crate::adm_xml::{ParsedAxml, RawBlock};

fn collect_object_map(parsed: &ParsedAxml) -> HashMap<String, (String, Option<String>, f64)> {
    let mut uid_meta: HashMap<String, (String, Option<String>, f64)> = HashMap::new();
    let mut active_objs = HashSet::new();
    for (_, content_refs) in &parsed.programmes {
        for cref in content_refs {
            if let Some(obj_refs) = parsed.contents.get(cref) {
                for oref in obj_refs {
                    active_objs.insert(oref.clone());
                }
            }
        }
    }
    let obj_iter: Vec<&String> = if active_objs.is_empty() {
        parsed.objects.keys().collect()
    } else {
        active_objs
            .iter()
            .filter(|id| parsed.objects.contains_key(*id))
            .collect()
    };
    for oid in obj_iter {
        if let Some(obj) = parsed.objects.get(oid) {
            for uid in &obj.uid_refs {
                uid_meta.insert(
                    uid.clone(),
                    (oid.clone(), obj.binaural_mode.clone(), obj.gain),
                );
            }
        }
    }
    uid_meta
}

fn resolve_channel_and_pack_type(
    parsed: &ParsedAxml,
    entry: &ChnaAudioId,
) -> (Option<String>, Option<String>, Option<AdmTypeDefinition>) {
    let uid_node = parsed.track_uids.get(&entry.uid);
    let track_ref = if entry.track_ref.is_empty() {
        uid_node.and_then(|u| u.track_ref.clone())
    } else {
        Some(entry.track_ref.clone())
    };
    let stream_ids = track_ref
        .as_deref()
        .and_then(|tr| parsed.track_formats.get(tr))
        .and_then(|sf| parsed.stream_formats.get(sf));

    let ch_id = uid_node
        .and_then(|u| u.channel_ref.clone())
        .or_else(|| stream_ids.and_then(|(c, _)| c.clone()))
        .or_else(|| {
            (!entry.track_ref.is_empty()).then(|| derive_channel_id_from_track(&entry.track_ref))
        });
    let pack_id = (!entry.pack_ref.is_empty())
        .then(|| entry.pack_ref.clone())
        .or_else(|| uid_node.and_then(|u| u.pack_ref.clone()))
        .or_else(|| stream_ids.and_then(|(_, p)| p.clone()));

    let td = ch_id
        .as_deref()
        .and_then(|c| parsed.channel_formats.get(c))
        .and_then(|cf| cf.type_def.clone())
        .or_else(|| {
            pack_id
                .as_deref()
                .and_then(|p| parsed.pack_formats.get(p))
                .and_then(|pf| pf.type_def.clone())
        })
        .or_else(|| ch_id.as_deref().and_then(infer_type_from_common_id))
        .or_else(|| pack_id.as_deref().and_then(infer_type_from_common_id))
        .or_else(|| infer_type_from_common_id(&entry.track_ref));

    (ch_id, pack_id, td)
}

fn derive_channel_id_from_track(track_ref: &str) -> String {
    if let Some(code) = track_ref.strip_prefix("AT_") {
        let base = code.split("_").next().unwrap_or(code);
        return format!("AC_{base}");
    }
    track_ref.to_string()
}

fn block_to_speaker_pos(ch_id: &str, blocks: &[RawBlock]) -> Option<AdmSpeakerPosition> {
    if let Some(first) = blocks.first() {
        if let Some(lbl) = &first.speaker_label
            && let Some(pos) = lookup_speaker_label(lbl)
        {
            return Some(pos);
        }
        if first.cartesian {
            let (az, el, _) = cartesian_to_spherical_deg(
                first.az_or_x,
                first.el_or_y,
                first.dist_or_z.unwrap_or(0.0),
            );
            return Some(spk(&format!("XY({az:.0},{el:.0})"), az, el, false));
        }
        return Some(spk(
            &format!("AZ({:.0},{:.0})", first.az_or_x, first.el_or_y),
            first.az_or_x,
            first.el_or_y,
            false,
        ));
    }
    lookup_common_channel_id(ch_id)
}

fn block_to_object_block(raw: &RawBlock) -> AdmObjectBlock {
    let (azimuth_deg, elevation_deg, distance) = if raw.cartesian {
        cartesian_to_spherical_deg(raw.az_or_x, raw.el_or_y, raw.dist_or_z.unwrap_or(0.0))
    } else {
        (raw.az_or_x, raw.el_or_y, raw.dist_or_z.unwrap_or(1.0))
    };
    AdmObjectBlock {
        start_secs: raw.start_secs,
        duration_secs: raw.duration_secs,
        azimuth_deg,
        elevation_deg,
        distance,
        gain: raw.gain,
        jump_position: raw.jump_position,
        interpolation_secs: raw.interpolation_secs,
    }
}

fn build_track_kind(
    parsed: &ParsedAxml,
    entry: &ChnaAudioId,
    obj_gain: f64,
) -> Result<AdmTrackKind, String> {
    let (ch_id, _pack_id, td_opt) = resolve_channel_and_pack_type(parsed, entry);
    let td = td_opt.ok_or_else(|| {
        format!(
            "Track {} (UID '{}') lacks ADM typeDefinition",
            entry.track_index, entry.uid
        )
    })?;
    let blocks = ch_id
        .as_deref()
        .and_then(|c| parsed.channel_formats.get(c))
        .map(|cf| cf.blocks.as_slice())
        .unwrap_or(&[]);
    match td {
        AdmTypeDefinition::DirectSpeakers => {
            let cid = ch_id.as_deref().ok_or_else(|| {
                format!(
                    "Track {} DirectSpeakers lacks audioChannelFormat",
                    entry.track_index
                )
            })?;
            let pos = block_to_speaker_pos(cid, blocks).ok_or_else(|| {
                format!(
                    "Track {} DirectSpeakers '{cid}' unknown speaker",
                    entry.track_index
                )
            })?;
            Ok(AdmTrackKind::DirectSpeaker(pos))
        }
        AdmTypeDefinition::Objects => Ok(AdmTrackKind::Object {
            object_gain: obj_gain,
            blocks: blocks.iter().map(block_to_object_block).collect(),
        }),
        other => Ok(AdmTrackKind::Unsupported(other)),
    }
}

fn resolve_single_entry(
    parsed: &ParsedAxml,
    uid_meta: &HashMap<String, (String, Option<String>, f64)>,
    entry: &ChnaAudioId,
    total_channels: u16,
    seen_tracks: &mut HashSet<u16>,
) -> Result<Option<AdmTrackAssociation>, String> {
    if entry.track_index == 0 {
        return Ok(None);
    }
    if entry.track_index > total_channels {
        return Err(format!(
            "chna track_index {} exceeds fmt channels ({total_channels})",
            entry.track_index
        ));
    }
    if !seen_tracks.insert(entry.track_index) {
        return Err(format!(
            "Duplicate active chna mapping for track_index {}",
            entry.track_index
        ));
    }
    if !parsed.track_uids.contains_key(&entry.uid) {
        return Err(format!(
            "chna UID '{}' on track {} missing in axml",
            entry.uid, entry.track_index
        ));
    }
    let (obj_id, binaural_mode, obj_gain) = uid_meta.get(&entry.uid).cloned().ok_or_else(|| {
        format!(
            "audioTrackUID '{}' on track {} not in active audioObject",
            entry.uid, entry.track_index
        )
    })?;
    let kind = build_track_kind(parsed, entry, obj_gain)?;
    Ok(Some(AdmTrackAssociation {
        track_index: entry.track_index,
        uid: entry.uid.clone(),
        object_id: Some(obj_id),
        binaural_render_mode: binaural_mode,
        kind,
    }))
}

pub(crate) fn resolve_adm_tracks(
    parsed: &ParsedAxml,
    chna_entries: &[ChnaAudioId],
    total_channels: u16,
    errors: &mut Vec<String>,
) -> Vec<AdmTrackAssociation> {
    let uid_meta = collect_object_map(parsed);
    let mut seen_tracks: HashSet<u16> = HashSet::new();
    let mut associations = Vec::new();
    for entry in chna_entries {
        match resolve_single_entry(parsed, &uid_meta, entry, total_channels, &mut seen_tracks) {
            Ok(Some(assoc)) => associations.push(assoc),
            Ok(None) => {}
            Err(msg) => errors.push(msg),
        }
    }
    associations.sort_by_key(|a| a.track_index);
    associations
}
