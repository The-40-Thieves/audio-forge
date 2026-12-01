//! Graph resolver linking `chna` track entries to parsed `axml` hierarchy objects and blocks.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::adm_defs::{
    AdmObjectBlock, AdmSpeakerPosition, AdmTrackAssociation, AdmTrackKind, AdmTypeDefinition,
    ChnaAudioId, cartesian_to_spherical_deg, infer_type_from_common_id, lookup_common_channel_id,
    lookup_speaker_label, spk,
};
use crate::adm_xml::{ParsedAxml, RawBlock};

fn expand_active_objects(
    parsed: &ParsedAxml,
    roots: Vec<String>,
) -> Vec<(String, f64, Option<String>)> {
    let mut queue: VecDeque<(String, f64, Option<String>)> =
        roots.into_iter().map(|id| (id, 1.0_f64, None)).collect();
    let mut visited = HashSet::new();
    let mut expanded = Vec::new();
    while let Some((oid, parent_gain, parent_bin)) = queue.pop_front() {
        if !visited.insert(oid.clone()) {
            continue;
        }
        let Some(obj) = parsed.objects.get(&oid) else {
            continue;
        };
        let eff_gain = parent_gain * obj.gain;
        let eff_bin = obj.binaural_mode.clone().or(parent_bin);
        for child_id in &obj.object_refs {
            if !visited.contains(child_id) {
                queue.push_back((child_id.clone(), eff_gain, eff_bin.clone()));
            }
        }
        expanded.push((oid, eff_gain, eff_bin));
    }
    expanded
}

fn collect_object_map(parsed: &ParsedAxml) -> HashMap<String, (String, Option<String>, f64)> {
    let mut roots = Vec::new();
    for (_, content_refs) in &parsed.programmes {
        for cref in content_refs {
            if let Some(obj_refs) = parsed.contents.get(cref) {
                roots.extend(obj_refs.iter().cloned());
            }
        }
    }
    if roots.is_empty() {
        roots = parsed.objects.keys().cloned().collect();
    }
    let mut uid_meta: HashMap<String, (String, Option<String>, f64)> = HashMap::new();
    for (oid, eff_gain, eff_bin) in expand_active_objects(parsed, roots) {
        if let Some(obj) = parsed.objects.get(&oid) {
            for uid in &obj.uid_refs {
                uid_meta.insert(uid.clone(), (oid.clone(), eff_bin.clone(), eff_gain));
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
    let unmapped: Vec<u16> = (1..=total_channels)
        .filter(|ch| !seen_tracks.contains(ch))
        .collect();
    if !unmapped.is_empty() {
        errors.push(format!(
            "WAV channel(s) {unmapped:?} lack active chna/axml ADM associations"
        ));
    }
    associations.sort_by_key(|a| a.track_index);
    associations
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adm_xml::{XmlAudioObject, XmlChannelFormat, XmlPackFormat, XmlTrackUid};

    fn insert_object_formats(parsed: &mut ParsedAxml) {
        parsed.pack_formats.insert(
            "AP_1".into(),
            XmlPackFormat {
                type_def: Some(AdmTypeDefinition::Objects),
                channel_refs: vec!["AC_1".into()],
                ..Default::default()
            },
        );
        parsed.channel_formats.insert(
            "AC_1".into(),
            XmlChannelFormat {
                type_def: Some(AdmTypeDefinition::Objects),
                blocks: Vec::new(),
            },
        );
        parsed.track_uids.insert(
            "ATU_1".into(),
            XmlTrackUid {
                channel_ref: Some("AC_1".into()),
                pack_ref: Some("AP_1".into()),
                ..Default::default()
            },
        );
    }

    fn make_object_fixture(gain_parent: f64, gain_child: f64) -> ParsedAxml {
        let mut parsed = ParsedAxml::default();
        parsed
            .programmes
            .push(("APR_1".into(), vec!["ACO_1".into()]));
        parsed
            .contents
            .insert("ACO_1".into(), vec!["AO_PARENT".into()]);
        parsed.objects.insert(
            "AO_PARENT".into(),
            XmlAudioObject {
                gain: gain_parent,
                binaural_mode: Some("near".into()),
                object_refs: vec!["AO_CHILD".into()],
                ..Default::default()
            },
        );
        parsed.objects.insert(
            "AO_CHILD".into(),
            XmlAudioObject {
                gain: gain_child,
                uid_refs: vec!["ATU_1".into()],
                pack_refs: vec!["AP_1".into()],
                object_refs: vec!["AO_PARENT".into()],
                ..Default::default()
            },
        );
        insert_object_formats(&mut parsed);
        parsed
    }

    #[test]
    fn resolves_nested_audio_object_references() {
        let parsed = make_object_fixture(0.5, 0.5);
        let chna = [ChnaAudioId {
            track_index: 1,
            uid: "ATU_1".into(),
            track_ref: "AT_00031001_01".into(),
            pack_ref: "AP_1".into(),
        }];
        let mut errors = Vec::new();
        let resolved = resolve_adm_tracks(&parsed, &chna, 1, &mut errors);
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(resolved.len(), 1);
        assert_eq!(resolved[0].object_id.as_deref(), Some("AO_CHILD"));
        assert_eq!(resolved[0].binaural_render_mode.as_deref(), Some("near"));
        match &resolved[0].kind {
            AdmTrackKind::Object { object_gain, .. } => {
                assert!((*object_gain - 0.25).abs() < 1e-9);
            }
            other => panic!("expected Object, got {other:?}"),
        }
    }

    #[test]
    fn rejects_unmapped_wav_channels() {
        let parsed = make_object_fixture(1.0, 1.0);
        let chna = [ChnaAudioId {
            track_index: 1,
            uid: "ATU_1".into(),
            track_ref: "AT_00031001_01".into(),
            pack_ref: "AP_1".into(),
        }];
        let mut errors = Vec::new();
        let _ = resolve_adm_tracks(&parsed, &chna, 2, &mut errors);
        assert!(
            errors.iter().any(|e| e.contains("[2]")),
            "expected error mentioning unmapped channel 2, got {errors:?}"
        );
    }
}
