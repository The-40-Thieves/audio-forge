//! Pure-Rust ITU-R BS.2076 / BS.2051 3D VBAP ADM object & bed reference renderer.

use forge_core::{
    AdmBwfInfo, AdmObjectBlock, AdmProgrammeKind, AdmTrackKind, AudioBuffer, ForgeError, Result,
};

pub use crate::adm_vbap::{ReferenceLoudspeakerConfig, compute_vbap_gains};

const RENDER_BLOCK_STEP_FRAMES: usize = 64;

fn accumulate_constant_gains(src: &[f64], out: &mut [Vec<f64>], gains: &[f64]) {
    for (ch_out, &g) in out.iter_mut().zip(gains) {
        if g.abs() <= 1e-12 {
            continue;
        }
        for (dst, &s) in ch_out.iter_mut().zip(src) {
            *dst += s * g;
        }
    }
}

fn direct_speaker_gains(
    target: ReferenceLoudspeakerConfig,
    az: f64,
    el: f64,
    is_lfe: bool,
) -> Vec<f64> {
    let specs = target.speakers();
    let mut gains = vec![0.0_f64; specs.len()];
    if is_lfe {
        if let Some(lfe_idx) = specs.iter().position(|s| s.is_lfe) {
            gains[lfe_idx] = 1.0;
        }
        return gains;
    }
    if let Some((idx, _)) = specs.iter().enumerate().find(|(_, s)| {
        !s.is_lfe && (s.azimuth_deg - az).abs() <= 2.0 && (s.elevation_deg - el).abs() <= 2.0
    }) {
        gains[idx] = 1.0;
        return gains;
    }
    compute_vbap_gains(target, az, el)
}

#[derive(Clone, Copy, Debug)]
struct ObjectInterpTracker {
    active_block_idx: Option<usize>,
    origin: (f64, f64, f64),
    current: (f64, f64, f64),
}

impl ObjectInterpTracker {
    fn new(first: &AdmObjectBlock, object_gain: f64) -> Self {
        let initial = (
            first.azimuth_deg,
            first.elevation_deg,
            object_gain * first.gain,
        );
        Self {
            active_block_idx: None,
            origin: initial,
            current: initial,
        }
    }
}

fn eval_block_state_at(
    blocks: &[AdmObjectBlock],
    object_gain: f64,
    t_secs: f64,
    tracker: &mut ObjectInterpTracker,
) -> (f64, f64, f64) {
    let found = blocks
        .iter()
        .enumerate()
        .find(|(idx, b)| {
            let end = match b.duration_secs {
                Some(dur) => b.start_secs + dur,
                None => blocks
                    .get(idx + 1)
                    .map_or(f64::INFINITY, |next| next.start_secs),
            };
            t_secs >= b.start_secs && t_secs < end
        })
        .or_else(|| blocks.len().checked_sub(1).map(|idx| (idx, &blocks[idx])));
    let Some((idx, blk)) = found else {
        return tracker.current;
    };
    if tracker.active_block_idx != Some(idx) {
        tracker.origin = tracker.current;
        tracker.active_block_idx = Some(idx);
    }
    let target = (blk.azimuth_deg, blk.elevation_deg, object_gain * blk.gain);
    let state = if blk.jump_position && blk.interpolation_secs.is_none_or(|v| v <= 0.0) {
        target
    } else if let Some(dur) = blk.interpolation_secs.filter(|&d| d > 0.0) {
        let alpha = ((t_secs - blk.start_secs) / dur).clamp(0.0, 1.0);
        (
            tracker.origin.0 + alpha * (target.0 - tracker.origin.0),
            tracker.origin.1 + alpha * (target.1 - tracker.origin.1),
            tracker.origin.2 + alpha * (target.2 - tracker.origin.2),
        )
    } else {
        target
    };
    tracker.current = state;
    state
}

fn render_object_track(
    src: &[f64],
    out: &mut [Vec<f64>],
    target: ReferenceLoudspeakerConfig,
    sr: f64,
    object_gain: f64,
    blocks: &[AdmObjectBlock],
) {
    if blocks.is_empty() {
        let mut gains = compute_vbap_gains(target, 0.0, 0.0);
        for g in &mut gains {
            *g *= object_gain;
        }
        accumulate_constant_gains(src, out, &gains);
        return;
    }
    let mut tracker = ObjectInterpTracker::new(&blocks[0], object_gain);
    let mut start = 0usize;
    while start < src.len() {
        let end = (start + RENDER_BLOCK_STEP_FRAMES).min(src.len());
        let mid_secs = ((start + end) as f64) * 0.5 / sr;
        let (az, el, gain) = eval_block_state_at(blocks, object_gain, mid_secs, &mut tracker);
        let vbap = compute_vbap_gains(target, az, el);
        for (ch_out, &g) in out.iter_mut().zip(&vbap) {
            let scaled = g * gain;
            if scaled.abs() <= 1e-12 {
                continue;
            }
            for (dst, &s) in ch_out[start..end].iter_mut().zip(&src[start..end]) {
                *dst += s * scaled;
            }
        }
        start = end;
    }
}

/// Renders a validated ADM BWF programme (ChannelBedOnly, ObjectOnly, or MixedBedAndObjects)
/// onto a specified ITU-R BS.2051 `target` loudspeaker layout for BS.1770-5 Annex 4 metering.
pub fn render_adm_programme_to_layout(
    buf: &AudioBuffer,
    adm: &AdmBwfInfo,
    target: ReferenceLoudspeakerConfig,
) -> Result<AudioBuffer> {
    if !adm.metadata_errors.is_empty()
        || matches!(
            adm.programme_kind,
            AdmProgrammeKind::MissingAdm | AdmProgrammeKind::UnsupportedOrMalformed
        )
    {
        return Err(ForgeError::InvalidParameter(
            "Cannot render ADM programme with missing or malformed/unsupported metadata"
                .to_string(),
        ));
    }
    let mut out = AudioBuffer::new(target.channel_count(), buf.num_frames(), buf.sample_rate)?;
    let sr = f64::from(buf.sample_rate.max(1));
    for assoc in &adm.track_associations {
        let track_idx = usize::from(assoc.track_index.saturating_sub(1));
        let Some(src) = buf.channels.get(track_idx) else {
            return Err(ForgeError::InvalidParameter(format!(
                "ADM track_index {} out of bounds for {} WAV channels",
                assoc.track_index,
                buf.num_channels()
            )));
        };
        match &assoc.kind {
            AdmTrackKind::DirectSpeaker(pos) => {
                let gains =
                    direct_speaker_gains(target, pos.azimuth_deg, pos.elevation_deg, pos.is_lfe);
                accumulate_constant_gains(src, &mut out.channels, &gains);
            }
            AdmTrackKind::Object {
                object_gain,
                blocks,
            } => {
                render_object_track(src, &mut out.channels, target, sr, *object_gain, blocks);
            }
            AdmTrackKind::Unsupported(td) => {
                return Err(ForgeError::InvalidParameter(format!(
                    "Unsupported ADM track typeDefinition {td:?} on track {}",
                    assoc.track_index
                )));
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolation_length_linearly_interpolates_from_block_origin() {
        let blocks = vec![
            AdmObjectBlock {
                start_secs: 0.0,
                duration_secs: Some(1.0),
                azimuth_deg: -30.0,
                elevation_deg: 0.0,
                distance: 1.0,
                gain: 0.5,
                jump_position: false,
                interpolation_secs: None,
            },
            AdmObjectBlock {
                start_secs: 1.0,
                duration_secs: Some(1.0),
                azimuth_deg: 30.0,
                elevation_deg: 20.0,
                distance: 1.0,
                gain: 1.5,
                jump_position: false,
                interpolation_secs: Some(1.0),
            },
        ];
        let mut tracker = ObjectInterpTracker::new(&blocks[0], 1.0);
        // Step through block 0 and block 1 in multiple 64-frame-sized increments.
        assert_eq!(
            eval_block_state_at(&blocks, 1.0, 0.5, &mut tracker),
            (-30.0, 0.0, 0.5)
        );
        let q1 = eval_block_state_at(&blocks, 1.0, 1.25, &mut tracker);
        assert!((q1.0 - (-15.0)).abs() < 1e-9, "quarter az: {}", q1.0);
        assert!((q1.1 - 5.0).abs() < 1e-9, "quarter el: {}", q1.1);
        assert!((q1.2 - 0.75).abs() < 1e-9, "quarter gain: {}", q1.2);

        let mid = eval_block_state_at(&blocks, 1.0, 1.5, &mut tracker);
        assert!((mid.0 - 0.0).abs() < 1e-9, "midpoint az: {}", mid.0);
        assert!((mid.1 - 10.0).abs() < 1e-9, "midpoint el: {}", mid.1);
        assert!((mid.2 - 1.0).abs() < 1e-9, "midpoint gain: {}", mid.2);

        let end = eval_block_state_at(&blocks, 1.0, 2.0, &mut tracker);
        assert!((end.0 - 30.0).abs() < 1e-9, "end az: {}", end.0);
        assert!((end.1 - 20.0).abs() < 1e-9, "end el: {}", end.1);
        assert!((end.2 - 1.5).abs() < 1e-9, "end gain: {}", end.2);
    }

    #[test]
    fn omitted_block_duration_transitions_to_later_block() {
        let blocks = vec![
            AdmObjectBlock {
                start_secs: 0.0,
                duration_secs: None,
                azimuth_deg: -30.0,
                elevation_deg: 0.0,
                distance: 1.0,
                gain: 0.5,
                jump_position: false,
                interpolation_secs: None,
            },
            AdmObjectBlock {
                start_secs: 1.0,
                duration_secs: Some(1.0),
                azimuth_deg: 30.0,
                elevation_deg: 0.0,
                distance: 1.0,
                gain: 1.5,
                jump_position: false,
                interpolation_secs: None,
            },
        ];
        let mut tracker = ObjectInterpTracker::new(&blocks[0], 1.0);
        assert_eq!(
            eval_block_state_at(&blocks, 1.0, 0.5, &mut tracker),
            (-30.0, 0.0, 0.5)
        );
        assert_eq!(
            eval_block_state_at(&blocks, 1.0, 1.5, &mut tracker),
            (30.0, 0.0, 1.5)
        );
    }
}
