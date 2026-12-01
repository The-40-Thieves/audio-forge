//! # `forge-engine` — Real-Time Object-Oriented Multitrack DAW Engine
//!
//! Samplitude-inspired object-oriented audio architecture built on `forge-core`, `forge-dsp`,
//! and `forge-vocal`:
//! - Every [`AudioObject`] carries non-destructive clip bounds, fade-in/out curves (exact across
//!   splits), 3-band EQ, and its own **per-object FX chain** hosting any native ForgeAudio processor.
//! - Per-track zero-allocation **Volume & Pan Automation Lanes** ([`AutomationLane`]).
//! - Automatic intra-track and inter-track **Plugin Delay Compensation (PDC)**.
//! - Real-time hardware playback & input recording via `cpal` ([`LiveAudioEngine`],
//!   [`LiveRecorder`]) with device/project sample-rate conversion plus bit-exact offline bounce
//!   with automatic FX tail preservation and ITU-R BS.1770-4 loudness & True-Peak auditing.

pub mod audio_io;
pub mod fx;
pub mod midi;
pub mod project;
pub mod renderer;

pub use audio_io::{LiveAudioEngine, LiveRecorder, RecordedTake};
pub use forge_dsp::{BeatGridReport, TempoPoint, analyze_beat_grid, resample_buffer_sinc};
pub use fx::FxProcessor;
pub use midi::{CompiledMidiTrack, MidiClip, MidiNote, PolySynth, SynthPreset};
pub use project::{
    AudioObject, AutomationLane, AutomationPoint, AuxBus, DawProject, DawProjectSummary, FadeCurve,
    FxSlotConfig, MAX_MIDI_CLIPS_PER_TRACK, MAX_MIDI_NOTES_PER_CLIP, MAX_PROJECT_DSP_WEIGHT,
    MAX_PROJECT_ESTIMATED_DSP_BYTES, MAX_PROJECT_FX_SLOTS, MAX_PROJECT_JSON_BYTES,
    MAX_TEMPO_POINTS, MAX_TOTAL_MIDI_NOTES, MAX_UNDO_DEPTH, ObjectEq3, PROJECT_SCHEMA_VERSION,
    TimelineMarker, Track, TrackSend, UndoStack, WaveformPeaks, normalize_project_media_path,
    resolve_project_media_path,
};
pub use renderer::{ClipCache, EngineMeters, ObjectOrientedEngine, resample_buffer_linear};

#[cfg(test)]
mod tests {
    use super::*;
    use forge_core::AudioBuffer;
    use std::f64::consts::PI;
    use std::path::PathBuf;

    fn sine_clip(sr: u32, frames: usize, freq_hz: f64, amp: f64) -> AudioBuffer {
        let ch: Vec<f64> = (0..frames)
            .map(|i| amp * (2.0 * PI * freq_hz * (i as f64) / f64::from(sr)).sin())
            .collect();
        AudioBuffer::from_channels(vec![ch.clone(), ch], sr).expect("valid sine clip")
    }

    #[test]
    fn project_json_round_trip_and_undo_redo_work() {
        let mut proj = DawProject::new("Test Mix", 48_000, 96.0);
        let mut undo = UndoStack::default();
        undo.push(proj.clone());

        let tid = proj.add_track("03 Bass");
        assert_eq!(proj.tracks.len(), 3);
        assert!(proj.tracks.iter().any(|t| t.id == tid));

        let json = proj.to_json().expect("serialize");
        let loaded = DawProject::from_json(&json).expect("deserialize");
        assert_eq!(loaded, proj);

        let undone = undo.undo(proj).expect("undo");
        assert_eq!(undone.tracks.len(), 2);
        let redone = undo.redo(undone).expect("redo");
        assert_eq!(redone.tracks.len(), 3);
    }

    #[test]
    fn object_split_and_fade_curves_are_continuous() {
        let mut obj = AudioObject::new(10, "Vocal", PathBuf::from("vox.wav"), 4800);
        obj.fade_in_samples = 1200;
        obj.fade_out_samples = 1200;
        obj.fade_curve = FadeCurve::EqualPower;

        assert!((obj.fade_gain_at(0) - 0.0).abs() < 1e-6);
        assert!((obj.fade_gain_at(2400) - 1.0).abs() < 1e-6);
        assert!((obj.fade_gain_at(4800) - 0.0).abs() < 1e-6);

        // Split right in the middle of the fade-in (sample 600 < 1200)
        let (left_in, right_in) = obj.split_at(600, 11).expect("split inside fade-in");
        for s in 0..4800_u64 {
            let orig = obj.fade_gain_at(s);
            let piece = if s < 600 {
                left_in.fade_gain_at(s)
            } else {
                right_in.fade_gain_at(s - 600)
            };
            assert!(
                (orig - piece).abs() < 1e-12,
                "fade-in split mismatch at sample {s}: orig={orig}, piece={piece}"
            );
        }

        // Split right in the middle of the fade-out (sample 4200 > 3600)
        let (left_out, right_out) = obj.split_at(4200, 12).expect("split inside fade-out");
        for s in 0..4800_u64 {
            let orig = obj.fade_gain_at(s);
            let piece = if s < 4200 {
                left_out.fade_gain_at(s)
            } else {
                right_out.fade_gain_at(s - 4200)
            };
            assert!(
                (orig - piece).abs() < 1e-12,
                "fade-out split mismatch at sample {s}: orig={orig}, piece={piece}"
            );
        }
    }

    #[test]
    fn object_oriented_engine_pdc_aligns_parallel_tracks_and_applies_per_object_fx() {
        let sr = 48_000_u32;
        let frames = 4096_usize;
        let mut cache = ClipCache::default();
        let clip_path = PathBuf::from("mem://impulse.wav");

        // Impulse at sample 512 so we can verify exact PDC sample alignment across BOTH tracks
        let mut imp = vec![0.0_f64; frames];
        imp[512] = 0.8;
        cache.insert_memory_clip(
            clip_path.clone(),
            AudioBuffer::from_channels(vec![imp.clone(), imp], sr).unwrap(),
        );

        let mut proj = DawProject::new("PDC Test", sr, 120.0);
        proj.master_inserts.clear();

        // Track 0: object with MasterLimiter (lookahead latency ~144 samples)
        let mut obj0 = AudioObject::new(100, "Clip A", clip_path.clone(), frames as u64);
        obj0.fx_chain.push(FxSlotConfig::default_master_limiter());
        proj.tracks[0].objects.push(obj0);

        // Track 1: dry object with 0 latency — PDC must delay Track 1 so both impulses align!
        let mut obj1 = AudioObject::new(101, "Clip B", clip_path, frames as u64);
        obj1.gain_db = -6.0;
        proj.tracks[1].objects.push(obj1);

        // 1. Check dry track alone lands at sample 512 after PDC
        proj.tracks[0].mute = true;
        proj.tracks[1].mute = false;
        let dry_only = ObjectOrientedEngine::bounce_offline(&proj, &cache, frames).unwrap();
        let peak_idx_dry = dry_only.channels[0]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .map(|(i, _)| i)
            .unwrap();
        assert_eq!(
            peak_idx_dry, 512,
            "PDC-compensated dry track impulse should land at exact sample 512"
        );

        // 2. Check FX-processed track alone ALSO lands aligned with sample 512 (within ±1 sample)
        proj.tracks[0].mute = false;
        proj.tracks[1].mute = true;
        let fx_only = ObjectOrientedEngine::bounce_offline(&proj, &cache, frames).unwrap();
        let peak_idx_fx = fx_only.channels[0]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .map(|(i, _)| i)
            .unwrap();
        assert!(
            peak_idx_fx.abs_diff(512) <= 1,
            "FX-processed track impulse should align with sample 512 after PDC, got {peak_idx_fx}"
        );
    }

    #[test]
    fn sample_rate_conversion_preserves_duration_and_pitch() {
        let dir = tempfile::tempdir().unwrap();
        let wav_path = dir.path().join("clip_44k.wav");
        // 1.0 second at 44.1 kHz
        let src = sine_clip(44_100, 44_100, 440.0, 0.5);
        src.save_wav(&wav_path, 24).unwrap();

        let mut cache = ClipCache::default();
        let resampled = cache.load_clip_for_rate(&wav_path, 48_000).unwrap();
        assert_eq!(resampled.sample_rate, 48_000);
        // Should be 1.0 second = 48,000 samples (within ±2 samples)
        assert!(
            resampled.num_frames().abs_diff(48_000) <= 2,
            "expected ~48000 frames, got {}",
            resampled.num_frames()
        );
    }

    #[test]
    fn sync_mix_params_updates_in_place_and_automation_evaluates() {
        let sr = 48_000_u32;
        let mut cache = ClipCache::default();
        let clip_path = PathBuf::from("mem://auto.wav");
        cache.insert_memory_clip(clip_path.clone(), sine_clip(sr, 4096, 440.0, 0.5));

        let mut proj = DawProject::new("Auto Test", sr, 120.0);
        proj.master_inserts.clear();
        proj.tracks[0]
            .objects
            .push(AudioObject::new(10, "Clip", clip_path, 4096));
        proj.tracks[0].volume_auto.enabled = true;
        proj.tracks[0].volume_auto.upsert_point(0, -60.0);
        proj.tracks[0].volume_auto.upsert_point(2048, 0.0);

        let mut engine = ObjectOrientedEngine::compile(&proj, &cache);
        // Changing gain/automation without changing topology must succeed in-place!
        proj.tracks[0].gain_db = -3.0;
        assert!(engine.sync_mix_params(&proj));

        let mut l = vec![0.0_f32; 2048];
        let mut r = vec![0.0_f32; 2048];
        engine.render_block(&mut l, &mut r);
        let early_rms: f32 = l[..128].iter().map(|s| s * s).sum::<f32>() / 128.0;
        let late_rms: f32 = l[1920..].iter().map(|s| s * s).sum::<f32>() / 128.0;
        assert!(
            late_rms > early_rms * 100.0,
            "volume automation should ramp smoothly from -60 dB to 0 dB"
        );
    }

    #[test]
    fn offline_bounce_wav_and_bs1770_audit_succeed_with_reverb_tail() {
        let sr = 48_000_u32;
        let frames = sr as usize; // 1 second
        let mut cache = ClipCache::default();
        let clip_path = PathBuf::from("mem://tone.wav");
        cache.insert_memory_clip(clip_path.clone(), sine_clip(sr, frames, 440.0, 0.35));

        let mut proj = DawProject::new("Bounce Test", sr, 120.0);
        let mut obj = AudioObject::new(200, "Lead Sine", clip_path, frames as u64);
        obj.eq = ObjectEq3 {
            low_db: 0.0,
            mid_db: 2.0,
            high_db: 0.0,
        };
        obj.fx_chain.push(FxSlotConfig::default_space_verb());
        proj.tracks[0].objects.push(obj);

        let dir = tempfile::tempdir().unwrap();
        let out_wav = dir.path().join("master.wav");
        let report = ObjectOrientedEngine::bounce_to_wav(&proj, &cache, &out_wav).unwrap();
        assert!(out_wav.is_file());
        assert!(report.true_peak_dbtp <= -0.9);
        assert!(report.integrated_lufs.is_finite());

        // Verify reverb tail extended the bounced WAV more than 1 second beyond clip end.
        let bounced = AudioBuffer::load(&out_wav).unwrap();
        assert!(
            bounced.num_frames() > frames + (sr as usize),
            "bounce_to_wav should preserve reverb decay tail beyond clip end"
        );
    }

    #[test]
    fn meters_copy_from_no_alloc_preserves_capacity() {
        let mut dst = EngineMeters {
            track_peaks_db: Vec::with_capacity(8),
            ..EngineMeters::default()
        };
        let ptr_before = dst.track_peaks_db.as_ptr();
        let src = EngineMeters {
            master_peak_l_db: -3.2,
            master_peak_r_db: -2.8,
            track_peaks_db: vec![-12.0, -6.5, -18.0],
            total_pdc_samples: 144,
            ..EngineMeters::default()
        };
        dst.copy_from_no_alloc(&src);
        assert_eq!(dst.track_peaks_db.as_ptr(), ptr_before);
        assert_eq!(dst.track_peaks_db, vec![-12.0, -6.5, -18.0]);
        assert_eq!(dst.total_pdc_samples, 144);
    }

    #[test]
    fn aux_bus_parallel_send_routing_and_pdc_work() {
        let sr = 48_000_u32;
        let frames = 4096_usize;
        let mut cache = ClipCache::default();
        let clip_path = PathBuf::from("mem://aux_send.wav");
        cache.insert_memory_clip(clip_path.clone(), sine_clip(sr, frames, 440.0, 0.4));

        let mut proj = DawProject::new("Aux Bus Test", sr, 120.0);
        proj.master_inserts.clear();
        proj.tracks[0]
            .objects
            .push(AudioObject::new(10, "Vocal", clip_path, frames as u64));
        // Mute main track fader via -60 dB and send pre-fader at 0 dB to Aux 1 (Hall Verb)
        proj.tracks[0].gain_db = -60.0;
        let aux_id = proj.aux_buses[0].id;
        proj.tracks[0].sends.push(TrackSend {
            bus_id: aux_id,
            gain_db: 0.0,
            pre_fader: true,
            mute: false,
        });

        let wet = ObjectOrientedEngine::bounce_offline(&proj, &cache, frames).unwrap();
        let wet_energy: f64 = wet.channels[0].iter().map(|s| s * s).sum();
        assert!(
            wet_energy > 1.0,
            "pre-fader send to Aux 1 Hall Verb should produce audible wet energy, got {wet_energy}"
        );
    }

    #[test]
    fn track_auto_crossfade_overlaps_applies_equal_power_xfade() {
        let mut tr = Track::new(1, "Vocal Comp", [56, 189, 248]);
        let mut a = AudioObject::new(10, "Take 1", PathBuf::from("t1.wav"), 4800);
        a.timeline_start_samples = 0;
        let mut b = AudioObject::new(11, "Take 2", PathBuf::from("t2.wav"), 4800);
        b.timeline_start_samples = 3600; // 1200-sample overlap with Take 1
        tr.objects.push(a);
        tr.objects.push(b);

        let pairs = tr.auto_crossfade_overlaps();
        assert_eq!(pairs, 1);
        assert_eq!(tr.objects[0].fade_out_samples, 1200);
        assert_eq!(tr.objects[1].fade_in_samples, 1200);
        assert_eq!(tr.objects[0].fade_curve, FadeCurve::EqualPower);
        assert_eq!(tr.objects[1].fade_curve, FadeCurve::EqualPower);
        assert_eq!(tr.overlap_regions(), vec![(3600, 4800)]);
    }

    fn assert_audible_bounce(
        proj: &DawProject,
        cache: &ClipCache,
        frames: usize,
        min_energy: f64,
        msg: &str,
    ) {
        let out = ObjectOrientedEngine::bounce_offline(proj, cache, frames).unwrap();
        let energy: f64 = out.channels[0].iter().map(|s| s * s).sum();
        assert!(out.channels[0].iter().all(|s| s.is_finite()));
        assert!(energy > min_energy, "{msg}, got {energy}");
    }

    #[test]
    fn elastic_time_stretch_and_pitch_shift_work() {
        let sr = 48_000_u32;
        let frames = 8192_usize;
        let mut cache = ClipCache::default();
        let clip_path = PathBuf::from("mem://elastic.wav");
        cache.insert_memory_clip(clip_path.clone(), sine_clip(sr, frames, 440.0, 0.5));

        let mut proj = DawProject::new("Elastic Test", sr, 120.0);
        proj.master_inserts.clear();
        let mut obj = AudioObject::new(10, "Stretched", clip_path, frames as u64);
        obj.time_stretch = 0.75;
        obj.pitch_semitones = 5.0;
        proj.tracks[0].objects.push(obj);

        assert_audible_bounce(
            &proj,
            &cache,
            frames,
            10.0,
            "elastic stretched+pitched audio should produce clean audible output",
        );
    }

    #[test]
    fn midi_poly_synth_renders_polyphonic_chord() {
        let sr = 48_000_u32;
        let cache = ClipCache::default();
        let mut proj = DawProject::new("MIDI Synth Test", sr, 120.0);
        proj.master_inserts.clear();
        proj.tracks[0].synth_preset = SynthPreset::ElectricPiano;
        let cid = proj.alloc_id();
        proj.tracks[0]
            .midi_clips
            .push(MidiClip::demo_am7_progression(cid, sr, 120.0));

        assert_audible_bounce(
            &proj,
            &cache,
            16_384,
            5.0,
            "MIDI PolySynth chord progression should produce audible stereo energy",
        );
    }

    #[test]
    fn batch_stem_export_writes_per_track_wavs() {
        let sr = 48_000_u32;
        let frames = 4096_usize;
        let mut cache = ClipCache::default();
        let clip_path = PathBuf::from("mem://stem.wav");
        cache.insert_memory_clip(clip_path.clone(), sine_clip(sr, frames, 220.0, 0.35));

        let mut proj = DawProject::new("Stem Export Test", sr, 120.0);
        proj.tracks[0].objects.push(AudioObject::new(
            10,
            "Vox",
            clip_path.clone(),
            frames as u64,
        ));
        let mid_id = proj.alloc_id();
        proj.tracks[1]
            .midi_clips
            .push(MidiClip::demo_am7_progression(mid_id, sr, 120.0));

        let dir = tempfile::tempdir().unwrap();
        let stems = ObjectOrientedEngine::bounce_stems(&proj, &cache, dir.path()).unwrap();
        assert_eq!(stems.len(), 2);
        for s in &stems {
            assert!(s.is_file(), "expected stem WAV at {}", s.display());
        }
    }

    #[test]
    fn edge_case_fixes_stretched_split_opensoothe_pdc_and_duplicate_stems() {
        // 1. Time-stretched split advances source_offset by left_len * time_stretch
        let mut stretched = AudioObject::new(10, "Loop", PathBuf::from("loop.wav"), 4000);
        stretched.time_stretch = 0.5;
        let (_l, r) = stretched.split_at(2000, 11).expect("split");
        assert_eq!(r.source_offset_samples, 1000);

        // 2. Toggling OpenSoothe low_latency forces sync_mix_params to return false (recompute PDC)
        let mut proj = DawProject::new("PDC Mode Test", 48_000, 120.0);
        proj.tracks[0]
            .inserts
            .push(FxSlotConfig::default_open_soothe());
        let cache = ClipCache::default();
        let mut engine = ObjectOrientedEngine::compile(&proj, &cache);
        if let FxSlotConfig::OpenSoothe {
            ref mut low_latency,
            ..
        } = proj.tracks[0].inserts[0]
        {
            *low_latency = !*low_latency;
        }
        assert!(
            !engine.sync_mix_params(&proj),
            "toggling OpenSoothe low_latency must trigger recompile for PDC"
        );

        // 3. Duplicate track names produce distinct indexed stem WAV files
        let mut dup_proj = DawProject::new("Dup Stem Test", 48_000, 120.0);
        dup_proj.tracks[0].name = "Vocal".to_string();
        dup_proj.tracks[1].name = "Vocal".to_string();
        let mut dup_cache = ClipCache::default();
        let p = PathBuf::from("mem://dup.wav");
        dup_cache.insert_memory_clip(p.clone(), sine_clip(48_000, 2048, 330.0, 0.3));
        dup_proj.tracks[0]
            .objects
            .push(AudioObject::new(1, "A", p.clone(), 2048));
        dup_proj.tracks[1]
            .objects
            .push(AudioObject::new(2, "B", p, 2048));
        let dir = tempfile::tempdir().unwrap();
        let stems = ObjectOrientedEngine::bounce_stems(&dup_proj, &dup_cache, dir.path()).unwrap();
        assert_eq!(stems.len(), 2);
        assert_ne!(stems[0], stems[1]);
        assert!(stems[0].is_file() && stems[1].is_file());
    }

    #[test]
    fn adversarial_forgeproj_json_never_panics_and_sanitizes_bounds() {
        for raw in [
            "",
            "{",
            "[]",
            r#"{"schema_version": 999}"#,
            r#"{"name": "MissingSchema", "sample_rate": 0}"#,
        ] {
            assert!(
                DawProject::from_json(raw).is_err(),
                "malformed/unsupported JSON {raw:?} should fail cleanly"
            );
        }

        // Complete project JSON with unsupported schema_version (0 or > PROJECT_SCHEMA_VERSION) must error.
        for bad_ver in [0_u32, 999_u32] {
            let mut bad_schema =
                serde_json::to_value(DawProject::new("BadVer", 48_000, 120.0)).unwrap();
            bad_schema["schema_version"] = serde_json::json!(bad_ver);
            assert!(
                DawProject::from_json(&serde_json::to_string(&bad_schema).unwrap()).is_err(),
                "schema_version {bad_ver} must be rejected"
            );
        }

        // Case 1: out-of-range sample rate, zero BPM, and zero time signature must clamp safely.
        let mut case1 = serde_json::to_value(DawProject::new("BadSR", 48_000, 120.0)).unwrap();
        case1["sample_rate"] = serde_json::json!(0);
        case1["bpm"] = serde_json::json!(0.0);
        case1["time_sig_num"] = serde_json::json!(0);
        case1["time_sig_den"] = serde_json::json!(0);
        let proj1 = DawProject::from_json(&serde_json::to_string(&case1).unwrap())
            .expect("sanitized JSON should load");
        assert!(proj1.sample_rate >= 8_000);
        assert!(proj1.bpm.is_finite() && proj1.bpm >= 30.0);
        assert!(proj1.time_sig_num >= 1);
        assert!(proj1.time_sig_den >= 1);

        // Case 2: negative BPM, extreme master gain, and empty track list must sanitize cleanly.
        let mut case2 = serde_json::to_value(DawProject::new("Inf", 48_000, 120.0)).unwrap();
        case2["bpm"] = serde_json::json!(-999.0);
        case2["master_gain_db"] = serde_json::json!(99999.0);
        case2["tracks"] = serde_json::json!([]);
        let proj2 = DawProject::from_json(&serde_json::to_string(&case2).unwrap())
            .expect("sanitized JSON should load");
        assert!(proj2.bpm.is_finite() && proj2.bpm >= 30.0);
        assert!(proj2.master_gain_db.is_finite() && (-60.0..=12.0).contains(&proj2.master_gain_db));

        // Serialized excessive send level must sanitize without panic.
        let mut p = DawProject::new("RoundTripBounds", 48_000, 120.0);
        let bus_id = p.add_aux_bus("Plate");
        p.tracks[0].sends.push(TrackSend {
            bus_id,
            gain_db: 120.0,
            pre_fader: false,
            mute: false,
        });
        let round_trip = DawProject::from_json(&p.to_json().unwrap()).unwrap();
        assert!(round_trip.tracks[0].sends[0].gain_db <= 12.0);

        // Oversized timeline (> MAX_PROJECT_DURATION_SECS) must return Err.
        let mut huge = DawProject::new("Huge", 48_000, 120.0);
        huge.add_track("Long");
        let mut obj = AudioObject::new(1, "LongClip", PathBuf::from("x.wav"), u64::MAX / 2);
        obj.timeline_start_samples = 48_000 * 100_000;
        huge.tracks[0].objects.push(obj);
        assert!(DawProject::from_json(&huge.to_json().unwrap()).is_err());

        // Oversized JSON payload (> 16 MiB) must fail fast before serde parsing.
        let oversized = format!(r#"{{"name":"{}"}}"#, "a".repeat(17 * 1024 * 1024));
        assert!(DawProject::from_json(&oversized).is_err());
    }

    #[test]
    fn legacy_forgeproj_json_deserializes_with_defaults_and_tempo_map_roundtrips() {
        let mut val = serde_json::to_value(DawProject::new("LegacyCompat", 48_000, 120.0)).unwrap();
        let obj = val.as_object_mut().unwrap();
        obj.remove("tempo_map");
        val["tracks"][0]["inserts"] = serde_json::json!([{
            "OpenSoothe": {
                "bypass": false,
                "sensitivity_db": 3.5,
                "max_depth_db": 9.0,
                "sharpness_bins": 10,
                "low_latency": true,
                "tilt_db_per_oct": 0.0
            }
        }]);
        let mut loaded =
            DawProject::from_json(&serde_json::to_string(&val).unwrap()).expect("legacy json");
        assert!(loaded.tempo_map.is_empty());
        assert!(matches!(
            loaded.tracks[0].inserts[0],
            FxSlotConfig::OpenSoothe {
                stereo_link,
                ultrasonic_lpf_hz,
                hard_mode: false,
                ..
            } if (stereo_link - 1.0).abs() < 1e-6 && ultrasonic_lpf_hz == 0.0
        ));

        loaded.tempo_map = vec![
            TempoPoint {
                time_secs: 0.0,
                bpm: 120.0,
                time_sig_num: 4,
                time_sig_den: 4,
            },
            TempoPoint {
                time_secs: 2.0,
                bpm: 150.0,
                time_sig_num: 4,
                time_sig_den: 4,
            },
        ];
        // At 2.0 s @ 120 BPM => 4.0 beats; +1.2 s @ 150 BPM (+3.0 beats) => 7.0 beats at 3.2 s
        assert!((loaded.secs_to_beat(3.2) - 7.0).abs() < 1e-9);
        assert!((loaded.beat_to_secs(7.0) - 3.2).abs() < 1e-9);
        assert!((loaded.bpm_at_secs(2.5) - 150.0).abs() < 1e-9);
    }

    #[test]
    fn bounce_offline_runs_all_expanded_fx_slots_cleanly() {
        let mut proj = DawProject::new("ParityFx", 48_000, 120.0);
        let mut cache = ClipCache::default();
        let clip_path = PathBuf::from("mem://parity_tone.wav");
        cache.insert_memory_clip(clip_path.clone(), sine_clip(48_000, 4_800, 220.0, 0.35));
        let mut obj = AudioObject::new(1, "Tone", clip_path, 4_800);
        obj.fx_chain = vec![
            FxSlotConfig::OpenSoothe {
                bypass: false,
                sensitivity_db: 3.0,
                max_depth_db: 9.0,
                sharpness_bins: 10,
                low_latency: true,
                tilt_db_per_oct: -0.5,
                ultrasonic_lpf_hz: 16_500.0,
                mid_side_balance: 0.25,
                stereo_link: 0.75,
                hard_mode: true,
            },
            FxSlotConfig::default_open_spacer(),
            FxSlotConfig::default_phase_match_eq(),
            FxSlotConfig::default_neural_preamp(),
            FxSlotConfig::default_drum_trigger(),
        ];
        proj.tracks[0].objects.push(obj);
        let bounced = ObjectOrientedEngine::bounce_offline(&proj, &cache, 4_800).expect("bounce");
        assert_eq!(bounced.num_frames(), 4_800);
        assert!(bounced.channels.iter().flatten().all(|s| s.is_finite()));
    }

    #[test]
    fn open_spacer_bypasses_when_unconnected_and_ducks_from_sidechain_track() {
        let frames = 16_000;
        let mut cache = ClipCache::default();
        let clip_target = PathBuf::from("mem://spacer_target.wav");
        let clip_sc = PathBuf::from("mem://spacer_sc.wav");
        cache.insert_memory_clip(clip_target.clone(), sine_clip(48_000, frames, 1_000.0, 0.5));
        cache.insert_memory_clip(clip_sc.clone(), sine_clip(48_000, frames, 1_000.0, 0.6));

        // 1. Isolated target with unconnected OpenSpacer (sidechain_track_id: None) -> full bypass
        let mut isolated = DawProject::new("SpacerBypass", 48_000, 120.0);
        isolated.tracks[0].objects.push(AudioObject::new(
            10,
            "Bed",
            clip_target.clone(),
            frames as u64,
        ));
        let dry = ObjectOrientedEngine::bounce_offline(&isolated, &cache, frames).expect("dry");
        isolated.tracks[0]
            .inserts
            .push(FxSlotConfig::default_open_spacer());
        let bypassed =
            ObjectOrientedEngine::bounce_offline(&isolated, &cache, frames).expect("bypassed");
        let max_diff = dry.channels[0]
            .iter()
            .zip(&bypassed.channels[0])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff < 1e-6,
            "unconnected OpenSpacer attenuated isolated target: max_diff={max_diff}"
        );

        // 2. Routed sidechain track ducks target when unmuted and stays clean when sidechain muted
        let mut routed = DawProject::new("SpacerRouted", 48_000, 120.0);
        let sc_track_id = routed.tracks[1].id;
        routed.tracks[0]
            .objects
            .push(AudioObject::new(11, "Bed", clip_target, frames as u64));
        routed.tracks[0].inserts.push(FxSlotConfig::OpenSpacer {
            bypass: false,
            amount: 1.0,
            max_cut_db: 18.0,
            low_hz: 200.0,
            high_hz: 8_000.0,
            mid_side_balance: 0.0,
            delta_listen: false,
            sidechain_track_id: Some(sc_track_id),
        });
        routed.tracks[1]
            .objects
            .push(AudioObject::new(12, "Key", clip_sc, frames as u64));
        routed.tracks[1].gain_db = -60.0; // silence key track's mix bleed while keeping pre-insert sidechain hot

        routed.tracks[1].mute = true;
        let sc_muted =
            ObjectOrientedEngine::bounce_offline(&routed, &cache, frames).expect("sc muted");
        routed.tracks[1].mute = false;
        let sc_active =
            ObjectOrientedEngine::bounce_offline(&routed, &cache, frames).expect("sc active");

        let rms = |buf: &forge_core::AudioBuffer| -> f64 {
            let tail = &buf.channels[0][frames / 2..];
            (tail.iter().map(|s| s * s).sum::<f64>() / (tail.len() as f64)).sqrt()
        };
        let rms_muted = rms(&sc_muted);
        let rms_active = rms(&sc_active);
        assert!(
            rms_active < rms_muted * 0.85,
            "expected routed OpenSpacer sidechain to duck target: rms_muted={rms_muted}, rms_active={rms_active}"
        );
    }

    #[test]
    fn open_spacer_pdc_matches_missing_self_and_aux_master_sidechains() {
        let frames = 16_000;
        let mut cache = ClipCache::default();
        let clip_target = PathBuf::from("mem://spacer_edge_target.wav");
        let clip_sc = PathBuf::from("mem://spacer_edge_sc.wav");
        cache.insert_memory_clip(clip_target.clone(), sine_clip(48_000, frames, 1_000.0, 0.5));
        cache.insert_memory_clip(clip_sc.clone(), sine_clip(48_000, frames, 1_000.0, 0.6));

        // 1. Missing or self sidechain ID reports 0 PDC and passes audio bit-identically
        let mut base = DawProject::new("SpacerMissingSelf", 48_000, 120.0);
        base.master_inserts.clear();
        base.aux_buses.clear();
        base.tracks[0].objects.push(AudioObject::new(
            10,
            "Bed",
            clip_target.clone(),
            frames as u64,
        ));
        let dry = ObjectOrientedEngine::bounce_offline(&base, &cache, frames).expect("dry");

        let mut missing_proj = base.clone();
        missing_proj.tracks[0]
            .inserts
            .push(FxSlotConfig::OpenSpacer {
                bypass: false,
                amount: 1.0,
                max_cut_db: 18.0,
                low_hz: 200.0,
                high_hz: 8_000.0,
                mid_side_balance: 0.0,
                delta_listen: false,
                sidechain_track_id: Some(999_999),
            });
        let mut engine = ObjectOrientedEngine::compile(&missing_proj, &cache);
        assert_eq!(engine.total_pdc_samples(), 0);
        let missing_buf =
            ObjectOrientedEngine::bounce_offline(&missing_proj, &cache, frames).expect("missing");
        let max_diff_missing = dry.channels[0]
            .iter()
            .zip(&missing_buf.channels[0])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_diff_missing < 1e-6);

        let mut self_proj = missing_proj.clone();
        self_proj.tracks[0].inserts[0] = FxSlotConfig::OpenSpacer {
            bypass: false,
            amount: 1.0,
            max_cut_db: 18.0,
            low_hz: 200.0,
            high_hz: 8_000.0,
            mid_side_balance: 0.0,
            delta_listen: false,
            sidechain_track_id: Some(self_proj.tracks[0].id),
        };
        assert_eq!(
            ObjectOrientedEngine::compile(&self_proj, &cache).total_pdc_samples(),
            0
        );
        let self_buf =
            ObjectOrientedEngine::bounce_offline(&self_proj, &cache, frames).expect("self");
        let max_diff_self = dry.channels[0]
            .iter()
            .zip(&self_buf.channels[0])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_diff_self < 1e-6);

        // Switching missing sidechain ID -> valid non-self track ID invalidates topology
        let mut valid_proj = missing_proj.clone();
        let sc_track_id = valid_proj.tracks[1].id;
        valid_proj.tracks[0].inserts[0] = FxSlotConfig::OpenSpacer {
            bypass: false,
            amount: 1.0,
            max_cut_db: 18.0,
            low_hz: 200.0,
            high_hz: 8_000.0,
            mid_side_balance: 0.0,
            delta_listen: false,
            sidechain_track_id: Some(sc_track_id),
        };
        assert!(!ObjectOrientedEngine::topology_compatible(
            &missing_proj,
            &valid_proj
        ));
        assert!(!engine.sync_mix_params(&valid_proj));
        assert_eq!(
            ObjectOrientedEngine::compile(&valid_proj, &cache).total_pdc_samples(),
            2048
        );

        let rms = |buf: &forge_core::AudioBuffer| -> f64 {
            let tail = &buf.channels[0][frames / 2..];
            (tail.iter().map(|s| s * s).sum::<f64>() / (tail.len() as f64)).sqrt()
        };

        // 2. Aux-bus OpenSpacer resolves external track sidechain and aligns PDC
        let mut aux_proj = DawProject::new("AuxSpacer", 48_000, 120.0);
        aux_proj.master_inserts.clear();
        aux_proj.aux_buses.clear();
        let aux_sc_id = aux_proj.tracks[1].id;
        let bus_id = aux_proj.add_aux_bus("SpacerReturn");
        aux_proj.tracks[0].objects.push(AudioObject::new(
            11,
            "Bed",
            clip_target.clone(),
            frames as u64,
        ));
        aux_proj.tracks[0].gain_db = -60.0;
        aux_proj.tracks[0].sends.push(TrackSend {
            bus_id,
            gain_db: 0.0,
            pre_fader: true,
            mute: false,
        });
        aux_proj.aux_buses[0]
            .inserts
            .push(FxSlotConfig::OpenSpacer {
                bypass: false,
                amount: 1.0,
                max_cut_db: 18.0,
                low_hz: 200.0,
                high_hz: 8_000.0,
                mid_side_balance: 0.0,
                delta_listen: false,
                sidechain_track_id: Some(aux_sc_id),
            });
        aux_proj.tracks[1].objects.push(AudioObject::new(
            12,
            "Key",
            clip_sc.clone(),
            frames as u64,
        ));
        aux_proj.tracks[1].gain_db = -60.0;
        assert_eq!(
            ObjectOrientedEngine::compile(&aux_proj, &cache).total_pdc_samples(),
            2048
        );
        aux_proj.tracks[1].mute = true;
        let aux_muted =
            ObjectOrientedEngine::bounce_offline(&aux_proj, &cache, frames).expect("aux muted");
        aux_proj.tracks[1].mute = false;
        let aux_active =
            ObjectOrientedEngine::bounce_offline(&aux_proj, &cache, frames).expect("aux active");
        assert!(
            rms(&aux_active) < rms(&aux_muted) * 0.85,
            "expected aux OpenSpacer sidechain ducking: muted={}, active={}",
            rms(&aux_muted),
            rms(&aux_active)
        );

        // 3. Master-bus OpenSpacer resolves external track sidechain and aligns PDC
        let mut master_proj = DawProject::new("MasterSpacer", 48_000, 120.0);
        master_proj.master_inserts.clear();
        master_proj.aux_buses.clear();
        let master_sc_id = master_proj.tracks[1].id;
        master_proj.tracks[0]
            .objects
            .push(AudioObject::new(13, "Bed", clip_target, frames as u64));
        master_proj.master_inserts.push(FxSlotConfig::OpenSpacer {
            bypass: false,
            amount: 1.0,
            max_cut_db: 18.0,
            low_hz: 200.0,
            high_hz: 8_000.0,
            mid_side_balance: 0.0,
            delta_listen: false,
            sidechain_track_id: Some(master_sc_id),
        });
        master_proj.tracks[1]
            .objects
            .push(AudioObject::new(14, "Key", clip_sc, frames as u64));
        master_proj.tracks[1].gain_db = -60.0;
        assert_eq!(
            ObjectOrientedEngine::compile(&master_proj, &cache).total_pdc_samples(),
            2048
        );
        master_proj.tracks[1].mute = true;
        let m_muted =
            ObjectOrientedEngine::bounce_offline(&master_proj, &cache, frames).expect("m muted");
        master_proj.tracks[1].mute = false;
        let m_active =
            ObjectOrientedEngine::bounce_offline(&master_proj, &cache, frames).expect("m active");
        assert!(
            rms(&m_active) < rms(&m_muted) * 0.85,
            "expected master OpenSpacer sidechain ducking: muted={}, active={}",
            rms(&m_muted),
            rms(&m_active)
        );
    }

    #[test]
    fn open_spacer_aux_and_master_sidechain_keys_align_with_track_and_aux_pdc() {
        let frames = 30_000_usize;
        let mut cache = ClipCache::default();
        let bed_path = PathBuf::from("mem://sc_pdc_bed.wav");
        let key_path = PathBuf::from("mem://sc_pdc_key.wav");

        cache.insert_memory_clip(bed_path.clone(), sine_clip(48_000, frames, 1_000.0, 0.5));

        let mut key_ch = vec![0.0_f64; frames];
        for (i, sample) in key_ch.iter_mut().enumerate().skip(16_000) {
            *sample = 0.7 * (2.0 * PI * 1_000.0 * (i as f64) / 48_000.0).sin();
        }
        cache.insert_memory_clip(
            key_path.clone(),
            AudioBuffer::from_channels(vec![key_ch.clone(), key_ch], 48_000).expect("key clip"),
        );

        let zero_depth_soothe = FxSlotConfig::OpenSoothe {
            bypass: false,
            sensitivity_db: 0.0,
            max_depth_db: 0.0,
            sharpness_bins: 10,
            low_latency: false,
            tilt_db_per_oct: 0.0,
            ultrasonic_lpf_hz: 0.0,
            mid_side_balance: 0.0,
            stereo_link: 1.0,
            hard_mode: false,
        };

        let window_rms = |buf: &forge_core::AudioBuffer, start: usize, end: usize| -> f64 {
            let slice = &buf.channels[0][start..end];
            (slice.iter().map(|s| s * s).sum::<f64>() / (slice.len() as f64)).sqrt()
        };

        // 1. Aux-bus OpenSpacer aligns with 4096-sample track PDC (two OpenSoothe inserts on Bed)
        let mut aux_proj = DawProject::new("AuxScPdcAlign", 48_000, 120.0);
        aux_proj.master_inserts.clear();
        aux_proj.aux_buses.clear();
        let sc_track_id = aux_proj.tracks[1].id;
        let bus_id = aux_proj.add_aux_bus("SpacerReturn");
        aux_proj.tracks[0].objects.push(AudioObject::new(
            20,
            "Bed",
            bed_path.clone(),
            frames as u64,
        ));
        aux_proj.tracks[0].inserts.push(zero_depth_soothe.clone());
        aux_proj.tracks[0].inserts.push(zero_depth_soothe.clone());
        aux_proj.tracks[0].gain_db = -60.0;
        aux_proj.tracks[0].sends.push(TrackSend {
            bus_id,
            gain_db: 0.0,
            pre_fader: true,
            mute: false,
        });
        aux_proj.aux_buses[0]
            .inserts
            .push(FxSlotConfig::OpenSpacer {
                bypass: false,
                amount: 1.0,
                max_cut_db: 18.0,
                low_hz: 200.0,
                high_hz: 8_000.0,
                mid_side_balance: 0.0,
                delta_listen: false,
                sidechain_track_id: Some(sc_track_id),
            });
        aux_proj.tracks[1].objects.push(AudioObject::new(
            21,
            "Key",
            key_path.clone(),
            frames as u64,
        ));
        aux_proj.tracks[1].gain_db = -60.0;

        aux_proj.tracks[1].mute = true;
        let aux_muted =
            ObjectOrientedEngine::bounce_offline(&aux_proj, &cache, frames).expect("aux muted");
        aux_proj.tracks[1].mute = false;
        let aux_active =
            ObjectOrientedEngine::bounce_offline(&aux_proj, &cache, frames).expect("aux active");

        let aux_pre_muted = window_rms(&aux_muted, 12_500, 13_800);
        let aux_pre_active = window_rms(&aux_active, 12_500, 13_800);
        assert!(
            aux_pre_active >= aux_pre_muted * 0.98,
            "aux OpenSpacer ducked prematurely before burst: pre_muted={aux_pre_muted}, pre_active={aux_pre_active}"
        );
        let aux_post_muted = window_rms(&aux_muted, 20_000, 26_000);
        let aux_post_active = window_rms(&aux_active, 20_000, 26_000);
        assert!(
            aux_post_active < aux_post_muted * 0.85,
            "expected aux OpenSpacer ducking after burst: post_muted={aux_post_muted}, post_active={aux_post_active}"
        );

        // 2. Master-bus OpenSpacer aligns with max_track_latency (2048) + max_aux_latency (2048)
        let mut master_proj = DawProject::new("MasterScPdcAlign", 48_000, 120.0);
        master_proj.master_inserts.clear();
        master_proj.aux_buses.clear();
        let master_sc_id = master_proj.tracks[1].id;
        let master_bus_id = master_proj.add_aux_bus("AuxPdc");
        master_proj.aux_buses[0]
            .inserts
            .push(zero_depth_soothe.clone());
        master_proj.tracks[0]
            .objects
            .push(AudioObject::new(22, "Bed", bed_path, frames as u64));
        master_proj.tracks[0].inserts.push(zero_depth_soothe);
        master_proj.tracks[0].sends.push(TrackSend {
            bus_id: master_bus_id,
            gain_db: -60.0,
            pre_fader: false,
            mute: false,
        });
        master_proj.master_inserts.push(FxSlotConfig::OpenSpacer {
            bypass: false,
            amount: 1.0,
            max_cut_db: 18.0,
            low_hz: 200.0,
            high_hz: 8_000.0,
            mid_side_balance: 0.0,
            delta_listen: false,
            sidechain_track_id: Some(master_sc_id),
        });
        master_proj.tracks[1]
            .objects
            .push(AudioObject::new(23, "Key", key_path, frames as u64));
        master_proj.tracks[1].gain_db = -60.0;
        assert_eq!(
            ObjectOrientedEngine::compile(&master_proj, &cache).total_pdc_samples(),
            6_144
        );

        master_proj.tracks[1].mute = true;
        let m_muted =
            ObjectOrientedEngine::bounce_offline(&master_proj, &cache, frames).expect("m muted");
        master_proj.tracks[1].mute = false;
        let m_active =
            ObjectOrientedEngine::bounce_offline(&master_proj, &cache, frames).expect("m active");

        let m_pre_muted = window_rms(&m_muted, 12_500, 13_800);
        let m_pre_active = window_rms(&m_active, 12_500, 13_800);
        assert!(
            m_pre_active >= m_pre_muted * 0.98,
            "master OpenSpacer ducked prematurely before burst: pre_muted={m_pre_muted}, pre_active={m_pre_active}"
        );
        let m_post_muted = window_rms(&m_muted, 20_000, 26_000);
        let m_post_active = window_rms(&m_active, 20_000, 26_000);
        assert!(
            m_post_active < m_post_muted * 0.85,
            "expected master OpenSpacer ducking after burst: post_muted={m_post_muted}, post_active={m_post_active}"
        );
    }

    #[test]
    fn drum_trigger_fx_reinforces_transients_above_threshold() {
        let sr = 48_000_u32;
        let frames = 4096_usize;
        let mut cache = ClipCache::default();
        let clip_path = PathBuf::from("mem://kick_transient.wav");
        let mut sig = vec![0.0_f64; frames];
        for (i, s) in sig.iter_mut().enumerate().take(600).skip(512) {
            *s = 0.9 * (2.0 * PI * 75.0 * (i as f64) / f64::from(sr)).sin();
        }
        cache.insert_memory_clip(
            clip_path.clone(),
            AudioBuffer::from_channels(vec![sig.clone(), sig], sr).unwrap(),
        );

        let mut dry_proj = DawProject::new("DrumDry", sr, 120.0);
        dry_proj.master_inserts.clear();
        dry_proj.tracks[0]
            .objects
            .push(AudioObject::new(10, "Kick", clip_path, frames as u64));
        let dry = ObjectOrientedEngine::bounce_offline(&dry_proj, &cache, frames).unwrap();

        let mut wet_proj = dry_proj.clone();
        wet_proj.tracks[0].inserts.push(FxSlotConfig::DrumTrigger {
            bypass: false,
            threshold_db: -18.0,
            mix: 0.75,
        });
        let wet = ObjectOrientedEngine::bounce_offline(&wet_proj, &cache, frames).unwrap();

        let diff_energy: f64 = wet.channels[0]
            .iter()
            .zip(&dry.channels[0])
            .map(|(w, d)| (w - d).powi(2))
            .sum();
        assert!(
            diff_energy > 0.5,
            "DrumTrigger FX should synthesize percussive punch energy, got diff_energy={diff_energy}"
        );
    }

    fn open_soothe_passthrough_slot() -> FxSlotConfig {
        FxSlotConfig::OpenSoothe {
            bypass: false,
            sensitivity_db: 0.0,
            max_depth_db: 0.0,
            sharpness_bins: 10,
            low_latency: false,
            tilt_db_per_oct: 0.0,
            ultrasonic_lpf_hz: 0.0,
            mid_side_balance: 0.0,
            stereo_link: 1.0,
            hard_mode: false,
        }
    }

    fn build_track_insert_sidechain_project(
        cache: &mut ClipCache,
        frames: usize,
        key_muted: bool,
    ) -> DawProject {
        let (bed_path, key_path) = (
            PathBuf::from("mem://tr_sc_bed.wav"),
            PathBuf::from("mem://tr_sc_key.wav"),
        );
        cache.insert_memory_clip(bed_path.clone(), sine_clip(48_000, frames, 1_000.0, 0.5));
        let mut key_ch = vec![0.0_f64; frames];
        for (i, s) in key_ch.iter_mut().enumerate().skip(16_000) {
            *s = 0.7 * (2.0 * PI * 1_000.0 * (i as f64) / 48_000.0).sin();
        }
        cache.insert_memory_clip(
            key_path.clone(),
            AudioBuffer::from_channels(vec![key_ch.clone(), key_ch], 48_000).unwrap(),
        );
        let mut proj = DawProject::new("TrackInsertScAlign", 48_000, 120.0);
        proj.master_inserts.clear();
        proj.aux_buses.clear();
        let sc_id = proj.tracks[1].id;
        proj.tracks[0]
            .objects
            .push(AudioObject::new(10, "Bed", bed_path, frames as u64));
        proj.tracks[0].inserts.push(open_soothe_passthrough_slot());
        proj.tracks[0].inserts.push(FxSlotConfig::OpenSpacer {
            bypass: false,
            amount: 1.0,
            max_cut_db: 18.0,
            low_hz: 200.0,
            high_hz: 8_000.0,
            mid_side_balance: 0.0,
            delta_listen: false,
            sidechain_track_id: Some(sc_id),
        });
        proj.tracks[1]
            .objects
            .push(AudioObject::new(11, "Key", key_path, frames as u64));
        proj.tracks[1].gain_db = -60.0;
        proj.tracks[1].mute = key_muted;
        proj
    }

    #[test]
    fn open_spacer_track_insert_sidechain_pdc_aligned() {
        let frames = 28_000_usize;
        let mut cache = ClipCache::default();
        let mut proj = build_track_insert_sidechain_project(&mut cache, frames, true);
        let muted = ObjectOrientedEngine::bounce_offline(&proj, &cache, frames).unwrap();
        proj.tracks[1].mute = false;
        let active = ObjectOrientedEngine::bounce_offline(&proj, &cache, frames).unwrap();
        let rms = |buf: &AudioBuffer, a: usize, b: usize| -> f64 {
            let sl = &buf.channels[0][a..b];
            (sl.iter().map(|v| v * v).sum::<f64>() / (sl.len() as f64)).sqrt()
        };
        assert!(rms(&active, 13_000, 15_000) >= rms(&muted, 13_000, 15_000) * 0.98);
        assert!(rms(&active, 20_000, 26_000) < rms(&muted, 20_000, 26_000) * 0.85);
    }

    #[test]
    fn polysynth_adsr_and_musical_bpm_rescale() {
        let sr = 48_000_u32;
        let mut proj = DawProject::new("MusicalMidi", sr, 120.0);
        let id = proj.alloc_id();
        proj.tracks[0]
            .midi_clips
            .push(MidiClip::demo_am7_progression(id, sr, 120.0));
        let len_120 = proj.tracks[0].midi_clips[0].length_samples;
        assert_eq!(len_120, 384_000);
        proj.bpm = 60.0;
        proj.rescale_musical_midi_clips();
        assert_eq!(proj.tracks[0].midi_clips[0].length_samples, 768_000);

        let mut synth = PolySynth::new(f64::from(sr));
        let clips = &proj.tracks[0].midi_clips;
        let mut out = Vec::with_capacity(4096);
        for s in 0..4096_u64 {
            out.push(synth.render_sample(clips, SynthPreset::PluckLead, s).0);
        }
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(out.iter().any(|v| v.abs() > 0.01));
    }

    #[test]
    fn object_and_aux_mute_smoothing_no_click() {
        let sr = 48_000_u32;
        let frames = 2048_usize;
        let mut cache = ClipCache::default();
        let clip_path = PathBuf::from("mem://dc_smooth.wav");
        let dc = vec![0.5_f64; frames];
        cache.insert_memory_clip(
            clip_path.clone(),
            AudioBuffer::from_channels(vec![dc.clone(), dc], sr).unwrap(),
        );
        let mut proj = DawProject::new("MuteSmooth", sr, 120.0);
        proj.master_inserts.clear();
        proj.tracks[0]
            .objects
            .push(AudioObject::new(10, "Tone", clip_path, frames as u64));
        let mut engine = ObjectOrientedEngine::compile(&proj, &cache);

        let mut l = vec![0.0_f32; 512];
        let mut r = vec![0.0_f32; 512];
        engine.render_block(&mut l, &mut r);
        let last_unmuted = l[511];

        proj.tracks[0].objects[0].mute = true;
        assert!(engine.sync_mix_params(&proj));
        engine.render_block(&mut l, &mut r);
        // Smoothed mute must avoid an instant jump to 0 on sample 0 of the new block.
        assert!(
            (l[0] - last_unmuted).abs() < 0.05 && l[511].abs() < last_unmuted.abs() * 0.5,
            "expected smooth mute ramp: last={last_unmuted}, first_after={}, tail={}",
            l[0],
            l[511]
        );
    }

    #[test]
    fn loop_boundary_crossfade_avoids_discontinuity_click() {
        let sr = 48_000_u32;
        let frames = 1024_usize;
        let mut cache = ClipCache::default();
        let clip_path = PathBuf::from("mem://loop_dc.wav");
        let dc = vec![0.8_f64; frames];
        cache.insert_memory_clip(
            clip_path.clone(),
            AudioBuffer::from_channels(vec![dc.clone(), dc], sr).unwrap(),
        );
        let mut proj = DawProject::new("LoopFade", sr, 120.0);
        proj.master_inserts.clear();
        proj.loop_enabled = true;
        proj.loop_start_samples = 0;
        proj.loop_end_samples = 512;
        proj.tracks[0]
            .objects
            .push(AudioObject::new(10, "DC", clip_path, frames as u64));
        let mut engine = ObjectOrientedEngine::compile(&proj, &cache);

        let mut l = vec![0.0_f32; 700];
        let mut r = vec![0.0_f32; 700];
        engine.render_block(&mut l, &mut r);

        let max_delta = l[440..585]
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_delta < 0.05,
            "loop wrap discontinuity click detected: max_delta={max_delta}, around wrap={:?}",
            &l[509..516]
        );
    }

    fn test_note(
        id: u64,
        start_samples: u64,
        length_samples: u64,
        pitch: u8,
        vel: f32,
    ) -> MidiNote {
        MidiNote {
            id,
            start_samples,
            length_samples,
            start_beats: None,
            length_beats: None,
            pitch,
            velocity: vel,
        }
    }

    #[test]
    fn project_rejects_excessive_midi_and_dsp_budgets() {
        let mut midi_proj = DawProject::new("TooManyNotes", 48_000, 120.0);
        let mut clip = MidiClip::new(10, "Dense", 480_000);
        clip.notes = (0..(MAX_MIDI_NOTES_PER_CLIP as u64 + 1))
            .map(|idx| test_note(idx + 1, idx, 64, 60, 0.8))
            .collect();
        midi_proj.tracks[0].midi_clips.push(clip);
        assert!(DawProject::from_json(&serde_json::to_string(&midi_proj).unwrap()).is_err());

        let mut total_midi_proj = DawProject::new("TooManyTotalNotes", 48_000, 120.0);
        let clips_needed = (MAX_TOTAL_MIDI_NOTES / 4_096) + 1;
        for c in 0..clips_needed {
            let mut blk = MidiClip::new((c + 1) as u64, "Block", 480_000);
            blk.notes = (0..4_096_u64)
                .map(|n| test_note((c as u64) * 10_000 + n + 1, n, 64, 64, 0.7))
                .collect();
            total_midi_proj.tracks[0].midi_clips.push(blk);
        }
        assert!(DawProject::from_json(&serde_json::to_string(&total_midi_proj).unwrap()).is_err());

        let mut dsp_proj = DawProject::new("HeavyDsp", 48_000, 120.0);
        dsp_proj.master_inserts.clear();
        for tr_idx in 0..6 {
            if tr_idx > 0 {
                let id = (tr_idx + 1) as u64;
                dsp_proj
                    .tracks
                    .push(Track::new(id, format!("Heavy {id}"), [80, 140, 220]));
            }
            for _ in 0..24 {
                dsp_proj.tracks[tr_idx]
                    .inserts
                    .push(FxSlotConfig::default_open_soothe());
            }
        }
        assert!(DawProject::from_json(&serde_json::to_string(&dsp_proj).unwrap()).is_err());
    }

    #[test]
    fn compiled_midi_track_matches_linear_synth_on_playback_and_seeks() {
        let sr = 48_000_u32;
        let mut clip1 = MidiClip::new(1, "LeadA", 600);
        clip1.timeline_start_samples = 20;
        clip1.notes = vec![
            test_note(1, 0, 180, 60, 0.85),
            test_note(2, 120, 240, 67, 0.65),
        ];
        let mut clip2 = MidiClip::new(2, "LeadB", 300);
        clip2.timeline_start_samples = 450;
        clip2.notes = vec![test_note(3, 20, 500, 72, 0.9)];
        let clips = vec![clip1, clip2];
        let compiled = CompiledMidiTrack::compile(&clips);

        let mut linear_synth = PolySynth::new(f64::from(sr));
        let mut compiled_synth = PolySynth::new(f64::from(sr));
        let mut timeline: Vec<u64> = (0..520).collect();
        timeline.extend(150..320);
        timeline.extend(700..820);

        for &pos in &timeline {
            let expected = linear_synth.render_sample(&clips, SynthPreset::PluckLead, pos);
            let actual =
                compiled_synth.render_sample_compiled(&compiled, SynthPreset::PluckLead, pos);
            assert!(
                (expected.0 - actual.0).abs() < 1e-6 && (expected.1 - actual.1).abs() < 1e-6,
                "mismatch at pos={pos}: expected={expected:?}, actual={actual:?}"
            );
        }
    }

    #[test]
    fn compiled_midi_seek_preserves_dense_chord_voice_order() {
        let mut clip = MidiClip::new(1, "DenseChord", 400);
        clip.timeline_start_samples = 100;
        clip.notes = (0_u64..17)
            .map(|i| test_note(i + 1, 0, 200, (48 + i) as u8, 0.8))
            .collect();
        let clips = vec![clip];
        let compiled = CompiledMidiTrack::compile(&clips);

        let mut seq = PolySynth::new(48_000.0);
        let mut jump = PolySynth::new(48_000.0);
        for pos in 98..120 {
            let s = seq.render_sample_compiled(&compiled, SynthPreset::PluckLead, pos);
            if pos >= 100 {
                let j = jump.render_sample_compiled(&compiled, SynthPreset::PluckLead, pos);
                assert!(
                    (s.0 - j.0).abs() < 1e-6 && (s.1 - j.1).abs() < 1e-6,
                    "dense chord divergence at pos={pos}: seq={s:?}, jump={j:?}"
                );
            }
        }
    }

    #[test]
    fn compute_total_pdc_samples_matches_compiled_engine() {
        let sr = 48_000_u32;
        let cache = ClipCache::default();
        let mut proj = DawProject::new("PdcParity", sr, 120.0);
        proj.tracks
            .push(Track::new(2, "SidechainSource", [100, 180, 220]));
        let mut high_lat_soothe = FxSlotConfig::default_open_soothe();
        if let FxSlotConfig::OpenSoothe { low_latency, .. } = &mut high_lat_soothe {
            *low_latency = false;
        }
        proj.tracks[0].inserts.push(high_lat_soothe);
        proj.tracks[0]
            .inserts
            .push(FxSlotConfig::default_vocal_tune());
        let mut spacer = FxSlotConfig::default_open_spacer();
        if let FxSlotConfig::OpenSpacer {
            sidechain_track_id, ..
        } = &mut spacer
        {
            *sidechain_track_id = Some(1);
        }
        proj.tracks[1].inserts.push(spacer);
        proj.aux_buses[0]
            .inserts
            .push(FxSlotConfig::default_open_soothe());

        let engine = ObjectOrientedEngine::compile(&proj, &cache);
        assert_eq!(proj.compute_total_pdc_samples(), engine.total_pdc_samples());
    }
}
