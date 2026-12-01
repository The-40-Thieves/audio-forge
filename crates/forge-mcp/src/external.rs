//! Steps that invoke external code taking path names: FFmpeg (ISRC tagging) and the
//! stem-separation worker.
//!
//! To close the TOCTOU window (THE-1600 / THE-1869), neither external tool is ever pointed
//! directly at a path inside `FORGE_MCP_ROOT`. Instead, `forge-mcp`:
//! 1. Opens every client input file through the `cap-std` sandbox root handle and copies it
//!    into a private process-owned temporary directory (`tempfile::tempdir()`).
//! 2. Runs FFmpeg or the stem worker exclusively inside that private staging directory.
//! 3. Copies every produced artifact back into `FORGE_MCP_ROOT` through `cap-std`-anchored
//!    `sandbox.create_file` handles, refusing any swapped symlink at write time.

use crate::sandbox::PathSandbox;
use forge_core::{AudioBuffer, ForgeError, StemBundle};
use forge_dsp::BeatGridReport;
use forge_reaper::{ReleaseMetadata, write_distrokid_metadata};
use forge_worker::{
    DrumHit, F0TrackFrame, F0TrackResult, MidiTranscribeResult, NeuralDenoiseResult,
    NeuralRestoreResult, QualityEvalResult, SeparationConfig, SeparationReport, VocalRescueResult,
    evaluate_quality_hybrid_in_root, index_drum_sample_library, neural_restore_hybrid_in_root,
    render_drum_sample_layer, resolve_default_local_worker, run_local_f0_track,
    run_local_neural_denoise, run_local_transcribe_midi, separate_stems,
    track_beats_hybrid_in_root, vocal_rescue_hybrid_in_root,
};
use std::fs::File;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Copies a sandboxed input file (opened through the `cap-std` root handle) into `stage_dir`,
/// preserving its file name/extension so external tools detect the format normally.
fn stage_in(sandbox: &PathSandbox, src: &Path, stage_dir: &Path) -> Result<PathBuf, ForgeError> {
    let mut reader = sandbox.open_read(src)?;
    let file_name = src
        .file_name()
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| std::ffi::OsStr::new("input.wav"));
    let staged = stage_dir.join(file_name);
    let mut writer = File::create(&staged)?;
    io::copy(&mut reader, &mut writer)?;
    writer.flush()?;
    Ok(staged)
}

/// Copies a regular file produced inside `stage_dir` into `dest` strictly through the
/// `cap-std` sandbox root handle.
fn commit_staged(
    sandbox: &PathSandbox,
    stage_root: &Path,
    staged: &Path,
    dest: &Path,
) -> Result<PathBuf, ForgeError> {
    let canon_root = stage_root.canonicalize()?;
    let canon_staged = staged.canonicalize()?;
    if !canon_staged.starts_with(&canon_root) {
        return Err(ForgeError::InvalidParameter(format!(
            "Staged artifact '{}' escaped private staging directory",
            staged.display()
        )));
    }
    let mut reader = File::open(&canon_staged)?;
    if !reader.metadata()?.is_file() {
        return Err(ForgeError::InvalidParameter(format!(
            "Staged artifact '{}' is not a regular file",
            staged.display()
        )));
    }
    let checked_dest = sandbox.check(dest)?;
    let mut writer = sandbox.create_file(&checked_dest)?;
    io::copy(&mut reader, &mut writer)?;
    writer.flush()?;
    Ok(checked_dest)
}

/// Tags `tmp` with ISRC metadata into `out` with FFmpeg via a private staging directory.
/// `tmp` is removed whether or not tagging succeeds, including when a check fails before
/// FFmpeg runs.
pub fn tag_master(
    sandbox: &PathSandbox,
    tmp: &Path,
    out: &Path,
    meta: &ReleaseMetadata,
) -> Result<(), ForgeError> {
    let result = tag_into(sandbox, tmp, out, meta);
    let _ = sandbox.remove_file(tmp);
    result.map(drop)
}

/// Stages `tmp` into a private tempdir, runs FFmpeg there, and commits the tagged file to
/// `out` through the anchored sandbox root handle.
fn tag_into(
    sandbox: &PathSandbox,
    tmp: &Path,
    out: &Path,
    meta: &ReleaseMetadata,
) -> Result<PathBuf, ForgeError> {
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        sandbox.create_dir_all(&sandbox.check(parent)?)?;
    }
    let out = sandbox.check(out)?;
    let stage = tempfile::tempdir()?;
    let stage_in_dir = stage.path().join("in");
    let stage_out_dir = stage.path().join("out");
    std::fs::create_dir_all(&stage_in_dir)?;
    std::fs::create_dir_all(&stage_out_dir)?;
    let staged_in = stage_in(sandbox, tmp, &stage_in_dir)?;
    let out_ext = out
        .extension()
        .and_then(|e| e.to_str())
        .filter(|e| !e.is_empty())
        .unwrap_or("wav");
    let staged_out = stage_out_dir.join(format!("tagged_output.{out_ext}"));
    write_distrokid_metadata(&staged_in, &staged_out, meta)?;
    commit_staged(sandbox, &stage_out_dir, &staged_out, &out)
}

struct StagedWorkerIo {
    _stage: tempfile::TempDir,
    output_dir: PathBuf,
    stage_ref_dir: PathBuf,
    staged_in: PathBuf,
    staged_out: PathBuf,
}

impl StagedWorkerIo {
    fn stage_root(&self) -> &Path {
        self._stage.path()
    }
}

fn prepare_staged_io(
    sandbox: &PathSandbox,
    input: &Path,
    output_dir: &Path,
) -> Result<StagedWorkerIo, ForgeError> {
    let output_dir = sandbox.check(output_dir)?;
    sandbox.create_dir_all(&output_dir)?;
    sandbox.verify_dir(&output_dir)?;

    let stage = tempfile::tempdir()?;
    let stage_in_dir = stage.path().join("in");
    let stage_ref_dir = stage.path().join("ref");
    let staged_out = stage.path().join("out");
    std::fs::create_dir_all(&stage_in_dir)?;
    std::fs::create_dir_all(&stage_ref_dir)?;
    std::fs::create_dir_all(&staged_out)?;
    let staged_in = stage_in(sandbox, input, &stage_in_dir)?;
    Ok(StagedWorkerIo {
        _stage: stage,
        output_dir,
        stage_ref_dir,
        staged_in,
        staged_out,
    })
}

fn stage_optional_ref(
    sandbox: &PathSandbox,
    ref_dir: &Path,
    reference: Option<&Path>,
) -> Result<Option<PathBuf>, ForgeError> {
    reference.map(|p| stage_in(sandbox, p, ref_dir)).transpose()
}

fn commit_staged_named(
    sandbox: &PathSandbox,
    io: &StagedWorkerIo,
    produced: &Path,
    label: &str,
) -> Result<PathBuf, ForgeError> {
    let file_name = produced.file_name().ok_or_else(|| {
        ForgeError::InvalidParameter(format!(
            "Staged {label} file '{}' has no file name",
            produced.display()
        ))
    })?;
    let dest = io.output_dir.join(file_name);
    commit_staged(sandbox, &io.staged_out, produced, &dest)
}

/// Separates `input` into a private staging directory on the backend `config` selects, then
/// copies every produced stem into `stems_dir` through `cap-std` root handles and rewrites
/// the bundle paths to their sandboxed destinations.
pub fn separate_stems_checked(
    sandbox: &PathSandbox,
    input: &Path,
    stems_dir: &Path,
    config: &SeparationConfig,
) -> Result<SeparationReport, ForgeError> {
    let io = prepare_staged_io(sandbox, input, stems_dir)?;
    let mut cfg = config.clone();
    if let Some(worker) = cfg.local_worker.as_mut() {
        worker.worker_roots.push(io.stage_root().to_path_buf());
    }
    let mut report = separate_stems(&io.staged_in, &io.staged_out, &cfg)?;
    commit_bundle(sandbox, &io.staged_out, &io.output_dir, &mut report.bundle)?;
    Ok(report)
}

/// Runs neural audio denoising (`DeepFilterNet3` / `Mel-Band-RoFormer`) inside a private
/// staging directory, then commits the produced denoised WAV into `output_dir` through
/// `cap-std` root handles.
pub fn neural_denoise_checked(
    sandbox: &PathSandbox,
    input: &Path,
    output_dir: &Path,
    backend: &str,
    attenuation_limit_db: Option<f64>,
    timeout: Duration,
) -> Result<NeuralDenoiseResult, ForgeError> {
    let io = prepare_staged_io(sandbox, input, output_dir)?;
    let worker = resolve_default_local_worker()?.with_worker_root(io.stage_root());
    let mut res = run_local_neural_denoise(
        &worker,
        &io.staged_in,
        &io.staged_out,
        backend,
        attenuation_limit_db,
        timeout,
    )?;
    res.denoised = commit_staged_named(sandbox, &io, &res.denoised, "denoised")?;
    Ok(res)
}

/// Runs neural bandwidth restoration (`Apollo` / `FlowHigh` / `AudioSR` / `SonicMaster` / `exciter`)
/// inside a private staging directory and commits the restored file into `output_dir`.
pub fn neural_restore_checked(
    sandbox: &PathSandbox,
    input: &Path,
    output_dir: &Path,
    backend: &str,
    prompt: Option<&str>,
    chunk_secs: Option<f64>,
    timeout: Duration,
) -> Result<NeuralRestoreResult, ForgeError> {
    let io = prepare_staged_io(sandbox, input, output_dir)?;
    let mut res = neural_restore_hybrid_in_root(
        io.stage_root(),
        &io.staged_in,
        &io.staged_out,
        backend,
        prompt,
        chunk_secs,
        timeout,
    )?;
    res.restored = commit_staged_named(sandbox, &io, &res.restored, "restored")?;
    Ok(res)
}

/// Runs neural vocal rescue (`Seed-VC` / `Resemble Enhance` / `RoFormer`) inside a private
/// staging directory, also staging optional `reference_voice`.
#[allow(clippy::too_many_arguments)]
pub fn vocal_rescue_checked(
    sandbox: &PathSandbox,
    input: &Path,
    output_dir: &Path,
    backend: &str,
    reference_voice: Option<&Path>,
    dereverb: bool,
    de_aspiration: bool,
    timeout: Duration,
) -> Result<VocalRescueResult, ForgeError> {
    let io = prepare_staged_io(sandbox, input, output_dir)?;
    let staged_ref = stage_optional_ref(sandbox, &io.stage_ref_dir, reference_voice)?;
    let mut res = vocal_rescue_hybrid_in_root(
        io.stage_root(),
        &io.staged_in,
        &io.staged_out,
        backend,
        staged_ref.as_deref(),
        dereverb,
        de_aspiration,
        timeout,
    )?;
    res.rescued = commit_staged_named(sandbox, &io, &res.rescued, "vocal_rescued")?;
    Ok(res)
}

/// Tracks beats, downbeats, and tempo drift (`beat_this` / `librosa` / Rust onset) from a private
/// staged copy of `input`.
pub fn beat_track_checked(
    sandbox: &PathSandbox,
    input: &Path,
    hint_bpm: Option<f64>,
    backend: &str,
    timeout: Duration,
) -> Result<BeatGridReport, ForgeError> {
    let stage = tempfile::tempdir()?;
    let staged_in = stage_in(sandbox, input, stage.path())?;
    track_beats_hybrid_in_root(stage.path(), &staged_in, hint_bpm, backend, timeout)
}

/// Evaluates perceptual audio quality (`Audiobox Aesthetics` / `SingMOS` / proxy) from private
/// staged copies of `input` and optional `reference`.
pub fn evaluate_quality_checked(
    sandbox: &PathSandbox,
    input: &Path,
    reference: Option<&Path>,
    vocal: bool,
    backend: &str,
    timeout: Duration,
) -> Result<QualityEvalResult, ForgeError> {
    let stage = tempfile::tempdir()?;
    let in_dir = stage.path().join("in");
    let ref_dir = stage.path().join("ref");
    std::fs::create_dir_all(&in_dir)?;
    std::fs::create_dir_all(&ref_dir)?;
    let staged_in = stage_in(sandbox, input, &in_dir)?;
    let staged_ref = stage_optional_ref(sandbox, &ref_dir, reference)?;
    evaluate_quality_hybrid_in_root(
        stage.path(),
        &staged_in,
        staged_ref.as_deref(),
        vocal,
        backend,
        timeout,
    )
}

/// Runs polyphonic audio-to-MIDI transcription (`basic-pitch`) inside a private staging
/// directory, then commits the produced MIDI file into `output_dir` through `cap-std` handles.
pub fn transcribe_midi_checked(
    sandbox: &PathSandbox,
    input: &Path,
    output_dir: &Path,
    timeout: Duration,
) -> Result<MidiTranscribeResult, ForgeError> {
    let io = prepare_staged_io(sandbox, input, output_dir)?;
    let worker = resolve_default_local_worker()?.with_worker_root(io.stage_root());
    let mut res = run_local_transcribe_midi(&worker, &io.staged_in, &io.staged_out, timeout)?;
    res.midi = commit_staged_named(sandbox, &io, &res.midi, "MIDI")?;
    Ok(res)
}

fn rust_f0_track_fallback(
    staged_in: &Path,
    hop_secs: f64,
    mut warnings: Vec<String>,
) -> Result<F0TrackResult, ForgeError> {
    let buf = AudioBuffer::load(staged_in)?;
    let actual_hop_secs = forge_vocal::yin_hop_secs(buf.sample_rate);
    if (hop_secs - actual_hop_secs).abs() > 1e-4 {
        warnings.push(format!(
            "pure-Rust YIN fallback uses fixed {actual_hop_secs:.4}s hop (requested {hop_secs:.4}s)"
        ));
    }
    let scale = forge_vocal::VocalScale::parse("C chromatic")?;
    let raw_frames = forge_vocal::track_vocal_pitch(&buf, &scale, 1.0);
    let frames: Vec<F0TrackFrame> = raw_frames
        .iter()
        .map(|f| F0TrackFrame {
            time_secs: f.time_secs,
            f0_hz: f.f0_hz,
            voiced: f.f0_hz > 0.0,
            confidence: if f.f0_hz > 0.0 { 0.85 } else { 0.0 },
        })
        .collect();
    let mut voiced_hz: Vec<f64> = frames
        .iter()
        .filter(|f| f.voiced && f.f0_hz.is_finite() && f.f0_hz > 0.0)
        .map(|f| f.f0_hz)
        .collect();
    voiced_hz.sort_by(f64::total_cmp);
    let median_f0_hz = if voiced_hz.is_empty() {
        None
    } else {
        Some(voiced_hz[voiced_hz.len() / 2])
    };
    let voiced_ratio = if frames.is_empty() {
        0.0
    } else {
        (voiced_hz.len() as f64) / (frames.len() as f64)
    };
    Ok(F0TrackResult {
        backend: "rust-yin".to_string(),
        sample_rate: buf.sample_rate,
        hop_secs: actual_hop_secs,
        voiced_ratio,
        median_f0_hz,
        frames,
        warnings,
    })
}

/// Extracts frame-level F0 pitch contour (`rmvpe`/`fcpe`/`autocorr` worker, or `rust` YIN fallback)
/// from a private staged copy of `input`.
pub fn f0_track_checked(
    sandbox: &PathSandbox,
    input: &Path,
    backend: &str,
    hop_secs: f64,
    timeout: Duration,
) -> Result<F0TrackResult, ForgeError> {
    let stage = tempfile::tempdir()?;
    let staged_in = stage_in(sandbox, input, stage.path())?;
    if backend.eq_ignore_ascii_case("rust") {
        return rust_f0_track_fallback(&staged_in, hop_secs, Vec::new());
    }
    match resolve_default_local_worker()
        .map(|w| w.with_worker_root(stage.path()))
        .and_then(|worker| run_local_f0_track(&worker, &staged_in, backend, hop_secs, timeout))
    {
        Ok(res) => Ok(res),
        Err(err) if backend.eq_ignore_ascii_case("auto") => rust_f0_track_fallback(
            &staged_in,
            hop_secs,
            vec![format!(
                "worker skipped ({err}), used pure-Rust YIN fallback"
            )],
        ),
        Err(err) => Err(err),
    }
}

/// Indexes `.wav` one-shots from a sandboxed `samples_dir` inside a private staging directory
/// and renders a sample-layered drum track without unanchored directory reads in `FORGE_MCP_ROOT`.
pub fn render_drum_layer_checked(
    sandbox: &PathSandbox,
    samples_dir: &Path,
    frames: usize,
    sample_rate: u32,
    hits: &[DrumHit],
    wet_mix: f64,
    dry_drums: &AudioBuffer,
) -> Result<(AudioBuffer, usize), ForgeError> {
    let wav_paths = sandbox.list_files_with_ext(samples_dir, "wav", 256)?;
    let stage = tempfile::tempdir()?;
    for wav in wav_paths {
        let _ = stage_in(sandbox, &wav, stage.path())?;
    }
    let lib = index_drum_sample_library(stage.path())?;
    render_drum_sample_layer(frames, sample_rate, hits, &lib, wet_mix, Some(dry_drums))
}

fn commit_bundle(
    sandbox: &PathSandbox,
    staged_out: &Path,
    stems_dir: &Path,
    bundle: &mut StemBundle,
) -> Result<(), ForgeError> {
    let produced = [
        &mut bundle.vocals,
        &mut bundle.lead_vocals,
        &mut bundle.backing_vocals,
        &mut bundle.male_vocals,
        &mut bundle.female_vocals,
        &mut bundle.vocal_reverb,
        &mut bundle.drums,
        &mut bundle.bass,
        &mut bundle.guitar,
        &mut bundle.electric_guitar,
        &mut bundle.acoustic_guitar,
        &mut bundle.keys,
        &mut bundle.strings,
        &mut bundle.brass,
        &mut bundle.wind,
        &mut bundle.synth,
        &mut bundle.crowd,
        &mut bundle.other,
        &mut bundle.kick,
        &mut bundle.snare,
        &mut bundle.toms,
        &mut bundle.hihat,
        &mut bundle.cymbals,
        &mut bundle.kick_midi,
        &mut bundle.snare_midi,
        &mut bundle.hats_midi,
        &mut bundle.chords_midi,
        &mut bundle.bass_midi,
        &mut bundle.melody_midi,
    ];
    for slot in produced {
        if let Some(staged_path) = slot.as_ref() {
            let file_name = staged_path.file_name().ok_or_else(|| {
                ForgeError::InvalidParameter(format!(
                    "Staged stem '{}' has no file name",
                    staged_path.display()
                ))
            })?;
            let dest = stems_dir.join(file_name);
            let committed = commit_staged(sandbox, staged_out, staged_path, &dest)?;
            *slot = Some(committed);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pre_tag_render_is_removed_when_a_check_fails_before_ffmpeg() {
        let root = tempfile::tempdir().expect("tempdir");
        let sandbox = PathSandbox::new([root.path().to_path_buf()]).expect("sandbox");
        // Checked before it exists, as the server does, so the path matches the canonical root.
        let tmp = sandbox
            .check(&root.path().join("master.pre_tag.wav"))
            .expect("tmp");
        std::fs::write(&tmp, b"render").expect("write");
        // A regular file where the output's parent directory should be fails `create_dir_all`.
        std::fs::write(root.path().join("blocker"), b"").expect("write");
        let out = sandbox
            .check(&root.path().join("blocker"))
            .expect("out")
            .join("master.wav");

        assert!(tag_master(&sandbox, &tmp, &out, &meta()).is_err());
        assert!(!tmp.exists(), "pre-tag render was left behind");
    }

    #[cfg(unix)]
    #[test]
    fn cleanup_removes_a_swapped_in_symlink_not_its_target() {
        let root = tempfile::tempdir().expect("tempdir");
        let sandbox = PathSandbox::new([root.path().to_path_buf()]).expect("sandbox");
        let victim = root.path().join("victim.wav");
        std::fs::write(&victim, b"keep me").expect("write");
        let tmp = sandbox
            .check(&root.path().join("master.pre_tag.wav"))
            .expect("tmp");
        std::os::unix::fs::symlink(&victim, &tmp).expect("symlink");
        std::fs::write(root.path().join("blocker"), b"").expect("write");
        let out = sandbox
            .check(&root.path().join("blocker"))
            .expect("out")
            .join("master.wav");

        assert!(tag_master(&sandbox, &tmp, &out, &meta()).is_err());
        assert!(
            tmp.symlink_metadata().is_err(),
            "the swapped-in link was left behind"
        );
        assert_eq!(std::fs::read(&victim).expect("victim"), b"keep me");
    }

    fn meta() -> ReleaseMetadata {
        ReleaseMetadata {
            title: "T".into(),
            artist: "A".into(),
            album: "Single".into(),
            isrc: "USS1Z2600001".into(),
            bpm: None,
            key: None,
            year: None,
        }
    }

    #[test]
    fn rust_f0_track_fallback_reports_actual_yin_hop_secs() {
        let root = tempfile::tempdir().expect("tempdir");
        let sandbox = PathSandbox::new([root.path().to_path_buf()]).expect("sandbox");
        let wav_path = sandbox
            .check(&root.path().join("tone.wav"))
            .expect("checked wav");
        let sr = 48_000_u32;
        let samples: Vec<f64> = (0..sr)
            .map(|i| {
                0.3 * (2.0 * std::f64::consts::PI * 220.0 * f64::from(i) / f64::from(sr)).sin()
            })
            .collect();
        AudioBuffer::from_channels(vec![samples], sr)
            .expect("buf")
            .save_wav(&wav_path, 24)
            .expect("save");

        let res = f0_track_checked(&sandbox, &wav_path, "rust", 0.005, Duration::from_secs(5))
            .expect("rust f0 track");
        let expected_hop = forge_vocal::yin_hop_secs(sr);
        assert!(
            (res.hop_secs - expected_hop).abs() < 1e-9,
            "expected actual YIN hop {expected_hop}, got {}",
            res.hop_secs
        );
        assert!(res.frames.len() >= 2);
        let spacing = res.frames[1].time_secs - res.frames[0].time_secs;
        assert!(
            (spacing - res.hop_secs).abs() < 1e-6,
            "frame spacing {spacing} disagreed with reported hop_secs {}",
            res.hop_secs
        );
        assert!(
            res.warnings.iter().any(|w| w.contains("fixed 0.0200s hop")),
            "expected hop override warning, got {:?}",
            res.warnings
        );
    }

    fn python_launcher_with_mcp_root(mcp_root: &Path) -> forge_worker::LocalWorkerCommand {
        let project = Path::new(forge_worker::BUILD_SOURCE_ROOT).join("python-worker");
        let script = project.join("forge_gpu_worker.py");
        let py_bin = ["python3", "python"].into_iter().find(|bin| {
            std::process::Command::new(bin)
                .arg("--version")
                .output()
                .is_ok_and(|o| o.status.success())
        });
        let (program, mut args): (std::ffi::OsString, Vec<std::ffi::OsString>) = match py_bin {
            Some(bin) => (bin.into(), Vec::new()),
            None => (
                "uv".into(),
                vec![
                    "run".into(),
                    "--no-sync".into(),
                    "--project".into(),
                    project.into_os_string(),
                    "python".into(),
                ],
            ),
        };
        args.extend([
            "-c".into(),
            "import os, runpy, sys; os.environ['FORGE_MCP_ROOT']=sys.argv[1]; sys.argv=sys.argv[2:]; runpy.run_path(sys.argv[0], run_name='__main__')".into(),
            mcp_root.as_os_str().to_os_string(),
            script.into_os_string(),
        ]);
        forge_worker::LocalWorkerCommand {
            program,
            args,
            worker_roots: Vec::new(),
        }
    }

    fn setup_mcp_worker_test_dirs() -> (tempfile::TempDir, tempfile::TempDir, PathSandbox) {
        let (sandbox_dir, outside_dir) = (
            tempfile::tempdir().expect("sandbox"),
            tempfile::tempdir().expect("outside"),
        );
        let sandbox = PathSandbox::new([sandbox_dir.path().to_path_buf()]).expect("sb");
        let wav = AudioBuffer::from_channels(vec![vec![0.1; 4_800]; 2], 48_000).expect("buf");
        wav.save_wav(sandbox_dir.path().join("in.wav"), 24)
            .expect("in");
        wav.save_wav(sandbox_dir.path().join("ref.wav"), 24)
            .expect("ref");
        wav.save_wav(outside_dir.path().join("ext.wav"), 24)
            .expect("ext");
        (sandbox_dir, outside_dir, sandbox)
    }

    fn assert_restore_and_eval_in_stage(
        sandbox: &PathSandbox,
        sandbox_dir: &Path,
        io: &StagedWorkerIo,
        staged_ref: &Path,
        allowed: &forge_worker::LocalWorkerCommand,
    ) {
        let rst = forge_worker::run_local_neural_restore(
            allowed,
            &io.staged_in,
            &io.staged_out,
            "exciter",
            None,
            None,
            Duration::from_secs(20),
        )
        .expect("staged restore should succeed with stage worker_root");
        let committed =
            commit_staged_named(sandbox, io, &rst.restored, "restored").expect("commit");
        assert!(committed.starts_with(sandbox_dir) && committed.is_file());
        let eval = forge_worker::run_local_evaluate_quality(
            allowed,
            &io.staged_in,
            Some(staged_ref),
            false,
            "acoustic-proxy",
            Duration::from_secs(20),
        )
        .expect("staged evaluate with reference should succeed");
        assert_eq!(eval.backend, "acoustic-proxy");
    }

    #[test]
    fn staged_local_worker_honors_stage_root_with_mcp_root_set() {
        let (_sandbox_dir, outside_dir, sandbox) = setup_mcp_worker_test_dirs();
        let in_wav = sandbox.resolve("in.wav").expect("resolve in");
        let ref_wav = sandbox.resolve("ref.wav").expect("resolve ref");
        let sb_root = in_wav.parent().expect("sandbox root").to_path_buf();
        let io = prepare_staged_io(&sandbox, &in_wav, &sb_root.join("out")).expect("stage");
        let staged_ref = stage_optional_ref(&sandbox, &io.stage_ref_dir, Some(&ref_wav))
            .expect("stage ref")
            .expect("some ref");

        let unallowed = python_launcher_with_mcp_root(&sb_root);
        let err = forge_worker::run_local_neural_restore(
            &unallowed,
            &io.staged_in,
            &io.staged_out,
            "exciter",
            None,
            None,
            Duration::from_secs(20),
        )
        .expect_err("without FORGE_WORKER_ROOT, FORGE_MCP_ROOT must reject private staging");
        assert!(err.to_string().contains("escapes configured worker root"));

        let allowed = unallowed.with_worker_root(io.stage_root());
        assert_restore_and_eval_in_stage(&sandbox, &sb_root, &io, &staged_ref, &allowed);

        let ext_err = forge_worker::run_local_evaluate_quality(
            &allowed,
            &io.staged_in,
            Some(&outside_dir.path().join("ext.wav")),
            false,
            "acoustic-proxy",
            Duration::from_secs(20),
        )
        .expect_err("outside reference must still be rejected");
        assert!(
            ext_err
                .to_string()
                .contains("escapes configured worker root")
        );
    }
}
