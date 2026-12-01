//! Core 64-bit planar audio buffer, studio telemetry contracts, and file I/O for ForgeAudio.

use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Structured domain error hierarchy for ForgeAudio operations.
#[derive(Debug, Error)]
pub enum ForgeError {
    #[error("Audio I/O failure on '{path}': {message}")]
    AudioIo { path: String, message: String },

    #[error("Invalid audio parameter: {0}")]
    InvalidParameter(String),

    #[error("Music theory / ABC score syntax error: {0}")]
    TheoryError(String),

    #[error("REAPER integration error: {0}")]
    ReaperError(String),

    #[error("GPU Worker / Model execution error: {0}")]
    WorkerError(String),

    #[error("ISO 3901 ISRC validation error: {0}")]
    IsrcError(String),

    #[error("Serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    #[error("Filesystem error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, ForgeError>;

mod adm_bwf;
mod adm_chunks;
mod adm_defs;
mod adm_resolve;
mod adm_xml;
mod adm_xml_scan;
mod wav_io;
pub use adm_bwf::{
    AdmBwfInfo, AdmObjectBlock, AdmProgrammeKind, AdmSpeakerPosition, AdmTrackAssociation,
    AdmTrackKind, AdmTypeDefinition, ChnaAudioId, parse_adm_bwf_file, parse_adm_bwf_reader,
};
pub use wav_io::{BoundedChildExit, wait_child_bounded_stderr};

fn open_for_read(path: &Path) -> Result<std::fs::File> {
    std::fs::File::open(path).map_err(|e| ForgeError::AudioIo {
        path: path.display().to_string(),
        message: e.to_string(),
    })
}

/// 64-bit double-precision planar studio audio buffer (`channels[ch][frame]`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioBuffer {
    pub channels: Vec<Vec<f64>>,
    pub sample_rate: u32,
}

impl AudioBuffer {
    /// Creates a silent `AudioBuffer` with `num_channels` and `num_frames`.
    pub fn new(num_channels: usize, num_frames: usize, sample_rate: u32) -> Result<Self> {
        if num_channels == 0 {
            return Err(ForgeError::InvalidParameter(
                "AudioBuffer requires at least 1 channel".to_string(),
            ));
        }
        if sample_rate == 0 {
            return Err(ForgeError::InvalidParameter(
                "Sample rate must be greater than 0 Hz".to_string(),
            ));
        }
        Ok(Self {
            channels: vec![vec![0.0; num_frames]; num_channels],
            sample_rate,
        })
    }

    /// Creates an `AudioBuffer` directly from planar channel vectors.
    /// Validates that `channels` is non-empty, `sample_rate > 0`, and all channels have identical frame length.
    pub fn from_channels(channels: Vec<Vec<f64>>, sample_rate: u32) -> Result<Self> {
        if channels.is_empty() {
            return Err(ForgeError::InvalidParameter(
                "AudioBuffer requires at least 1 channel".to_string(),
            ));
        }
        if sample_rate == 0 {
            return Err(ForgeError::InvalidParameter(
                "Sample rate must be greater than 0 Hz".to_string(),
            ));
        }
        let expected_frames = channels[0].len();
        for (idx, ch) in channels.iter().enumerate().skip(1) {
            if ch.len() != expected_frames {
                return Err(ForgeError::InvalidParameter(format!(
                    "Ragged AudioBuffer: channel 0 has {} frames, but channel {} has {} frames",
                    expected_frames,
                    idx,
                    ch.len()
                )));
            }
        }
        Ok(Self {
            channels,
            sample_rate,
        })
    }

    /// Number of channels (`1` = mono, `2` = stereo).
    #[inline]
    pub fn num_channels(&self) -> usize {
        self.channels.len()
    }

    /// Number of sample frames per channel.
    #[inline]
    pub fn num_frames(&self) -> usize {
        self.channels.first().map_or(0, Vec::len)
    }

    /// Duration in seconds.
    #[inline]
    pub fn duration_secs(&self) -> f64 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.num_frames() as f64 / f64::from(self.sample_rate)
        }
    }

    /// Converts mono to stereo (or returns a 2-channel clone if already stereo+).
    pub fn to_stereo(&self) -> Self {
        match self.num_channels() {
            0 => Self {
                channels: vec![Vec::new(), Vec::new()],
                sample_rate: self.sample_rate,
            },
            1 => Self {
                channels: vec![self.channels[0].clone(), self.channels[0].clone()],
                sample_rate: self.sample_rate,
            },
            _ => Self {
                channels: vec![self.channels[0].clone(), self.channels[1].clone()],
                sample_rate: self.sample_rate,
            },
        }
    }

    /// Downmixes all channels to mono with equal power scaling, sanitizing any non-finite samples.
    pub fn to_mono(&self) -> Vec<f64> {
        let frames = self.num_frames();
        let ch_count = self.num_channels();
        if ch_count == 0 || frames == 0 {
            return Vec::new();
        }
        let sanitize = |x: f64| -> f64 {
            if !x.is_finite() || x.abs() < 1e-30 {
                0.0
            } else {
                x.clamp(-1.0e6, 1.0e6)
            }
        };
        if ch_count == 1 {
            return self.channels[0].iter().map(|&x| sanitize(x)).collect();
        }
        let inv = 1.0 / (ch_count as f64);
        let mut mono = vec![0.0; frames];
        for ch in &self.channels {
            for (dst, &src) in mono.iter_mut().zip(ch.iter()) {
                *dst += sanitize(src) * inv;
            }
        }
        mono
    }

    /// Loads an `AudioBuffer` from WAV natively or decodes FLAC/MP3/OGG/M4A/AIFF via FFmpeg.
    /// Opens `path` and delegates to [`AudioBuffer::load_from_reader`].
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path_ref = path.as_ref();
        if !path_ref.exists() {
            return Err(ForgeError::AudioIo {
                path: path_ref.display().to_string(),
                message: "File does not exist".to_string(),
            });
        }
        let file = open_for_read(path_ref)?;
        Self::load_from_reader(file, path_ref)
    }

    /// Native WAV loader supporting 8/16/24/32-bit PCM and 32-bit IEEE float.
    ///
    /// Every returned channel has the same length. A file whose sample data does not end on a
    /// whole frame is rejected with [`ForgeError::AudioIo`] rather than loaded as ragged channels:
    /// `hound` already refuses a data chunk whose length is not a whole number of frames, and
    /// the loader repeats that check itself so the invariant never depends on `hound`.
    ///
    /// Opens `path` and delegates to [`AudioBuffer::load_wav_from_reader`].
    pub fn load_wav<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path_ref = path.as_ref();
        let file = open_for_read(path_ref)?;
        Self::load_wav_from_reader(BufReader::new(file), &path_ref.display().to_string())
    }

    /// Writes the `AudioBuffer` as a 24-bit PCM WAV file with TPDF dithering or 32-bit float WAV.
    /// Creates `path` (and its parent directories) and delegates to
    /// [`AudioBuffer::save_wav_to_writer`].
    pub fn save_wav<P: AsRef<Path>>(&self, path: P, bits_per_sample: u16) -> Result<()> {
        self.save_wav_with_dither(path, bits_per_sample, true)
    }

    /// Writes an already-dithered `AudioBuffer` to `path` without adding a second TPDF dither stage.
    pub fn save_wav_no_dither<P: AsRef<Path>>(&self, path: P, bits_per_sample: u16) -> Result<()> {
        self.save_wav_with_dither(path, bits_per_sample, false)
    }

    fn save_wav_with_dither<P: AsRef<Path>>(
        &self,
        path: P,
        bits_per_sample: u16,
        dither: bool,
    ) -> Result<()> {
        let path_ref = path.as_ref();
        if let Some(parent) = path_ref.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let origin = path_ref.display().to_string();
        let file = std::fs::File::create(path_ref).map_err(|e| ForgeError::AudioIo {
            path: origin.clone(),
            message: e.to_string(),
        })?;
        if dither {
            self.save_wav_to_writer(BufWriter::new(file), bits_per_sample, &origin)
        } else {
            self.save_wav_no_dither_to_writer(BufWriter::new(file), bits_per_sample, &origin)
        }
    }
}

/// Maximum supported WAV channel count for native decoding.
pub const MAX_WAV_CHANNELS: usize = 64;
/// Maximum total decoded PCM `f64` payload bytes across all channels (512 MiB).
pub const MAX_AUDIO_DECODED_BYTES: usize = 512 * 1024 * 1024;
/// Maximum total decoded samples across all channels (512 MiB as `f64`).
pub const MAX_AUDIO_SAMPLES: usize = MAX_AUDIO_DECODED_BYTES / std::mem::size_of::<f64>();
const MAX_INITIAL_FRAME_RESERVE: usize = 65_536;
const DEINTERLEAVE_RESERVE_CHUNK: usize = 65_536;

/// Splits interleaved `samples` into `ch_count` planar channels of equal length.
///
/// Returns [`ForgeError::AudioIo`] for a decode error, invalid/oversized channel counts or sample
/// totals, allocation exhaustion, or when the sample count is not a whole number of frames, so a
/// truncated last frame can never produce ragged channels and a crafted header cannot trigger an OOM abort.
pub(crate) fn deinterleave_whole_frames<I>(
    samples: I,
    ch_count: usize,
    origin: &str,
) -> Result<Vec<Vec<f64>>>
where
    I: Iterator<Item = std::result::Result<f64, hound::Error>>,
{
    let io_error = |message: String| ForgeError::AudioIo {
        path: origin.to_string(),
        message,
    };
    if ch_count == 0 || ch_count > MAX_WAV_CHANNELS {
        return Err(io_error(format!(
            "Unsupported WAV channel count: {ch_count} (supported 1..={MAX_WAV_CHANNELS})"
        )));
    }
    let frames_hint = (samples.size_hint().0 / ch_count).min(MAX_INITIAL_FRAME_RESERVE);
    let mut channels = Vec::new();
    channels
        .try_reserve(ch_count)
        .map_err(|e| io_error(format!("Audio channel buffer allocation failed: {e}")))?;
    for _ in 0..ch_count {
        let mut ch = Vec::new();
        ch.try_reserve(frames_hint)
            .map_err(|e| io_error(format!("Audio frame buffer allocation failed: {e}")))?;
        channels.push(ch);
    }
    let mut total = 0_usize;
    for (idx, sample) in samples.enumerate() {
        if idx >= MAX_AUDIO_SAMPLES {
            return Err(io_error(format!(
                "WAV exceeds maximum decoded sample budget ({MAX_AUDIO_SAMPLES} samples)"
            )));
        }
        let val = sample.map_err(|e| io_error(e.to_string()))?;
        let ch = &mut channels[idx % ch_count];
        if ch.len() == ch.capacity() {
            ch.try_reserve(DEINTERLEAVE_RESERVE_CHUNK)
                .map_err(|e| io_error(format!("Audio frame buffer growth failed: {e}")))?;
        }
        ch.push(val);
        total = idx + 1;
    }
    if !total.is_multiple_of(ch_count) {
        return Err(io_error(format!(
            "WAV data ends mid-frame: {total} samples is not a whole number of {ch_count}-channel frames"
        )));
    }
    Ok(channels)
}

/// Comprehensive studio loudness, phase, electrical, and AI-artifact telemetry report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditReport {
    pub sample_rate: u32,
    pub channels: usize,
    pub duration_secs: f64,
    pub integrated_lufs: f64,
    pub short_term_max_lufs: f64,
    pub momentary_max_lufs: f64,
    pub loudness_range_lu: f64,
    pub sample_peak_dbfs: f64,
    pub true_peak_dbtp: f64,
    pub true_peak_timestamp_secs: f64,
    pub crest_factor_db: f64,
    pub dc_offset: f64,
    pub clipped_samples: usize,
    pub stereo_correlation: f64,
    pub sub_160hz_correlation: f64,
    pub hum_50_60hz_db: f64,
    pub box_mud_200_500hz_db: f64,
    pub harshness_2_6khz_db: f64,
    pub sibilance_5_14khz_db: f64,
    /// Composite 0..100 score quantifying neural codec / diffusion whistling & bandwidth artifacts.
    pub ai_fizz_index: f64,
    /// 95th-percentile per-frame 2–10 kHz resonance prominence on Mid (mono) channel (dB).
    #[serde(default)]
    pub mid_fizz_p95_db: f64,
    /// 95th-percentile per-frame 2–10 kHz resonance prominence on Side (`L - R`) channel (dB).
    #[serde(default)]
    pub side_fizz_p95_db: f64,
    /// Upper frequency bound (Hz) above which stereo spectral energy drops >40 dB below 200–4000 Hz mean.
    #[serde(default)]
    pub effective_bandwidth_hz: f64,
    /// 2–12 kHz bandpass stereo correlation (`-1.0..=1.0`; `1.0` for mono).
    #[serde(default = "default_unity_correlation")]
    pub high_mid_stereo_correlation: f64,
    /// 95th-percentile 5 ms onset peak vs 50 ms RMS sharpness ratio (dB).
    #[serde(default)]
    pub transient_sharpness_db: f64,
    pub distrokid_ready: bool,
    pub recommendations: Vec<String>,
}

const fn default_unity_correlation() -> f64 {
    1.0
}

/// Canonical stem bundle produced by separation or live multitrack ingest.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StemBundle {
    pub vocals: Option<PathBuf>,
    #[serde(default)]
    pub lead_vocals: Option<PathBuf>,
    #[serde(default)]
    pub backing_vocals: Option<PathBuf>,
    #[serde(default)]
    pub male_vocals: Option<PathBuf>,
    #[serde(default)]
    pub female_vocals: Option<PathBuf>,
    #[serde(default)]
    pub vocal_reverb: Option<PathBuf>,
    pub drums: Option<PathBuf>,
    pub bass: Option<PathBuf>,
    pub guitar: Option<PathBuf>,
    #[serde(default)]
    pub electric_guitar: Option<PathBuf>,
    #[serde(default)]
    pub acoustic_guitar: Option<PathBuf>,
    pub keys: Option<PathBuf>,
    #[serde(default)]
    pub strings: Option<PathBuf>,
    #[serde(default)]
    pub brass: Option<PathBuf>,
    #[serde(default)]
    pub wind: Option<PathBuf>,
    #[serde(default)]
    pub synth: Option<PathBuf>,
    #[serde(default)]
    pub crowd: Option<PathBuf>,
    pub other: Option<PathBuf>,
    #[serde(default)]
    pub kick: Option<PathBuf>,
    #[serde(default)]
    pub snare: Option<PathBuf>,
    #[serde(default)]
    pub toms: Option<PathBuf>,
    #[serde(default)]
    pub hihat: Option<PathBuf>,
    #[serde(default)]
    pub cymbals: Option<PathBuf>,
    pub kick_midi: Option<PathBuf>,
    pub snare_midi: Option<PathBuf>,
    pub hats_midi: Option<PathBuf>,
    pub chords_midi: Option<PathBuf>,
    pub bass_midi: Option<PathBuf>,
    pub melody_midi: Option<PathBuf>,
    pub abc_score: Option<String>,
}

impl StemBundle {
    /// Returns every audio stem slot paired with its human-readable label.
    #[must_use]
    pub const fn audio_stems(&self) -> [(&'static str, &Option<PathBuf>); 23] {
        [
            ("Vocals", &self.vocals),
            ("Lead Vocals", &self.lead_vocals),
            ("Backing Vocals", &self.backing_vocals),
            ("Male Vocals", &self.male_vocals),
            ("Female Vocals", &self.female_vocals),
            ("Vocal Reverb", &self.vocal_reverb),
            ("Drums", &self.drums),
            ("Bass", &self.bass),
            ("Guitar", &self.guitar),
            ("Electric Guitar", &self.electric_guitar),
            ("Acoustic Guitar", &self.acoustic_guitar),
            ("Keys", &self.keys),
            ("Strings", &self.strings),
            ("Brass", &self.brass),
            ("Wind", &self.wind),
            ("Synth", &self.synth),
            ("Crowd", &self.crowd),
            ("Other", &self.other),
            ("Kick", &self.kick),
            ("Snare", &self.snare),
            ("Toms", &self.toms),
            ("Hi-Hat", &self.hihat),
            ("Cymbals", &self.cymbals),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn prop_audiobuffer_rejects_ragged_channels_and_zero_sr(
            len_a in 1usize..512,
            len_b in 1usize..512,
            sr in 0u32..96_000,
        ) {
            let res = AudioBuffer::from_channels(vec![vec![0.0; len_a], vec![0.0; len_b]], sr);
            if sr == 0 || len_a != len_b {
                prop_assert!(res.is_err());
            } else {
                let buf = res.unwrap();
                prop_assert_eq!(buf.num_channels(), 2);
                prop_assert_eq!(buf.num_frames(), len_a);
            }
        }

        #[test]
        fn prop_wav_16_24_32_roundtrip_and_nan_sanitization(
            frames in 16usize..256,
            freq in 50.0f64..4000.0,
            amp in 0.05f64..0.95,
        ) {
            let sr = 48_000_u32;
            let mut ch0 = vec![0.0_f64; frames];
            let mut ch1 = vec![0.0_f64; frames];
            for i in 0..frames {
                let t = (i as f64) / (sr as f64);
                ch0[i] = amp * (2.0 * std::f64::consts::PI * freq * t).sin();
                ch1[i] = -ch0[i];
            }
            // Inject adversarial NaN / ±Inf at index 0 and 1 to verify save_wav & to_mono sanitize them
            ch0[0] = f64::NAN;
            ch1[0] = f64::INFINITY;
            if frames > 1 {
                ch0[1] = f64::NEG_INFINITY;
                ch1[1] = 1.0e-315; // subnormal
            }

            let buf = AudioBuffer::from_channels(vec![ch0.clone(), ch1.clone()], sr).unwrap();
            let mono = buf.to_mono();
            prop_assert_eq!(mono.len(), frames);
            for &m in &mono {
                prop_assert!(m.is_finite());
            }

            let dir = tempfile::tempdir().unwrap();
            for &bits in &[16_u16, 24, 32] {
                let path = dir.path().join(format!("test_{bits}.wav"));
                buf.save_wav(&path, bits).unwrap();
                let loaded = AudioBuffer::load_wav(&path).unwrap();
                prop_assert_eq!(loaded.num_channels(), 2);
                prop_assert_eq!(loaded.num_frames(), frames);
                prop_assert_eq!(loaded.sample_rate, sr);

                // First 2 frames were poisoned and must be sanitized to finite (~0.0)
                prop_assert!(loaded.channels[0][0].abs() < 1e-3);
                prop_assert!(loaded.channels[1][0].abs() < 1e-3);

                let max_tol = match bits {
                    32 => 1e-6,
                    24 => 1e-4,
                    _ => 2e-3,
                };
                for i in 2..frames {
                    let err0 = (loaded.channels[0][i] - ch0[i]).abs();
                    let err1 = (loaded.channels[1][i] - ch1[i]).abs();
                    prop_assert!(err0 < max_tol, "bits={} err0={}", bits, err0);
                    prop_assert!(err1 < max_tol, "bits={} err1={}", bits, err1);
                }
            }
        }
    }

    /// Hand-built 16-bit PCM WAV: a valid RIFF/fmt header whose data chunk declares
    /// `data_len_field` bytes and carries `data`.
    fn pcm16_wav_bytes(channels: u16, data_len_field: u32, data: &[u8]) -> Vec<u8> {
        let sample_rate = 48_000_u32;
        let block_align = channels * 2;
        let mut wav = Vec::new();
        wav.extend_from_slice("RIFF".as_bytes());
        wav.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
        wav.extend_from_slice("WAVEfmt ".as_bytes());
        wav.extend_from_slice(&16_u32.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&channels.to_le_bytes());
        wav.extend_from_slice(&sample_rate.to_le_bytes());
        wav.extend_from_slice(&(sample_rate * u32::from(block_align)).to_le_bytes());
        wav.extend_from_slice(&block_align.to_le_bytes());
        wav.extend_from_slice(&16_u16.to_le_bytes());
        wav.extend_from_slice("data".as_bytes());
        wav.extend_from_slice(&data_len_field.to_le_bytes());
        wav.extend_from_slice(data);
        wav
    }

    fn assert_load_wav_rejects(bytes: &[u8], expected_fragment: &str) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("malformed.wav");
        std::fs::write(&path, bytes).unwrap();
        match AudioBuffer::load_wav(&path) {
            Ok(buf) => {
                let lens: Vec<usize> = buf.channels.iter().map(Vec::len).collect();
                panic!("malformed WAV loaded with channel lengths {lens:?}");
            }
            Err(ForgeError::AudioIo { message, .. }) => assert!(
                message.contains(expected_fragment),
                "unexpected error message: {message}"
            ),
            Err(other) => panic!("expected AudioIo, got {other:?}"),
        }
    }

    #[test]
    fn load_wav_rejects_data_chunk_that_is_not_whole_frames() {
        // Stereo, 3 samples (6 bytes) = 1.5 frames. hound 3.5 refuses this at open time.
        let bytes = pcm16_wav_bytes(2, 6, &[0, 16, 0, 32, 0, 48]);
        assert_load_wav_rejects(&bytes, "invalid data chunk length");
    }

    #[test]
    fn load_wav_rejects_file_truncated_mid_frame() {
        // Header declares 2 stereo frames (8 bytes), but the file stops after 3 samples.
        let bytes = pcm16_wav_bytes(2, 8, &[0, 16, 0, 32, 0, 48]);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("truncated.wav");
        std::fs::write(&path, bytes).unwrap();
        assert!(matches!(
            AudioBuffer::load_wav(&path),
            Err(ForgeError::AudioIo { .. })
        ));
    }

    #[test]
    fn deinterleave_rejects_a_partial_trailing_frame() {
        let samples = [0.1, 0.2, 0.3, 0.4, 0.5].into_iter().map(Ok);
        let err = deinterleave_whole_frames(samples, 2, "x.wav").unwrap_err();
        assert!(
            err.to_string()
                .contains("not a whole number of 2-channel frames"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn deinterleave_splits_whole_frames_into_equal_channels() {
        let samples = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6].into_iter().map(Ok);
        let channels = deinterleave_whole_frames(samples, 3, "x.wav").unwrap();
        assert_eq!(
            channels,
            vec![vec![0.1, 0.4], vec![0.2, 0.5], vec![0.3, 0.6]]
        );
    }

    #[test]
    fn load_wav_rejects_oversized_data_len_header_and_excessive_channels() {
        // 44-byte WAV claiming ~4 GiB payload must fail preflight before allocating/reading.
        let huge = pcm16_wav_bytes(1, 0xFFFF_FFF0, &[]);
        assert_load_wav_rejects(&huge, "decoded sample budget");

        // Truncated small header still rejects cleanly on EOF.
        let truncated = pcm16_wav_bytes(1, 1024, &[]);
        assert_load_wav_rejects(&truncated, "Failed to read enough bytes");

        let many_ch = pcm16_wav_bytes(65, 0, &[]);
        assert_load_wav_rejects(&many_ch, "Unsupported WAV channel count");
    }

    #[test]
    fn wav_header_exceeding_sample_budget_and_oversized_reader_are_rejected() {
        let over_budget_samples = (MAX_AUDIO_SAMPLES as u32).saturating_add(16);
        let huge_wav = pcm16_wav_bytes(1, over_budget_samples.saturating_mul(2), &[]);
        let err = AudioBuffer::load_wav_from_reader(std::io::Cursor::new(huge_wav), "over.wav")
            .unwrap_err();
        assert!(
            err.to_string().contains("decoded sample budget"),
            "unexpected error: {err}"
        );

        let dir = tempfile::tempdir().unwrap();
        let big_file = dir.path().join("sparse.wav");
        {
            let f = std::fs::File::create(&big_file).unwrap();
            f.set_len(260 * 1024 * 1024).unwrap();
        }
        let f = std::fs::File::open(&big_file).unwrap();
        let err = AudioBuffer::load_from_reader(f, std::path::Path::new("sparse.wav")).unwrap_err();
        assert!(
            err.to_string().contains("byte safety limit"),
            "unexpected error: {err}"
        );
    }
}
