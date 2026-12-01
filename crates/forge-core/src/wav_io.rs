//! Reader- and writer-based audio file I/O.
//!
//! The path-based [`AudioBuffer::load`], [`AudioBuffer::load_wav`] and
//! [`AudioBuffer::save_wav`] open the file and delegate here, so there is one decode and one
//! encode path. Callers that must control how a file is opened (the MCP server opens every
//! client file through a directory handle anchored at its sandbox root) open it themselves and
//! pass the handle to these functions.

use std::io::{self, BufReader, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::process::Command;

use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use symphonia::core::audio::GenericAudioBufferRef;
use symphonia::core::codecs::CodecParameters;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::{MediaSourceStream, MediaSourceStreamOptions};
use symphonia::core::meta::MetadataOptions;

use crate::{AudioBuffer, ForgeError, Result};

/// Exit outcome from [`wait_child_bounded_stderr`].
pub enum BoundedChildExit {
    Exited {
        status: std::process::ExitStatus,
        stderr: Vec<u8>,
    },
    TimedOut,
}

/// Waits up to `timeout` for `child` to exit while draining at most `stderr_cap_bytes` of its
/// stderr pipe, killing and reaping the child if `timeout` elapses or polling fails.
pub fn wait_child_bounded_stderr(
    child: &mut std::process::Child,
    timeout: std::time::Duration,
    stderr_cap_bytes: u64,
) -> io::Result<BoundedChildExit> {
    let stderr_pipe = child.stderr.take();
    let stderr_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(pipe) = stderr_pipe {
            let _ = pipe.take(stderr_cap_bytes).read_to_end(&mut buf);
        }
        buf
    });

    let deadline = std::time::Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if std::time::Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Ok(BoundedChildExit::TimedOut);
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(e);
            }
        }
    };

    let stderr = stderr_handle.join().unwrap_or_default();
    Ok(BoundedChildExit::Exited { status, stderr })
}

fn audio_io(origin: &str, message: impl std::fmt::Display) -> ForgeError {
    ForgeError::AudioIo {
        path: origin.to_string(),
        message: message.to_string(),
    }
}

impl AudioBuffer {
    /// Decodes audio from an open source. `name` gives the format hint (its extension) and
    /// the name used in errors; it is never opened.
    ///
    /// WAV is decoded natively with `hound`, then non-WAV (and fallback WAV) streams are decoded
    /// in pure Rust via `symphonia` (FLAC, MP3, AAC, M4A, Ogg/Vorbis, AIFF, PCM). Exotic formats
    /// rejected by Symphonia fall back to FFmpeg with explicit non-playlist demuxing.
    pub fn load_from_reader<R: Read + Seek>(mut reader: R, name: &Path) -> Result<Self> {
        let origin = name.display().to_string();
        let _ = ffmpeg_demuxer_for_extension(name).ok_or_else(|| {
            audio_io(
                &origin,
                "Unsupported audio format extension (playlist and unknown containers are rejected)",
            )
        })?;
        let _ = check_reader_size_limit(&mut reader, &origin)?;
        if has_wav_extension(name) {
            let bounded = reader.by_ref().take(MAX_FFMPEG_INPUT_BYTES + 1);
            if let Ok(buf) = Self::load_wav_from_reader(BufReader::new(bounded), &origin) {
                return Ok(buf);
            }
            reader.seek(SeekFrom::Start(0))?;
        }
        let bytes = read_bounded_bytes(&mut reader, &origin)?;
        match decode_with_symphonia(bytes, name) {
            SymphoniaDecodeOutcome::Ok(buf) => Ok(buf),
            SymphoniaDecodeOutcome::FatalSafety(err) => Err(err),
            SymphoniaDecodeOutcome::Fallback => {
                reader.seek(SeekFrom::Start(0))?;
                decode_with_ffmpeg(&mut reader, name)
            }
        }
    }

    /// Native WAV decoder (8/16/24/32-bit PCM and 32-bit IEEE float) over any reader.
    /// `origin` names the source in errors. Data that does not end on a whole frame is rejected
    /// rather than returned as ragged channels.
    pub fn load_wav_from_reader<R: Read>(reader: R, origin: &str) -> Result<Self> {
        let mut reader = WavReader::new(reader).map_err(|e| audio_io(origin, e))?;
        let spec = reader.spec();
        if spec.sample_rate == 0 {
            return Err(audio_io(origin, "WAV header reports 0 Hz sample rate"));
        }
        if spec.channels == 0 || usize::from(spec.channels) > crate::MAX_WAV_CHANNELS {
            return Err(audio_io(
                origin,
                format!("Unsupported WAV channel count: {}", spec.channels),
            ));
        }
        let declared_samples = u64::from(reader.len());
        if declared_samples > crate::MAX_AUDIO_SAMPLES as u64 {
            return Err(audio_io(
                origin,
                format!(
                    "WAV header declares {declared_samples} samples, exceeding maximum decoded sample budget ({})",
                    crate::MAX_AUDIO_SAMPLES
                ),
            ));
        }
        let ch_count = usize::from(spec.channels);

        let channels = match spec.sample_format {
            SampleFormat::Float => {
                let samples = reader.samples::<f32>().map(|s| s.map(f64::from));
                crate::deinterleave_whole_frames(samples, ch_count, origin)?
            }
            SampleFormat::Int => {
                if spec.bits_per_sample == 0 || spec.bits_per_sample > 32 {
                    return Err(audio_io(
                        origin,
                        format!(
                            "Unsupported integer WAV bit depth: {}",
                            spec.bits_per_sample
                        ),
                    ));
                }
                let scale = 1.0 / ((1_i64 << (spec.bits_per_sample - 1)) as f64);
                let samples = reader
                    .samples::<i32>()
                    .map(|s| s.map(|v| f64::from(v) * scale));
                crate::deinterleave_whole_frames(samples, ch_count, origin)?
            }
        };

        Ok(Self {
            channels,
            sample_rate: spec.sample_rate,
        })
    }

    /// Encodes the buffer as WAV into `writer`: 24-bit (the default) or 16-bit PCM with TPDF
    /// dither, or 32-bit float when `bits_per_sample` is 32. The header is finalized and the
    /// writer flushed before returning. `origin` names the destination in errors.
    pub fn save_wav_to_writer<W: Write + Seek>(
        &self,
        writer: W,
        bits_per_sample: u16,
        origin: &str,
    ) -> Result<()> {
        self.write_wav_to_writer(writer, bits_per_sample, origin, true)
    }

    /// Encodes an already-dithered buffer as WAV without adding a second TPDF dither stage.
    /// Supports 16-bit and 24-bit integer PCM (rounding directly to the nearest code) and
    /// 32-bit IEEE float.
    pub fn save_wav_no_dither_to_writer<W: Write + Seek>(
        &self,
        writer: W,
        bits_per_sample: u16,
        origin: &str,
    ) -> Result<()> {
        self.write_wav_to_writer(writer, bits_per_sample, origin, false)
    }

    fn write_wav_to_writer<W: Write + Seek>(
        &self,
        writer: W,
        bits_per_sample: u16,
        origin: &str,
        dither: bool,
    ) -> Result<()> {
        if self.num_channels() == 0 || self.sample_rate == 0 {
            return Err(audio_io(
                origin,
                "Cannot save WAV with 0 channels or 0 Hz sample rate",
            ));
        }
        let (sample_format, bits) = match bits_per_sample {
            32 => (SampleFormat::Float, 32),
            16 => (SampleFormat::Int, 16),
            _ => (SampleFormat::Int, 24),
        };
        let spec = WavSpec {
            channels: self.num_channels() as u16,
            sample_rate: self.sample_rate,
            bits_per_sample: bits,
            sample_format,
        };
        let mut writer = WavWriter::new(writer, spec).map_err(|e| audio_io(origin, e))?;
        match (sample_format, bits, dither) {
            (SampleFormat::Float, _, _) => write_float(self, &mut writer, origin)?,
            (SampleFormat::Int, 16, true) => write_dithered(self, &mut writer, INT16, origin)?,
            (SampleFormat::Int, _, true) => write_dithered(self, &mut writer, INT24, origin)?,
            (SampleFormat::Int, 16, false) => write_rounded(self, &mut writer, INT16, origin)?,
            (SampleFormat::Int, _, false) => write_rounded(self, &mut writer, INT24, origin)?,
        }
        writer.finalize().map_err(|e| audio_io(origin, e))
    }
}

fn has_wav_extension(name: &Path) -> bool {
    name.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
}

const MAX_FFMPEG_INPUT_BYTES: u64 = 256 * 1024 * 1024;
const FFMPEG_DECODE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

enum SymphoniaDecodeOutcome {
    Ok(AudioBuffer),
    FatalSafety(ForgeError),
    Fallback,
}

fn check_reader_size_limit<R: Read + Seek>(reader: &mut R, origin: &str) -> Result<u64> {
    let end = reader
        .seek(SeekFrom::End(0))
        .map_err(|e| audio_io(origin, e))?;
    reader
        .seek(SeekFrom::Start(0))
        .map_err(|e| audio_io(origin, e))?;
    if end > MAX_FFMPEG_INPUT_BYTES {
        return Err(audio_io(
            origin,
            format!("Input audio exceeds {MAX_FFMPEG_INPUT_BYTES} byte safety limit"),
        ));
    }
    Ok(end)
}

fn read_bounded_bytes<R: Read + Seek>(reader: &mut R, origin: &str) -> Result<Vec<u8>> {
    let end = check_reader_size_limit(reader, origin)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve(end as usize)
        .map_err(|e| audio_io(origin, format!("Input buffer allocation failed: {e}")))?;
    reader
        .take(MAX_FFMPEG_INPUT_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| audio_io(origin, e))?;
    if (bytes.len() as u64) > MAX_FFMPEG_INPUT_BYTES {
        return Err(audio_io(
            origin,
            format!("Input audio exceeds {MAX_FFMPEG_INPUT_BYTES} byte safety limit"),
        ));
    }
    Ok(bytes)
}

fn decode_with_symphonia(bytes: Vec<u8>, name: &Path) -> SymphoniaDecodeOutcome {
    let origin = name.display().to_string();
    let mut hint = Hint::new();
    if let Some(ext) = name.extension().and_then(|e| e.to_str())
        && !ext.is_empty()
    {
        hint.with_extension(ext);
    }
    let mss = MediaSourceStream::new(
        Box::new(io::Cursor::new(bytes)),
        MediaSourceStreamOptions::default(),
    );
    let Ok(mut format) = symphonia::default::get_probe().probe(
        &hint,
        mss,
        FormatOptions::default(),
        MetadataOptions::default(),
    ) else {
        return SymphoniaDecodeOutcome::Fallback;
    };

    let Some(track) = format.default_track(TrackType::Audio) else {
        return SymphoniaDecodeOutcome::Fallback;
    };
    let track_id = track.id;
    let Some(CodecParameters::Audio(audio_params)) = track.codec_params.clone() else {
        return SymphoniaDecodeOutcome::Fallback;
    };
    let Some(sample_rate) = audio_params.sample_rate.filter(|&sr| sr > 0) else {
        return SymphoniaDecodeOutcome::Fallback;
    };
    let Ok(mut decoder) = symphonia::default::get_codecs()
        .make_audio_decoder(&audio_params, &AudioDecoderOptions::default())
    else {
        return SymphoniaDecodeOutcome::Fallback;
    };

    let mut channels: Vec<Vec<f64>> = Vec::new();
    let mut packet_planes: Vec<Vec<f64>> = Vec::new();
    let mut total_samples: usize = 0;

    loop {
        let packet = match format.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            Err(SymphoniaError::IoError(err)) if err.kind() == io::ErrorKind::UnexpectedEof => {
                break;
            }
            Err(_) => return SymphoniaDecodeOutcome::Fallback,
        };
        if packet.track_id != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(buf) => buf,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(_) => return SymphoniaDecodeOutcome::Fallback,
        };
        if decoded.is_empty() {
            continue;
        }
        packet_planes.clear();
        GenericAudioBufferRef::copy_to_vecs_planar(&decoded, &mut packet_planes);
        let ch_count = packet_planes.len();
        if ch_count == 0 || ch_count > crate::MAX_WAV_CHANNELS {
            return SymphoniaDecodeOutcome::FatalSafety(audio_io(
                &origin,
                format!("Unsupported audio channel count: {ch_count}"),
            ));
        }
        if channels.is_empty() {
            channels.resize_with(ch_count, Vec::new);
        } else if channels.len() != ch_count {
            return SymphoniaDecodeOutcome::Fallback;
        }
        let packet_samples: usize = packet_planes.iter().map(Vec::len).sum();
        if total_samples.saturating_add(packet_samples) > crate::MAX_AUDIO_SAMPLES {
            return SymphoniaDecodeOutcome::FatalSafety(audio_io(
                &origin,
                format!(
                    "Audio exceeds maximum decoded sample limit ({} samples)",
                    crate::MAX_AUDIO_SAMPLES
                ),
            ));
        }
        total_samples += packet_samples;
        for (dst, src) in channels.iter_mut().zip(&packet_planes) {
            if let Err(err) = dst.try_reserve(src.len()) {
                return SymphoniaDecodeOutcome::FatalSafety(audio_io(
                    &origin,
                    format!("Audio decode buffer allocation failed: {err}"),
                ));
            }
            dst.extend(src.iter().map(|&s| if s.is_finite() { s } else { 0.0 }));
        }
    }

    if channels.is_empty() || channels[0].is_empty() {
        return SymphoniaDecodeOutcome::Fallback;
    }
    match AudioBuffer::from_channels(channels, sample_rate) {
        Ok(buf) => SymphoniaDecodeOutcome::Ok(buf),
        Err(err) => SymphoniaDecodeOutcome::FatalSafety(err),
    }
}

/// Maps a filename extension to a strict non-playlist FFmpeg demuxer name so
/// auto-probing cannot treat disguised `#EXTM3U` playlists as `hls`/`concat` inputs.
fn ffmpeg_demuxer_for_extension(name: &Path) -> Option<(&'static str, &'static str)> {
    let ext = name
        .extension()
        .and_then(|e| e.to_str())?
        .to_ascii_lowercase();
    match ext.as_str() {
        "wav" => Some(("wav", ".wav")),
        "flac" => Some(("flac", ".flac")),
        "mp3" => Some(("mp3", ".mp3")),
        "ogg" | "oga" | "opus" => Some(("ogg", ".ogg")),
        "m4a" | "mp4" | "mov" => Some(("mov", ".m4a")),
        "aac" => Some(("aac", ".aac")),
        "aif" | "aiff" => Some(("aiff", ".aiff")),
        "webm" | "mka" | "mkv" => Some(("matroska", ".mkv")),
        _ => None,
    }
}

/// Copies `reader` into a temporary file named with `name`'s sanitized extension,
/// decodes that to 32-bit float WAV with FFmpeg (explicit non-playlist demuxer,
/// bounded output size/duration, protocol whitelist, and timeout), and loads the result.
fn decode_with_ffmpeg<R: Read>(reader: &mut R, name: &Path) -> Result<AudioBuffer> {
    let origin = name.display().to_string();
    let (demuxer, safe_suffix) = ffmpeg_demuxer_for_extension(name).ok_or_else(|| {
        audio_io(
            &origin,
            "Unsupported audio format extension (playlist and unknown containers are rejected)",
        )
    })?;
    let mut source = tempfile::Builder::new()
        .prefix("forge_source_")
        .suffix(safe_suffix)
        .tempfile()?;
    let copied = io::copy(
        &mut reader.take(MAX_FFMPEG_INPUT_BYTES + 1),
        source.as_file_mut(),
    )?;
    if copied > MAX_FFMPEG_INPUT_BYTES {
        return Err(audio_io(
            &origin,
            format!("Input audio exceeds {MAX_FFMPEG_INPUT_BYTES} byte safety limit"),
        ));
    }
    source.as_file_mut().flush()?;
    let decoded = tempfile::Builder::new()
        .prefix("forge_decode_")
        .suffix(".wav")
        .tempfile()?;
    let mut child = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-f",
            demuxer,
            "-y",
            "-i",
            &source.path().to_string_lossy(),
            "-t",
            "7200",
            "-fs",
            "268435456",
            "-c:a",
            "pcm_f32le",
            &decoded.path().to_string_lossy(),
        ])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| audio_io(&origin, format!("Failed to invoke ffmpeg decoder: {e}")))?;

    match crate::wait_child_bounded_stderr(&mut child, FFMPEG_DECODE_TIMEOUT, 64 * 1024)
        .map_err(|e| audio_io(&origin, format!("ffmpeg wait failed: {e}")))?
    {
        crate::BoundedChildExit::TimedOut => {
            return Err(audio_io(
                &origin,
                format!(
                    "ffmpeg decoder timed out after {}s",
                    FFMPEG_DECODE_TIMEOUT.as_secs()
                ),
            ));
        }
        crate::BoundedChildExit::Exited { status, stderr } if !status.success() => {
            return Err(audio_io(&origin, String::from_utf8_lossy(&stderr).trim()));
        }
        crate::BoundedChildExit::Exited { .. } => {}
    }
    AudioBuffer::load_wav(decoded.path())
}

fn write_float<W: Write + Seek>(
    buf: &AudioBuffer,
    writer: &mut WavWriter<W>,
    origin: &str,
) -> Result<()> {
    for f in 0..buf.num_frames() {
        for ch in &buf.channels {
            let raw = ch.get(f).copied().unwrap_or(0.0);
            let s = if raw.is_finite() {
                raw.clamp(-1.0e6, 1.0e6) as f32
            } else {
                0.0_f32
            };
            writer.write_sample(s).map_err(|e| audio_io(origin, e))?;
        }
    }
    Ok(())
}

/// Integer PCM target: full-scale value and the clamp range of the quantized sample.
#[derive(Clone, Copy)]
struct IntFormat {
    scale: f64,
    min: f64,
    max: f64,
    narrow: bool,
}

const INT16: IntFormat = IntFormat {
    scale: 32767.0,
    min: -32768.0,
    max: 32767.0,
    narrow: true,
};

const INT24: IntFormat = IntFormat {
    scale: 8_388_607.0,
    min: -8_388_608.0,
    max: 8_388_607.0,
    narrow: false,
};

/// Deterministic xorshift PRNG for TPDF dither, so exports are reproducible.
struct Dither(u64);

impl Dither {
    fn next_uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let u = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (u >> 11) as f64 * (1.0 / ((1_u64 << 53) as f64)) - 0.5
    }
}

fn clean_unit(x: f64) -> f64 {
    if x.is_finite() {
        x.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Writes already-dithered/pre-quantized samples without adding another dither pass.
/// Uses the `2^(bits-1)` full-scale grid (`fmt.max + 1.0`) so codes quantized by the mastering
/// limiter round-trip bit-identically, and safely handles ragged channel slices.
fn write_rounded<W: Write + Seek>(
    buf: &AudioBuffer,
    writer: &mut WavWriter<W>,
    fmt: IntFormat,
    origin: &str,
) -> Result<()> {
    let full_scale = fmt.max + 1.0;
    for f in 0..buf.num_frames() {
        for ch in &buf.channels {
            let sample = ch.get(f).copied().unwrap_or(0.0);
            let scaled = clean_unit(sample) * full_scale;
            let q = scaled.round().clamp(fmt.min, fmt.max);
            if fmt.narrow {
                writer
                    .write_sample(q as i16)
                    .map_err(|e| audio_io(origin, e))?;
            } else {
                writer
                    .write_sample(q as i32)
                    .map_err(|e| audio_io(origin, e))?;
            }
        }
    }
    Ok(())
}

/// Writes TPDF-dithered, first-order error-shaped integer samples.
fn write_dithered<W: Write + Seek>(
    buf: &AudioBuffer,
    writer: &mut WavWriter<W>,
    fmt: IntFormat,
    origin: &str,
) -> Result<()> {
    let mut dither = Dither(0x9E37_79B9_7F4A_7C15);
    let mut err_state = vec![0.0_f64; buf.num_channels()];
    for f in 0..buf.num_frames() {
        for (ch, err_prev) in buf.channels.iter().zip(err_state.iter_mut()) {
            let raw = ch.get(f).copied().unwrap_or(0.0);
            let tpdf = dither.next_uniform() + dither.next_uniform();
            let shaped = clean_unit(raw) * fmt.scale - 0.5 * (*err_prev);
            let q = (shaped + tpdf).round().clamp(fmt.min, fmt.max);
            *err_prev = (q - shaped).clamp(-1.5, 1.5);
            let written = if fmt.narrow {
                writer.write_sample(q as i16)
            } else {
                writer.write_sample(q as i32)
            };
            written.map_err(|e| audio_io(origin, e))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn fixture() -> AudioBuffer {
        let left: Vec<f64> = (0..480)
            .map(|i| (f64::from(i) * 0.05).sin() * 0.5)
            .collect();
        let right: Vec<f64> = left.iter().map(|x| -x).collect();
        AudioBuffer::from_channels(vec![left, right], 48_000).expect("buffer")
    }

    #[test]
    fn writer_and_reader_round_trip_in_memory() {
        let buf = fixture();
        for bits in [16_u16, 24, 32] {
            let mut bytes = Cursor::new(Vec::new());
            buf.save_wav_to_writer(&mut bytes, bits, "memory")
                .expect("encode");
            let loaded = AudioBuffer::load_from_reader(
                Cursor::new(bytes.into_inner()),
                Path::new("memory.wav"),
            )
            .expect("decode");
            assert_eq!(loaded.sample_rate, 48_000);
            assert_eq!(loaded.num_channels(), 2);
            assert_eq!(loaded.num_frames(), 480);
            let max_err = buf.channels[0]
                .iter()
                .zip(&loaded.channels[0])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(max_err < 1e-3, "{bits}-bit error {max_err}");
        }
    }

    #[test]
    fn path_based_save_and_load_delegate_to_the_handle_versions() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("nested").join("out.wav");
        let buf = fixture();
        buf.save_wav(&path, 24).expect("save");

        let mut bytes = Cursor::new(Vec::new());
        buf.save_wav_to_writer(&mut bytes, 24, "memory")
            .expect("encode");
        assert_eq!(std::fs::read(&path).expect("read"), bytes.into_inner());

        let from_path = AudioBuffer::load(&path).expect("load");
        let file = std::fs::File::open(&path).expect("open");
        let from_handle = AudioBuffer::load_from_reader(file, &path).expect("load handle");
        assert_eq!(from_path.channels, from_handle.channels);
        assert_eq!(from_path.sample_rate, from_handle.sample_rate);
    }

    #[test]
    fn wav_reader_errors_name_the_origin() {
        let err = AudioBuffer::load_wav_from_reader(Cursor::new(b"not a wav".to_vec()), "x.wav")
            .expect_err("garbage");
        assert!(err.to_string().contains("x.wav"), "{err}");
    }

    #[test]
    fn save_wav_no_dither_preserves_prequantized_16_and_24_bit_codes() {
        for bits in [16_u16, 24_u16] {
            let full_scale = (1_u64 << (bits - 1)) as f64;
            let codes: [i32; 5] = [-1024, -1, 0, 1, 2047];
            let ch: Vec<f64> = codes.iter().map(|&c| (c as f64) / full_scale).collect();
            let buf = AudioBuffer::from_channels(vec![ch], 48_000).expect("buf");
            let mut bytes = Cursor::new(Vec::new());
            buf.save_wav_no_dither_to_writer(&mut bytes, bits, "mem")
                .expect("encode");
            let mut reader = hound::WavReader::new(Cursor::new(bytes.into_inner())).expect("read");
            let decoded: Vec<i32> = reader
                .samples::<i32>()
                .map(|s| s.expect("sample"))
                .collect();
            assert_eq!(decoded, codes, "codes changed for {bits}-bit no-dither WAV");
        }
    }

    #[test]
    fn load_from_reader_rejects_playlist_extensions_before_ffmpeg() {
        let playlist = Cursor::new(b"#EXTM3U\n#EXTINF:1,secret\n/etc/passwd\n".to_vec());
        let err = AudioBuffer::load_from_reader(playlist, Path::new("evil.m3u8"))
            .expect_err("playlist extension must be rejected");
        assert!(
            err.to_string()
                .contains("Unsupported audio format extension"),
            "{err}"
        );
    }

    #[test]
    fn symphonia_decodes_pcm_and_float_wav_pure_rust() {
        let buf = fixture();
        for bits in [16_u16, 32] {
            let mut bytes = Cursor::new(Vec::new());
            buf.save_wav_to_writer(&mut bytes, bits, "symphonia_test")
                .expect("encode wav");
            let SymphoniaDecodeOutcome::Ok(decoded) =
                decode_with_symphonia(bytes.into_inner(), Path::new("track.wav"))
            else {
                panic!("expected symphonia to decode {bits}-bit wav cleanly");
            };
            assert_eq!(decoded.sample_rate, 48_000);
            assert_eq!(decoded.num_channels(), 2);
            assert_eq!(decoded.num_frames(), 480);
            let max_err = buf.channels[0]
                .iter()
                .zip(&decoded.channels[0])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(max_err < 1e-3, "{bits}-bit symphonia error {max_err}");
        }

        assert!(matches!(
            decode_with_symphonia(b"not valid audio".to_vec(), Path::new("bad.flac")),
            SymphoniaDecodeOutcome::Fallback
        ));
    }
}
