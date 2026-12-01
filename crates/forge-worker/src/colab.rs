//! Remote Google Colab A100/L4 worker client (`notebooks/ForgeAudio_Colab_A100_Worker.ipynb`).
//!
//! Protocol: `POST {base_url}/api/v1/execute` with `{"task": ..., "payload": {...}}`.
//! Audio inputs are base64-encoded so the Colab GPU runtime needs no access to local paths.

use std::path::{Path, PathBuf};
use std::time::Duration;

use base64::Engine as _;
use forge_core::{ForgeError, Result, StemBundle};
use forge_dsp::BeatGridReport;
use serde_json::{Map, Value, json};

use crate::local_gpu::{
    MidiTranscribeResult, NeuralDenoiseResult, NeuralRestoreResult, QualityEvalResult,
    VocalRescueResult,
};
use crate::routing::SeparationConfig;

const MAX_COLAB_UPLOAD_BYTES: u64 = 256 * 1024 * 1024;
const MAX_COLAB_RESPONSE_BYTES: u64 = 320 * 1024 * 1024;
const MAX_COLAB_ARTIFACT_BYTES: usize = 128 * 1024 * 1024;
const MAX_COLAB_TOTAL_DECODED_BYTES: usize = 240 * 1024 * 1024;
const MAX_COLAB_WARNINGS: usize = 32;
const MAX_COLAB_STAGES: usize = 32;
const MAX_COLAB_DIAG_CHARS: usize = 256;

/// Neutralizes C0/C1 control characters and Unicode line/bidi controls and caps length for logs.
pub(crate) fn sanitize_diagnostic_text(raw: &str, max_chars: usize) -> String {
    let mut out = String::with_capacity(raw.len().min(max_chars));
    let mut count = 0_usize;
    let mut truncated = false;
    for ch in raw.chars() {
        let is_unsafe = ch.is_control()
            || matches!(
                ch,
                '\u{0085}'
                    | '\u{2028}'
                    | '\u{2029}'
                    | '\u{202A}'..='\u{202E}'
                    | '\u{2066}'..='\u{2069}'
            );
        if is_unsafe {
            for esc in ch.escape_default() {
                if count >= max_chars {
                    truncated = true;
                    break;
                }
                out.push(esc);
                count += 1;
            }
        } else if count < max_chars {
            out.push(ch);
            count += 1;
        } else {
            truncated = true;
        }
        if truncated {
            break;
        }
    }
    if truncated {
        out.push_str(" [truncated]");
    }
    out
}

fn is_blocked_private_or_metadata_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => {
            let octets = v4.octets();
            let cgnat = octets[0] == 100 && (64..=127).contains(&octets[1]);
            v4.is_private()
                || v4.is_link_local()
                || v4.is_unspecified()
                || v4.is_broadcast()
                || v4.is_multicast()
                || cgnat
        }
        std::net::IpAddr::V6(v6) => {
            if let Some(mapped) = v6.to_ipv4_mapped() {
                return !mapped.is_loopback()
                    && is_blocked_private_or_metadata_ip(std::net::IpAddr::V4(mapped));
            }
            let seg0 = v6.segments()[0];
            let ula = (seg0 & 0xfe00) == 0xfc00;
            let link_local = (seg0 & 0xffc0) == 0xfe80;
            v6.is_unspecified() || v6.is_multicast() || ula || link_local
        }
    }
}

fn validate_colab_url(base_url: &str) -> Result<reqwest::Url> {
    let trimmed = base_url.trim();
    let url = reqwest::Url::parse(trimmed).map_err(|e| {
        ForgeError::WorkerError(format!(
            "FORGE_COLAB_WORKER_URL is not a valid URL ('{trimmed}'): {e}"
        ))
    })?;
    if !url.username().is_empty() || url.password().is_some() {
        return Err(ForgeError::WorkerError(
            "FORGE_COLAB_WORKER_URL must not embed userinfo credentials".to_string(),
        ));
    }
    let parsed_ip = url.host_str().and_then(|h| {
        h.trim_matches(|c| c == '[' || c == ']')
            .parse::<std::net::IpAddr>()
            .ok()
    });
    if let Some(ip) = parsed_ip
        && !ip.is_loopback()
        && is_blocked_private_or_metadata_ip(ip)
    {
        return Err(ForgeError::WorkerError(
            "FORGE_COLAB_WORKER_URL must not target private, link-local, or metadata IP addresses"
                .to_string(),
        ));
    }
    let loopback =
        matches!(url.host_str(), Some("localhost")) || parsed_ip.is_some_and(|ip| ip.is_loopback());
    if url.scheme() == "https" || (url.scheme() == "http" && loopback) {
        return Ok(url);
    }
    Err(ForgeError::WorkerError(format!(
        "FORGE_COLAB_WORKER_URL must use https:// (or localhost http:// for local testing), got '{trimmed}'"
    )))
}

fn encode_audio_file(path: &Path) -> Result<(String, String)> {
    let meta = std::fs::metadata(path)?;
    if meta.len() > MAX_COLAB_UPLOAD_BYTES {
        return Err(ForgeError::WorkerError(format!(
            "Input audio ({} bytes) exceeds Colab upload cap ({MAX_COLAB_UPLOAD_BYTES} bytes)",
            meta.len()
        )));
    }
    let bytes = std::fs::read(path)?;
    let filename = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "input.wav".to_string());
    Ok((
        filename,
        base64::engine::general_purpose::STANDARD.encode(bytes),
    ))
}

fn execute_task_with_audio(
    base_url: &str,
    task: &str,
    input_path: &Path,
    mut payload: Map<String, Value>,
    timeout: Duration,
) -> Result<Value> {
    validate_colab_url(base_url)?;
    let (filename, audio_b64) = encode_audio_file(input_path)?;
    payload.insert("filename".to_string(), json!(filename));
    payload.insert("audio_b64".to_string(), json!(audio_b64));
    let body = json!({
        "task": task,
        "payload": Value::Object(payload),
    });
    let url = format!("{}/api/v1/execute", base_url.trim_end_matches('/'));
    let reply = post_json_blocking(&url, &body, timeout)?;
    if reply.get("ok").and_then(Value::as_bool) != Some(true) {
        let detail = reply.get("error").or_else(|| reply.get("detail"));
        let msg = detail.map_or_else(|| reply.to_string(), Value::to_string);
        return Err(ForgeError::WorkerError(format!(
            "Colab worker reported failure: {}",
            sanitize_diagnostic_text(&msg, MAX_COLAB_DIAG_CHARS)
        )));
    }
    Ok(reply)
}

fn validate_decoded_artifact_header(bytes: &[u8], out_path: &Path, label: &str) -> Result<()> {
    let ext = out_path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    match ext.as_deref() {
        Some("wav") if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" => {
            Err(ForgeError::WorkerError(format!(
                "Colab {label} failed RIFF/WAVE header validation"
            )))
        }
        Some("mid" | "midi") if bytes.len() < 4 || &bytes[0..4] != b"MThd" => Err(
            ForgeError::WorkerError(format!("Colab {label} failed MThd MIDI header validation")),
        ),
        _ => Ok(()),
    }
}

fn create_staging_artifact_file(out_path: &Path) -> Result<tempfile::NamedTempFile> {
    let parent = out_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    Ok(tempfile::NamedTempFile::new_in(parent)?)
}

fn decode_b64_to_path_bounded(
    b64: &str,
    out_path: &Path,
    label: &str,
    remaining_budget: &mut usize,
) -> Result<PathBuf> {
    let max_allowed = MAX_COLAB_ARTIFACT_BYTES.min(*remaining_budget);
    let max_encoded = (max_allowed / 3).saturating_add(1).saturating_mul(4);
    if b64.len() > max_encoded {
        return Err(ForgeError::WorkerError(format!(
            "Colab {label} encoded size ({} bytes) exceeds decoded budget ({max_allowed} bytes)",
            b64.len()
        )));
    }
    let mut tmp = create_staging_artifact_file(out_path)?;
    let mut scratch = Vec::with_capacity(49_152);
    let mut header = [0_u8; 12];
    let mut header_len = 0_usize;
    let mut decoded_total = 0_usize;
    for chunk in b64.as_bytes().chunks(65_536) {
        scratch.clear();
        base64::engine::general_purpose::STANDARD
            .decode_vec(chunk, &mut scratch)
            .map_err(|e| ForgeError::WorkerError(format!("Colab {label} is not base64: {e}")))?;
        decoded_total = decoded_total.saturating_add(scratch.len());
        if decoded_total > max_allowed {
            return Err(ForgeError::WorkerError(format!(
                "Colab {label} exceeds decoded byte budget ({max_allowed} bytes)"
            )));
        }
        if header_len < header.len() {
            let take = (header.len() - header_len).min(scratch.len());
            header[header_len..header_len + take].copy_from_slice(&scratch[..take]);
            header_len += take;
        }
        std::io::Write::write_all(&mut tmp, &scratch)?;
    }
    validate_decoded_artifact_header(&header[..header_len], out_path, label)?;
    std::io::Write::flush(&mut tmp)?;
    *remaining_budget = remaining_budget.saturating_sub(decoded_total);
    tmp.persist(out_path)
        .map_err(|e| ForgeError::WorkerError(format!("Failed saving {label}: {}", e.error)))?;
    Ok(out_path.to_path_buf())
}

#[cfg(test)]
fn decode_b64_to_path(b64: &str, out_path: &Path, label: &str) -> Result<PathBuf> {
    let mut budget = MAX_COLAB_TOTAL_DECODED_BYTES;
    decode_b64_to_path_bounded(b64, out_path, label, &mut budget)
}

fn extract_warnings(reply: &Value) -> Vec<String> {
    reply
        .pointer("/data/warnings")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .take(MAX_COLAB_WARNINGS)
                .filter_map(|v| {
                    v.as_str()
                        .map(|s| sanitize_diagnostic_text(s, MAX_COLAB_DIAG_CHARS))
                })
                .collect()
        })
        .unwrap_or_default()
}

fn file_stem_safe(path: &Path) -> String {
    let cleaned: String = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "audio".to_string())
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches(['.', '_']);
    if trimmed.is_empty() {
        "audio".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Uploads `input_path` to the Colab worker with full `SeparationConfig` flags and writes returned stems.
pub(crate) fn separate(
    base_url: &str,
    input_path: &Path,
    output_dir: &Path,
    config: &SeparationConfig,
) -> Result<(StemBundle, Vec<String>)> {
    let mut payload = Map::new();
    for (k, v) in [
        ("stems", json!(config.stems)),
        ("quality", json!(config.quality.as_str())),
        ("dereverb", json!(config.dereverb)),
        ("dereverb_echo", json!(config.dereverb_echo)),
        ("debleed", json!(config.debleed)),
        ("de_aspiration", json!(config.de_aspiration)),
        ("drum_sep", json!(config.drum_sep)),
        ("split_lead_backing", json!(config.split_lead_backing)),
        ("split_male_female", json!(config.split_male_female)),
        ("split_guitar", json!(config.split_guitar)),
        ("split_orchestral", json!(config.split_orchestral)),
        ("split_crowd", json!(config.split_crowd)),
        ("restore", json!(config.restore)),
    ] {
        payload.insert(k.to_string(), v);
    }
    let mut reply = execute_task_with_audio(
        base_url,
        "separate_stems",
        input_path,
        payload,
        config.http_timeout,
    )?;
    let warnings = extract_warnings(&reply);
    let bundle = write_stems(&mut reply, output_dir)?;
    Ok((bundle, warnings))
}

fn decode_audio_task_reply(
    reply: &mut Value,
    default_backend: &str,
    out_path: PathBuf,
    label: &str,
    task_name: &str,
) -> Result<(PathBuf, String)> {
    let backend = reply
        .pointer("/data/backend")
        .and_then(Value::as_str)
        .map_or_else(
            || default_backend.to_string(),
            |s| sanitize_diagnostic_text(s, 128),
        );
    let Some(Value::String(b64)) = reply
        .pointer_mut("/data")
        .and_then(Value::as_object_mut)
        .and_then(|d| d.remove("audio_b64"))
    else {
        return Err(ForgeError::WorkerError(format!(
            "Colab {task_name} reply missing data.audio_b64"
        )));
    };
    let mut budget = MAX_COLAB_TOTAL_DECODED_BYTES;
    let path = decode_b64_to_path_bounded(&b64, &out_path, label, &mut budget)?;
    Ok((path, backend))
}

pub(crate) fn denoise(
    base_url: &str,
    input_path: &Path,
    output_dir: &Path,
    backend: &str,
    attenuation_limit_db: Option<f64>,
    timeout: Duration,
) -> Result<NeuralDenoiseResult> {
    let mut payload = Map::new();
    payload.insert("backend".to_string(), json!(backend));
    if let Some(lim) = attenuation_limit_db {
        payload.insert("attenuation_limit_db".to_string(), json!(lim));
    }
    let mut reply = execute_task_with_audio(base_url, "denoise", input_path, payload, timeout)?;
    let out_path = output_dir.join(format!("{}_denoised.wav", file_stem_safe(input_path)));
    let (denoised, used_backend) =
        decode_audio_task_reply(&mut reply, backend, out_path, "denoised audio", "denoise")?;
    Ok(NeuralDenoiseResult {
        denoised,
        backend: used_backend,
    })
}

pub(crate) fn transcribe(
    base_url: &str,
    input_path: &Path,
    output_dir: &Path,
    timeout: Duration,
) -> Result<MidiTranscribeResult> {
    let mut reply =
        execute_task_with_audio(base_url, "transcribe", input_path, Map::new(), timeout)?;
    let Some(Value::String(b64)) = reply
        .pointer_mut("/data")
        .and_then(Value::as_object_mut)
        .and_then(|d| d.remove("midi_b64"))
    else {
        return Err(ForgeError::WorkerError(
            "Colab transcribe reply missing data.midi_b64".into(),
        ));
    };
    let out_path = output_dir.join(format!("{}_basic_pitch.mid", file_stem_safe(input_path)));
    let mut budget = MAX_COLAB_TOTAL_DECODED_BYTES;
    Ok(MidiTranscribeResult {
        midi: decode_b64_to_path_bounded(&b64, &out_path, "MIDI", &mut budget)?,
    })
}

pub(crate) fn restore(
    base_url: &str,
    input_path: &Path,
    output_dir: &Path,
    backend: &str,
    prompt: Option<&str>,
    chunk_secs: Option<f64>,
    timeout: Duration,
) -> Result<NeuralRestoreResult> {
    let mut payload = Map::new();
    payload.insert("backend".to_string(), json!(backend));
    if let Some(p) = prompt {
        payload.insert("prompt".to_string(), json!(p));
    }
    if let Some(cs) = chunk_secs {
        payload.insert("chunk_secs".to_string(), json!(cs));
    }
    let mut reply = execute_task_with_audio(base_url, "restore", input_path, payload, timeout)?;
    let out_path = output_dir.join(format!("{}_restored.wav", file_stem_safe(input_path)));
    let warnings = extract_warnings(&reply);
    let (restored, used_backend) =
        decode_audio_task_reply(&mut reply, backend, out_path, "restored audio", "restore")?;
    Ok(NeuralRestoreResult {
        restored,
        backend: used_backend,
        warnings,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn vocal_rescue(
    base_url: &str,
    input_path: &Path,
    output_dir: &Path,
    backend: &str,
    reference_voice: Option<&Path>,
    dereverb: bool,
    de_aspiration: bool,
    timeout: Duration,
) -> Result<VocalRescueResult> {
    let mut payload = Map::new();
    payload.insert("backend".to_string(), json!(backend));
    payload.insert("dereverb".to_string(), json!(dereverb));
    payload.insert("de_aspiration".to_string(), json!(de_aspiration));
    if let Some(ref_path) = reference_voice {
        let (ref_name, ref_b64) = encode_audio_file(ref_path)?;
        payload.insert("reference_filename".to_string(), json!(ref_name));
        payload.insert("reference_voice_b64".to_string(), json!(ref_b64));
    }
    let mut reply =
        execute_task_with_audio(base_url, "vocal_rescue", input_path, payload, timeout)?;
    let out_path = output_dir.join(format!("{}_vocal_rescued.wav", file_stem_safe(input_path)));
    let stages = reply
        .pointer("/data/stages")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .take(MAX_COLAB_STAGES)
                .filter_map(|v| {
                    v.as_str()
                        .map(|s| sanitize_diagnostic_text(s, MAX_COLAB_DIAG_CHARS))
                })
                .collect()
        })
        .unwrap_or_default();
    let warnings = extract_warnings(&reply);
    let (rescued, used_backend) = decode_audio_task_reply(
        &mut reply,
        backend,
        out_path,
        "rescued vocal",
        "vocal_rescue",
    )?;
    Ok(VocalRescueResult {
        rescued,
        backend: used_backend,
        stages,
        warnings,
    })
}

pub(crate) fn beat_track(
    base_url: &str,
    input_path: &Path,
    backend: &str,
    timeout: Duration,
) -> Result<BeatGridReport> {
    let mut payload = Map::new();
    payload.insert("backend".to_string(), json!(backend));
    let reply = execute_task_with_audio(base_url, "beat_track", input_path, payload, timeout)?;
    let data = reply
        .get("data")
        .cloned()
        .ok_or_else(|| ForgeError::WorkerError("Colab beat_track reply missing data".into()))?;
    serde_json::from_value(data)
        .map_err(|e| ForgeError::WorkerError(format!("Invalid Colab beat_track data: {e}")))
}

pub(crate) fn evaluate_quality(
    base_url: &str,
    input_path: &Path,
    reference_path: Option<&Path>,
    vocal: bool,
    backend: &str,
    timeout: Duration,
) -> Result<QualityEvalResult> {
    let mut payload = Map::new();
    payload.insert("backend".to_string(), json!(backend));
    payload.insert("vocal".to_string(), json!(vocal));
    if let Some(ref_path) = reference_path {
        let (ref_name, ref_b64) = encode_audio_file(ref_path)?;
        payload.insert("reference_filename".to_string(), json!(ref_name));
        payload.insert("reference_b64".to_string(), json!(ref_b64));
    }
    let reply =
        execute_task_with_audio(base_url, "evaluate_quality", input_path, payload, timeout)?;
    let data = reply.get("data").cloned().ok_or_else(|| {
        ForgeError::WorkerError("Colab evaluate_quality reply missing data".into())
    })?;
    serde_json::from_value(data)
        .map_err(|e| ForgeError::WorkerError(format!("Invalid Colab evaluate_quality data: {e}")))
}

/// Sends the request on a private current-thread runtime in its own thread, so this works
/// both from plain threads (forge-mcp) and from inside a Tokio runtime (forge-cli).
fn post_json_blocking(url: &str, body: &Value, timeout: Duration) -> Result<Value> {
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|e| ForgeError::WorkerError(format!("Tokio runtime failed: {e}")))?;
                rt.block_on(post_json(url, body, timeout))
            })
            .join()
            .unwrap_or_else(|_| Err(ForgeError::WorkerError("Colab request panicked".into())))
    })
}

async fn stream_bounded_colab_response(
    url: &str,
    mut resp: reqwest::Response,
) -> Result<(reqwest::StatusCode, std::fs::File, Vec<u8>)> {
    let status = resp.status();
    if let Some(len) = resp.content_length()
        && len > MAX_COLAB_RESPONSE_BYTES
    {
        return Err(ForgeError::WorkerError(format!(
            "Colab response ({len} bytes) exceeds safety limit ({MAX_COLAB_RESPONSE_BYTES} bytes)"
        )));
    }
    let mut tmp = tempfile::tempfile()?;
    let mut total_bytes = 0_u64;
    let mut preview_bytes = Vec::<u8>::new();
    while let Some(chunk) = resp.chunk().await.map_err(|e| {
        ForgeError::WorkerError(format!(
            "Colab response from {url} was cut off: {}",
            sanitize_diagnostic_text(&e.to_string(), MAX_COLAB_DIAG_CHARS)
        ))
    })? {
        total_bytes = total_bytes.saturating_add(chunk.len() as u64);
        if total_bytes > MAX_COLAB_RESPONSE_BYTES {
            return Err(ForgeError::WorkerError(format!(
                "Colab response exceeded safety limit ({MAX_COLAB_RESPONSE_BYTES} bytes)"
            )));
        }
        if status.is_success() {
            std::io::Write::write_all(&mut tmp, &chunk)?;
        } else if preview_bytes.len() < 1024 {
            let take = (1024 - preview_bytes.len()).min(chunk.len());
            preview_bytes.extend_from_slice(&chunk[..take]);
        }
    }
    Ok((status, tmp, preview_bytes))
}

async fn post_json(url: &str, body: &Value, timeout: Duration) -> Result<Value> {
    let client = reqwest::Client::builder()
        .timeout(timeout)
        .connect_timeout(timeout.min(Duration::from_secs(30)))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|e| ForgeError::WorkerError(format!("HTTP client init failed: {e}")))?;
    let mut req = client.post(url).json(body);
    if let Ok(token) = std::env::var("FORGE_COLAB_API_TOKEN")
        && !token.trim().is_empty()
    {
        req = req.bearer_auth(token.trim());
    }
    let resp = req.send().await.map_err(|e| {
        let kind = if e.is_timeout() {
            "timed out"
        } else {
            "failed"
        };
        ForgeError::WorkerError(format!(
            "Colab request to {url} {kind}: {}",
            sanitize_diagnostic_text(&e.to_string(), MAX_COLAB_DIAG_CHARS)
        ))
    })?;
    let (status, mut tmp, preview_bytes) = stream_bounded_colab_response(url, resp).await?;
    if !status.is_success() {
        let preview = String::from_utf8_lossy(&preview_bytes);
        return Err(ForgeError::WorkerError(format!(
            "Colab worker returned HTTP {status}: {}",
            sanitize_diagnostic_text(&preview, MAX_COLAB_DIAG_CHARS)
        )));
    }
    std::io::Seek::seek(&mut tmp, std::io::SeekFrom::Start(0))?;
    serde_json::from_reader(std::io::BufReader::new(tmp)).map_err(|e| {
        ForgeError::WorkerError(format!(
            "Colab worker sent invalid JSON: {}",
            sanitize_diagnostic_text(&e.to_string(), MAX_COLAB_DIAG_CHARS)
        ))
    })
}

/// Decodes up to 23 `data.stems` entries from a worker reply into `output_dir/colab_<stem>.wav`.
fn write_stems(reply: &mut Value, output_dir: &Path) -> Result<StemBundle> {
    let mut stems = reply
        .pointer_mut("/data/stems")
        .and_then(Value::as_object_mut)
        .map(std::mem::take);
    let mut remaining_budget = MAX_COLAB_TOTAL_DECODED_BYTES;
    let mut bundle = StemBundle::default();
    let slots: [(&str, &mut Option<PathBuf>); 23] = [
        ("vocals", &mut bundle.vocals),
        ("lead_vocals", &mut bundle.lead_vocals),
        ("backing_vocals", &mut bundle.backing_vocals),
        ("male_vocals", &mut bundle.male_vocals),
        ("female_vocals", &mut bundle.female_vocals),
        ("vocal_reverb", &mut bundle.vocal_reverb),
        ("drums", &mut bundle.drums),
        ("bass", &mut bundle.bass),
        ("guitar", &mut bundle.guitar),
        ("electric_guitar", &mut bundle.electric_guitar),
        ("acoustic_guitar", &mut bundle.acoustic_guitar),
        ("keys", &mut bundle.keys),
        ("strings", &mut bundle.strings),
        ("brass", &mut bundle.brass),
        ("wind", &mut bundle.wind),
        ("synth", &mut bundle.synth),
        ("crowd", &mut bundle.crowd),
        ("other", &mut bundle.other),
        ("kick", &mut bundle.kick),
        ("snare", &mut bundle.snare),
        ("toms", &mut bundle.toms),
        ("hihat", &mut bundle.hihat),
        ("cymbals", &mut bundle.cymbals),
    ];
    for (key, slot) in slots {
        let Some(Value::String(b64)) = stems.as_mut().and_then(|s| s.remove(key)) else {
            continue;
        };
        let path = output_dir.join(format!("colab_{key}.wav"));
        *slot = Some(decode_b64_to_path_bounded(
            &b64,
            &path,
            &format!("stem '{key}'"),
            &mut remaining_budget,
        )?);
    }
    Ok(bundle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_colab_url_rejects_host_confusion_and_allows_https_or_loopback() {
        for bad in [
            "http://localhost.evil.com",
            "http://127.0.0.1.nip.io",
            "http://localhost@169.254.169.254",
            "https://user:pass@example.com",
            "http://example.com",
            "ftp://example.com",
        ] {
            assert!(
                validate_colab_url(bad).is_err(),
                "must reject unsafe URL '{bad}'"
            );
        }
        for good in [
            "https://abc123.ngrok-free.app",
            "http://localhost:8000",
            "http://127.0.0.1:8000/",
            "http://[::1]:8000",
        ] {
            assert!(
                validate_colab_url(good).is_ok(),
                "must allow valid URL '{good}'"
            );
        }
    }

    #[test]
    fn separate_forwards_flags_and_decodes_23_stem_slots() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let dir = tempfile::tempdir().unwrap();
        let inp = dir.path().join("song.wav");
        let out_dir = dir.path().join("stems");
        std::fs::write(&inp, b"RIFFdemo").unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let captured = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
        let captured_srv = std::sync::Arc::clone(&captured);
        let handle = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = Vec::new();
            let mut chunk = [0_u8; 4096];
            loop {
                let n = stream.read(&mut chunk).unwrap_or(0);
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
                let txt = String::from_utf8_lossy(&buf);
                if let Some(hdr_end) = txt.find("\r\n\r\n") {
                    let body_start = hdr_end + 4;
                    let content_len = txt[..hdr_end]
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            k.trim()
                                .eq_ignore_ascii_case("content-length")
                                .then(|| v.trim().parse::<usize>().ok())
                                .flatten()
                        })
                        .unwrap_or(0);
                    if buf.len() >= body_start + content_len {
                        *captured_srv.lock().unwrap() =
                            String::from_utf8_lossy(&buf[body_start..body_start + content_len])
                                .into_owned();
                        break;
                    }
                }
            }
            let stem_b64 =
                base64::engine::general_purpose::STANDARD.encode(b"RIFF\x24\x00\x00\x00WAVEfmt ");
            let resp_body = json!({
                "ok": true,
                "data": {
                    "warnings": ["sub-split notice"],
                    "stems": {
                        "vocals": stem_b64,
                        "lead_vocals": stem_b64,
                        "strings": stem_b64,
                        "cymbals": stem_b64,
                        "other": stem_b64
                    }
                }
            })
            .to_string();
            let reply = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                resp_body.len(),
                resp_body
            );
            stream.write_all(reply.as_bytes()).unwrap();
        });

        let cfg = SeparationConfig {
            debleed: true,
            de_aspiration: true,
            dereverb_echo: true,
            http_timeout: Duration::from_secs(5),
            ..SeparationConfig::default()
        };
        let url = format!("http://127.0.0.1:{}", addr.port());
        let (bundle, warnings) = separate(&url, &inp, &out_dir, &cfg).expect("colab separate");
        handle.join().unwrap();

        let sent: Value = serde_json::from_str(&captured.lock().unwrap()).unwrap();
        assert_eq!(sent["task"], "separate_stems");
        assert_eq!(sent["payload"]["debleed"], true);
        assert_eq!(sent["payload"]["de_aspiration"], true);
        assert_eq!(sent["payload"]["dereverb_echo"], true);
        assert_eq!(warnings, vec!["sub-split notice".to_string()]);
        assert!(bundle.vocals.as_ref().unwrap().is_file());
        assert!(bundle.lead_vocals.as_ref().unwrap().is_file());
        assert!(bundle.strings.as_ref().unwrap().is_file());
        assert!(bundle.cymbals.as_ref().unwrap().is_file());
        assert!(bundle.other.as_ref().unwrap().is_file());
    }

    #[test]
    fn validate_colab_url_blocks_private_link_local_and_metadata_ips() {
        for blocked in [
            "https://169.254.169.254/latest/meta-data",
            "https://10.0.0.1:8000",
            "https://192.168.1.5:8000",
            "https://172.16.0.1:8000",
            "https://100.64.0.1:8000",
            "https://[fe80::1]:8000",
            "https://[fc00::1]:8000",
            "https://[::ffff:169.254.169.254]:8000",
        ] {
            assert!(
                validate_colab_url(blocked).is_err(),
                "must reject SSRF target '{blocked}'"
            );
        }
    }

    #[test]
    fn decode_b64_to_path_validates_wav_and_midi_magic_headers() {
        let dir = tempfile::tempdir().unwrap();
        let bad_wav_b64 = base64::engine::general_purpose::STANDARD.encode(b"NOT_A_WAV_FILE");
        assert!(
            decode_b64_to_path(&bad_wav_b64, &dir.path().join("bad.wav"), "stem").is_err(),
            "corrupt .wav payload must be rejected"
        );

        let bad_mid_b64 = base64::engine::general_purpose::STANDARD.encode(b"NO_MIDI_HEADER");
        assert!(
            decode_b64_to_path(&bad_mid_b64, &dir.path().join("bad.mid"), "midi").is_err(),
            "corrupt .mid payload must be rejected"
        );

        let good_mid_b64 =
            base64::engine::general_purpose::STANDARD.encode(b"MThd\x00\x00\x00\x06");
        let saved_mid = decode_b64_to_path(&good_mid_b64, &dir.path().join("ok.mid"), "midi")
            .expect("valid MThd header should pass");
        assert!(saved_mid.is_file());
    }

    #[test]
    fn decode_b64_to_path_enforces_per_artifact_and_aggregate_budgets() {
        let dir = tempfile::tempdir().unwrap();
        let good_wav =
            base64::engine::general_purpose::STANDARD.encode(b"RIFF\x24\x00\x00\x00WAVEfmt ");
        let mut small_budget = 8_usize;
        let err = decode_b64_to_path_bounded(
            &good_wav,
            &dir.path().join("over.wav"),
            "stem",
            &mut small_budget,
        )
        .unwrap_err();
        assert!(err.to_string().contains("budget"), "{err}");
        assert!(!dir.path().join("over.wav").exists());

        let mut exact_budget = 16_usize;
        let saved = decode_b64_to_path_bounded(
            &good_wav,
            &dir.path().join("fit.wav"),
            "stem",
            &mut exact_budget,
        )
        .expect("exact 16-byte WAV should pass");
        assert!(saved.is_file());
        assert_eq!(exact_budget, 0);
    }

    #[test]
    fn sanitize_diagnostic_text_neutralizes_controls_and_truncates() {
        let dirty = "ok\r\nforged: line\x1b[31mred\u{2028}next\u{202E}bidi";
        let clean = sanitize_diagnostic_text(dirty, 128);
        assert!(!clean.chars().any(|c| c.is_control()), "{clean:?}");
        assert!(!clean.contains('\u{2028}') && !clean.contains('\u{202E}'));
        assert!(clean.contains("\\r\\n"), "{clean:?}");
        assert!(clean.contains("\\u{1b}"), "{clean:?}");

        let clipped = sanitize_diagnostic_text("abcdef", 4);
        assert_eq!(clipped, "abcd [truncated]");
    }

    #[test]
    fn extract_warnings_caps_count_and_sanitizes_control_chars() {
        let mut items = Vec::new();
        for i in 0..(MAX_COLAB_WARNINGS + 5) {
            items.push(json!(format!("w{i}\n\x1b[0m")));
        }
        let reply = json!({ "data": { "warnings": items } });
        let out = extract_warnings(&reply);
        assert_eq!(out.len(), MAX_COLAB_WARNINGS);
        assert!(out[0].contains("\\n\\u{1b}"), "{out:?}");
    }
}
