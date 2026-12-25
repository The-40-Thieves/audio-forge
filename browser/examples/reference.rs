// Cross-target reference for the browser smoke test. Use exact, representable PCM.
use forge_core::AudioBuffer;
use forge_dsp::loudness_limiter::normalize_and_limit;
use std::io::{self, Write};
fn main() {
    let mut pcm = AudioBuffer::new(2, 48000, 48000).unwrap();
    for i in 0..48000 {
        pcm.channels[0][i] = [0.85f32, 0.85, -0.85, -0.85][i % 4] as f64;
        pcm.channels[1][i] = if i == 23999 { 1.0 } else { 0.03125 };
    }
    let out = normalize_and_limit(&pcm, -14., -1.).unwrap();
    let mut writer = io::BufWriter::new(io::stdout());
    for v in out.channels.iter().flatten() {
        writer.write_all(&(*v as f32).to_le_bytes()).unwrap();
    }
}
