//! Offline planar PCM bridge. Allocate only on a dedicated worker, never the audio thread.
use forge_core::AudioBuffer;
use forge_dsp::loudness_limiter::normalize_and_limit;
use std::cell::RefCell;

#[derive(Default)]
struct Session {
    pcm: Vec<f32>,
    frames: usize,
    rate: u32,
}
thread_local! { static SESSION: RefCell<Session> = RefCell::new(Session::default()); }

// SAFETY: This standalone WebAssembly module owns this export name.
#[cfg_attr(
    target_arch = "wasm32",
    expect(unsafe_code, reason = "fixed WebAssembly ABI")
)]
#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
pub extern "C" fn reset() {
    SESSION.with_borrow_mut(|s| *s = Session::default());
}

// SAFETY: This standalone WebAssembly module owns this export name.
#[cfg_attr(
    target_arch = "wasm32",
    expect(unsafe_code, reason = "fixed WebAssembly ABI")
)]
#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
pub extern "C" fn prepare(rate: u32, channels: usize, frames: usize) -> *mut f32 {
    reset();
    if !matches!(rate, 44100 | 48000)
        || !(1..=2).contains(&channels)
        || !(rate as usize / 2..=rate as usize * 30).contains(&frames)
    {
        return std::ptr::null_mut();
    }
    SESSION.with_borrow_mut(|s| {
        s.pcm.resize(frames * channels, 0.0);
        s.frames = frames;
        s.rate = rate;
        s.pcm.as_mut_ptr()
    })
}

// SAFETY: This standalone WebAssembly module owns this export name.
#[cfg_attr(
    target_arch = "wasm32",
    expect(unsafe_code, reason = "fixed WebAssembly ABI")
)]
#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
pub extern "C" fn master(target: f64, ceiling: f64) -> i32 {
    SESSION.with_borrow_mut(|s| {
        if s.frames == 0 || !(-30.0..=-8.0).contains(&target) || !(-6.0..=-0.1).contains(&ceiling) {
            return 1;
        }
        if s.pcm.iter().any(|v| !v.is_finite() || v.abs() > 8.0) {
            return 2;
        }
        let input = AudioBuffer {
            sample_rate: s.rate,
            channels: s
                .pcm
                .chunks_exact(s.frames)
                .map(|ch| ch.iter().copied().map(f64::from).collect())
                .collect(),
        };
        let Ok(out) = normalize_and_limit(&input, target, ceiling) else {
            return 3;
        };
        for (v, sample) in s.pcm.iter_mut().zip(out.channels.iter().flatten()) {
            *v = *sample as f32;
        }
        0
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounds_and_reset() {
        assert!(prepare(48000, 3, 24000).is_null());
        assert!(prepare(44100, 1, 44100 * 30 + 1).is_null());
        assert!(!prepare(44100, 1, 44100).is_null());
        SESSION.with_borrow_mut(|s| s.pcm[0] = f32::NAN);
        assert_eq!(master(-14., -1.), 2);
        reset();
        assert_eq!(master(-14., -1.), 1);
    }
}
