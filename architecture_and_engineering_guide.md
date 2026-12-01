---
title: "ForgeAudio (audio-forge) — Complete Architecture, DSP Mathematics & Engineering Guide"
---
**Repository:** [`https://github.com/The-40-Thieves/audio-forge`](https://github.com/The-40-Thieves/audio-forge)  
**License:** Apache-2.0  
**Language & Stack:** Rust 2024 Edition (Workspace Crates) + `nih-plug` / `nih_plug_egui` (11 VST3 & CLAP Plugins) + 9 REAPER 7.82 EEL2 `JSFX` Effects & `.RPP` Engine + Hybrid GPU Sidecar (`uv` + `pytorch-cu130` / Google Colab A100 / Google Lyria 3.5)

---

## Table of Contents

1. [System Architecture Overview](#1-system-architecture-overview)
2. [Workspace Crate-by-Crate Breakdown](#2-workspace-crate-by-crate-breakdown)
   - [2.1 `forge-core` — 64-Bit Planar Audio Engine, TPDF Dither & Telemetry Contracts](#21-forge-core--64-bit-planar-audio-engine-tpdf-dither--telemetry-contracts)
   - [2.2 `forge-dsp` — Offline & Real-Time Zero-Allocation Studio DSP Kernels](#22-forge-dsp--offline--real-time-zero-allocation-studio-dsp-kernels)
   - [2.3 `forge-vocal` — YIN F0 Pitch Tracker, Sibilant Bypass & Levinson-Durbin LPC Formant Shifter](#23-forge-vocal--yin-f0-pitch-tracker-sibilant-bypass--levinson-durbin-lpc-formant-shifter)
   - [2.4 `forge-theory` — Minimal-Motion Voice Leading, Neo-Soul Reharmonizer, Dilla Groove & MIDI/ABC](#24-forge-theory--minimal-motion-voice-leading-neo-soul-reharmonizer-dilla-groove--midiabc)
   - [2.5 `forge-reaper` — REAPER 7.82 `.RPP` AST Compiler, EEL2 JSFX Installer, OSC & ISO 3901 ISRC](#25-forge-reaper--reaper-782-rpp-ast-compiler-eel2-jsfx-installer-osc--iso-3901-isrc)
   - [2.6 `forge-worker` — Hybrid AI Model Dispatcher (Local RTX GPU + Colab A100 + Lyria 3.5)](#26-forge-worker--hybrid-ai-model-dispatcher-local-rtx-gpu--colab-a100--lyria-35)
   - [2.7 `forge-plug` — 11 Native Cross-DAW VST3 & CLAP Real-Time Plugins (`nih-plug` + `egui`)](#27-forge-plug--11-native-cross-daw-vst3--clap-real-time-plugins-nih-plug--egui)
   - [2.8 `forge-cli` & `forge-mcp` — Unified CLI Binary & `rmcp 3.11` MCP Agent Server](#28-forge-cli--forge-mcp--unified-cli-binary--rmcp-311-mcp-agent-server)
   - [2.9 `forge-engine`, `forge-daw` & `xtask` — Multitrack DAW Engine, Studio UI & Bundle Packager](#29-forge-engine-forge-daw--xtask--multitrack-daw-engine-studio-ui--bundle-packager)
3. [Deep-Dive DSP Algorithms & Mathematical Foundations](#3-deep-dive-dsp-algorithms--mathematical-foundations)
4. [REAPER 7.82 Native Integration (`JSFX`, `<PITCHENV`, Stretch Markers & Sidechain Routing)](#4-reaper-782-native-integration-jsfx-pitchenv-stretch-markers--sidechain-routing)
5. [Step-by-Step Build, Installation & Operating Instructions](#5-step-by-step-build-installation--operating-instructions)

---

## 1. System Architecture Overview

ForgeAudio (`audio-forge`) is architected with strict domain separation so the **core DSP and music theory algorithms** run in pure, deterministic, memory-safe Rust, and can be consumed simultaneously by:
1. **Cross-DAW Real-Time VST3 & CLAP Plugins (`forge-plug`)** with **zero audio-thread heap allocations** (`assert_process_allocs`) and a 60 FPS OpenGL GUI (`nih_plug_egui`).
2. **Command-Line Studio Pipelines (`forge-cli`)** with `<5 ms` startup time.
3. **Autonomous AI Coding & Studio Agents (`forge-mcp`)** via the official `rmcp 3.11.0` SDK over `stdio` or loopback-guarded `--http` Streamable HTTP.
4. **REAPER 7.82 Native Sessions (`forge-reaper` + `reaper-jsfx/`)** via compiled `.RPP` state chunks, 9 EEL2 `JSFX` scripts, and UDP Open Sound Control (`OSC`).
5. **ForgeStudio Multitrack DAW (`forge-engine` + `forge-daw`)** providing object-oriented track/object FX, PDC mixing, variable tempo maps, SPSC hardware recording, and `wgpu`/`eframe` arrangement UI.

```mermaid
flowchart TD
    subgraph Interfaces["Presentation & Host Interfaces"]
        DAW["forge-daw (wgpu DAW + AI Studio)"]
        CLI["forge-cli (CLI Binary)"]
        MCP["forge-mcp (rmcp 3.11 MCP Server)"]
        PLUG["forge-plug (11 VST3 & CLAP Plugins + egui GUI)"]
        JSFX["reaper-jsfx/ (9 Native REAPER EEL2 JSFX Plugins)"]
    end

    subgraph Domain["Core Pure-Rust Studio Domain Crates"]
        ENGINE["forge-engine (Multitrack Renderer, PDC, Tempo Map)"]
        DSP["forge-dsp (Offline/RT Zero-Alloc DSP & Sinc Resampler)"]
        VOCAL["forge-vocal (YIN & External F0, PSOLA, LPC Formants)"]
        THEORY["forge-theory (Voice-Leading, Neo-Soul, Dilla Groove, Drum-to-MIDI)"]
        REAPER["forge-reaper (.RPP Compiler, <PITCHENV, SM, OSC, ISRC)"]
        WORKER["forge-worker (Hybrid GPU Router, f0-track, Lyria 3.5)"]
    end

    subgraph Foundation["Foundational Contracts & I/O"]
        CORE["forge-core (64-bit Planar AudioBuffer, Symphonia 0.6.1 / FFmpeg I/O, TPDF Dither)"]
    end

    subgraph External["External Hardware & Cloud Accelerators"]
        UV["python-worker/ (pytorch-cu130, RoFormer, f0-track, warm-cache)"]
        COLAB["notebooks/ (Google Colab A100 Worker)"]
        LYRIA["Google DeepMind Lyria 3.5 API"]
    end

    DAW --> ENGINE & WORKER & DSP
    ENGINE --> DSP & VOCAL & CORE
    CLI --> DSP & VOCAL & THEORY & REAPER & WORKER & ENGINE
    MCP --> DSP & VOCAL & THEORY & REAPER & WORKER & ENGINE
    PLUG --> DSP & VOCAL
    DSP --> CORE
    VOCAL --> CORE & DSP & THEORY
    THEORY --> CORE
    REAPER --> CORE & DSP & VOCAL & JSFX
    WORKER --> CORE & DSP & UV & COLAB & LYRIA
```

---

## 2. Workspace Crate-by-Crate Breakdown

### 2.1 `forge-core` — 64-Bit Planar Audio Engine, TPDF Dither & Telemetry Contracts
- **File:** `crates/forge-core/src/lib.rs`
- **Purpose:** Provides the foundational data structures, error types, and lossless/dithered audio file I/O shared across every crate in the workspace.
- **Key Types & Functions:**
  - `ForgeError` & `Result<T>`: Structured `thiserror` domain error hierarchy (`AudioIo`, `InvalidParameter`, `TheoryError`, `ReaperError`, `WorkerError`, `IsrcError`).
  - `AudioBuffer`: 64-bit double-precision planar audio representation (`channels: Vec<Vec<f64>>`, `sample_rate: u32`). Using planar `f64` vectors avoids interleaved channel stride overhead and provides $>300\text{ dB}$ of internal dynamic range during cascaded IIR filtering.
  - `AudioBuffer::load` & `AudioBuffer::load_wav`: Reads `8/16/24/32-bit PCM` and `32-bit IEEE float` WAV files natively via `hound`, decodes `FLAC`, `MP3`, `AAC`, `ALAC`, `MP4/M4A`, `OGG/Vorbis`, `MKV`, and `AIFF` in pure Rust via `symphonia 0.6.1` (`opt-simd`, enforcing channel & sample safety bounds as fatal), and falls back to `ffmpeg -c:a pcm_f32le` only when Symphonia declines to decode a container. A WAV whose sample data does not end on a whole frame is rejected with `ForgeError::AudioIo`, so every loaded channel has the same length.
  - `AudioBuffer::save_wav`: Exports `16-bit PCM`, `24-bit PCM` (DistroKid/Apple Digital Masters standard), or `32-bit float` WAV. Integer exports apply **Triangular Probability Density Function (TPDF) dithering** (`next_uniform() + next_uniform()`) generated by a deterministic 64-bit `xorshift*` PRNG (`0x9E37_79B9_7F4A_7C15`) to eliminate quantization distortion in reverb tails and fade-outs.
  - `AuditReport`: Serializable studio telemetry struct capturing Integrated/Short-Term/Momentary LUFS, Loudness Range (`LRA`), 4x True Peak (`dBTP`), DC offset, stereo & `<160 Hz` correlation, `50/60 Hz` hum, `2.5–6.5 kHz` harshness, and the composite `0..100` **AI Fizz Index**.

---

### 2.2 `forge-dsp` — Offline & Real-Time Zero-Allocation Studio DSP Kernels
- **Directory:** `crates/forge-dsp/src/`
- **Modules:**
  1. **`loudness_limiter.rs` — ITU-R BS.1770-4 Loudness, 4x Polyphase True-Peak & Brickwall Limiter:**
     - `Biquad`: Direct-Form II Transposed 64-bit biquad filter (`process_sample`, `lowpass`, `highpass`, `bandpass`, `notch`, `peaking_eq`, `low_shelf`, `high_shelf`, `k_weight_stage1`).
     - `audit_audio`: Implements the two-stage ITU-R BS.1770-4 K-weighting cascade (`+4.0 dB` head-diffraction high-shelf at `1681.97 Hz` followed by `38.13 Hz` RLB high-pass), `400 ms` overlapping blocks (`75%` overlap), `-70 LUFS` absolute gate, and `-10 LU` relative gate.
     - `compute_true_peak`: 4x polyphase FIR sinc interpolation to detect inter-sample peaks (`dBTP`) between discrete samples.
     - `normalize_and_limit`: Lookahead (`3 ms` attack window) 4x True-Peak brickwall limiter. The gain is held at the window's minimum and ramps linearly across the window, so it is fully reduced before each peak with no step. A smooth `50 ms` release and a final true-peak trim follow, guaranteeing output never exceeds `-1.0 dBTP`.
  2. **`restoration.rs` — Surgical De-Click, De-Plosive, Hum Notch, Mid/Side, 18-Band Match EQ & Analog Tape:**
     - `remove_dc_and_declip`: Mean-subtraction DC removal + cubic Hermite spline reconstruction of clipped runs of up to 64 samples (`|x| >= 0.985`). In `run_full_restoration_chain`, `RestorationConfig::remove_dc` and `RestorationConfig::declip` each gate only their own step.
     - `apply_hum_notch_cascade`: 10-harmonic high-$Q$ (`Q = 35..80`) notch cascade removing `50 Hz` or `60 Hz` powerline hum and buzz up to `600 Hz`.
     - `clean_vocal_surgical`: Median-derivative mouth de-clicker, `<110 Hz` dynamic plosive attenuator on a complementary split (flat when nothing is ducked), and hysteresis breath gate.
     - `apply_mid_side_spatial_cleanup`: Linkwitz-Riley `<160 Hz` bass mono-maker (forcing sub-bass phase correlation $\to +1.0$) + gentle high-shelf air widening.
     - `compute_reference_match_eq` & `apply_18_band_eq`: 18-band ISO 1/3-octave proportional Mastering & Reference Match EQ (`31.5 Hz` to `16 kHz`).
     - `apply_analog_console_and_tape`: Airwindows Console8 summing (`sin` transfer curve) + ChowTape hysteresis saturation with head-bump at `68 Hz`.
  3. **`spectral_defizz.rs` — Forge OpenSoothe (`oeksound Soothe2` Equivalent):**
     - `apply_spectral_defizz`: 2048-point Overlap-Add (`OLA`) Short-Time Fourier Transform (`STFT`, `75%` overlap, `512`-sample hop, complementary Hann window) dynamic resonance and AI metallic whistle suppressor. Compares each bin's log-magnitude against a moving local spectral median (`±8 bins`) inside the `2.2–11 kHz` zone and applies dynamic per-bin attenuation only when sharp resonant peaks exceed the local median. Supports `delta_listen` to solo only the removed harshness.
  4. **`spectral_unmask.rs` — Forge OpenSpacer (`Wavesfactory Trackspacer` / `iZotope Neutron Unmask` Equivalent):**
     - `apply_spectral_unmask`: Dual-stream STFT sidechain unmasker that measures the instantaneous spectrum of a priority sidechain stem (e.g., Lead Vocal `200 Hz–7.5 kHz` or Kick Drum `30–130 Hz`) and carves a proportional, smoothed inverse spectral pocket out of a competing target stem (e.g., Music Bus or Sub-Bass). Every `UnmaskConfig` field goes through `sanitize_param_f64` (a non-finite value falls back to the vocal preset, `max_reduction_db` clamps to `0.5..=20`, `sensitivity` to `0.1..=2.0`), non-finite input samples are treated as silence, and a ragged target returns `ForgeError::InvalidParameter`.
  5. **`phase_align.rs` (GCC-PHAT Multi-Mic Phase Aligner) and `dtw_align.rs` (Banded DTW Vocal Double Aligner):**
     - `align_phase_gcc_phat` (`phase_align.rs`): Generalized Cross-Correlation with Phase Transform (`Auto-Align 2` equivalent) that partially whitens the cross-power spectrum, $X_{\text{tgt}}(f) X_{\text{ref}}^*(f) / |X_{\text{tgt}}(f) X_{\text{ref}}^*(f)|^{1/2}$, to find the sample delay and $180^\circ$ polarity state. It analyzes the highest-energy window of up to 32768 samples, so silent or count-in intros do not hide the material, and reports `correlation_peak` as the energy-normalized correlation $|\sum r[i]\,t[i+\tau]| / \sqrt{E_r E_t}$ at the found lag (near 0 for unrelated signals; inputs under 64 samples are not analyzed and report 0).
     - `align_vocal_double_dtw` (`dtw_align.rs`, re-exported from `phase_align`): Extracts 10 ms log-energy and zero-crossing features and runs Sakoe-Chiba banded Dynamic Time Warping (`VocAlign Pro` equivalent). Only the band of each row is stored (one-byte back-pointers plus two rolling cost rows), so memory is $O(N(2b+1))$ rather than $O(N^2)$: a 10-minute take needs about 1.5 MB at the 120 ms warp the CLI and MCP use, instead of about 86 GB. It renders the warped double, silent past the end of the dub, and emits non-destructive REAPER `SM` Stretch Markers.
  6. **`realtime.rs` — Zero-Allocation Sample-by-Sample Streaming Kernels:**
     - Pre-allocates all ring buffers, STFT workspaces, and filter states inside `new(sample_rate)` so `process_stereo_sample()` performs **zero heap allocations** on the real-time audio thread (`RealtimeOpenSoothe`, `RealtimeOpenSpacer`, `RealtimeVocalSurgical`, `RealtimeSubAndTapeBus`, `RealtimeMasterLimiter`, `RealtimeMasteringEq18`, `RealtimePhaseAligner`, `RealtimeDrumTrigger`).
  7. **`elite_dsp.rs` — Elite Commercial Gap-Closure Kernels:**
     - `AdaaTanh` & `AdaaSin`: 1st-Order Anti-Derivative Anti-Aliasing (`ADAA`) waveshapers + `Oversampler2x` (2x polyphase half-band upsampler/downsampler).
     - `RealtimeTransientTonalSplit`: 3-band structural Transient vs. Tonal separator & 6-channel shaper (`Eventide SplitEQ` / `oeksound Spiff` equivalent).
     - `RealtimeDensityAndClipper`: Upward low-level "Density" compressor (`-48 dB` to `-16 dB`) + 3-band 4x-oversampled ADAA soft clipper (`oeksound Bloom` / `iZotope Neutron 5` equivalent).
     - `RealtimeFdnReverb`: **Forge SpaceVerb** — 8x8 Fast Walsh-Hadamard Feedback Delay Network (`FDN`) reverb with LFO modulation, `<180 Hz` mud cut, automatic **Vocal Sidechain Ducking**, and **+12 st Octave Shimmer** (`Valhalla VintageVerb` / `Shimmer` / `Pro-R 2` equivalent).
     - `RealtimeNeuralPreamp`: Dilated causal WaveNet hardware modeler (`NAM` / `RTNeural` architecture) with 4 analog models (`Neve1073ClassA`, `Fet1176AllButtons`, `TubeV76Triode`, `StuderA800Tape`) and DC blocking.
     - `GenreTonalTarget` & `compute_genre_tonal_balance_eq`: Built-in 18-band statistical genre target corridors (`ModernPop`, `HipHopTrap`, `NeoSoulRnB`, `EdmClub`, `RockMetal`, `AcousticJazz` — `iZotope Tonal Balance Control 2` equivalent).
  8. **`spectrum.rs`, 32-Band Display Spectrum & Shared Spectrum Bus:**
     - One band layout for every analyzer: 32 equal log-frequency bands from `25 Hz` to `18.5 kHz` (about 0.3 octave each) at every sample rate. All levels are dB relative to a full-scale sine, so a full-scale sine centred in a band reads `0 dB`.
     - `RealtimeSpectrumAnalyzer32`: 32 Cytomic TPT SVF band-passes run at the full sample rate, each scaled to unity gain at its centre with its `-3 dB` points on the band edges at every sample rate. Each band's centre and Q come from its edges prewarped for the bilinear transform: `w = tan(pi * f / sr)` for both edges, analog centre `w0 = sqrt(w_lo * w_hi)`, `Q = w0 / (w_hi - w_lo)`, and the SVF is configured at `atan(w0) * sr / pi`. A constant analog Q would make the top bands too narrow at 44.1 and 48 kHz (about `-4 dB` at the band 27/28 edge and worse above). Band power is integrated over about three periods of the centre (`5-120 ms`), then a peak-hold envelope with a `300 ms` release sets the bars' ballistics. The `-90 dB` floor applies only to the displayed level; the integrators keep small contributions (only state below `1e-30` flushes), so a steady quiet signal reads its true level at every sample rate.
     - The OpenSoothe STFT spectrum sums bin powers across each band, corrected for the Hann window's coherent gain and noise bandwidth, and averages the two channels' power.
     - `SHARED_SPECTRUM_SLOTS`, `publish_shared_spectrum`, `read_shared_spectrum`, `clear_shared_spectrum`: 8-slot lock-free `AtomicU32` cross-instance IPC bus (`FabFilter Pro-Q 4` / `Neutron 5` wireless instance communication). A per-slot sequence counter makes every read one whole frame; publishing never waits and skips a frame if another instance is mid-publish on the same slot. Unpublished and cleared slots read as silence (`-90 dB`). The plugin's bus-slot parameter is `0 = Off`, `1-8 = Slot A-H` (its text also parses back from `Off`, `Slot A`, a bare letter or the plain number, case-insensitively).
     - Slot ownership: each instance holds a `SpectrumBusOwner` (a unique id from a global `AtomicU64` counter). A successful publish records its owner in the slot under the seqlock, so the last writer owns the slot. `clear_shared_spectrum(owner, slot)` empties the slot only if `owner` is still its owner, checked again under the seqlock; it retries a bounded number of times while another writer holds the slot. An instance clears its slot when it moves to another one or is removed, so when two instances share a slot, the one that leaves never silences the other. When the owner itself leaves, the slot reads as silence until the other instance's next publish. All of it is lock-free, allocation-free and `unsafe`-free.

  9. **`beat_grid.rs` & `resample.rs` — Onset/DP Beat Tracking, WSOLA Time-Warping & Kaiser-Sinc / Polyphase Resampling:**
      - Computes a 10 ms sub+broadband onset-flux envelope and Ellis-style DP beat/downbeat trajectory to measure `median_bpm`, `max_bpm_drift`, and per-bar `TempoPoint` nodes (`tempo_map`).
      - Provides zero-pitch-shift stereo-locked WSOLA time-warping for `quantize_to_constant_bpm` and `align_vocal_double_dtw_elastic`, plus `sum_audio_buffers` (`restoration.rs`) and AI-telemetry-driven `DeFizzConfig::{ai_mix_from_audit, ai_vocal}` / `RestorationConfig::from_audit`.
      - `resample.rs` implements DC-normalized Kaiser-windowed sinc offline resampling (`resample_buffer_sinc`) and zero-allocation 512-phase 32-tap polyphase streaming resampling (`RealtimeSincResampler`), while `RealtimeOpenSoothe` adds `set_ultrasonic_lpf_hz` and live 2–12 kHz stereo correlation & Mid/Side fizz telemetry.
      - All core safety bounds (clamp panics, Hadamard orthogonality, FDN Lyapunov contraction, Cytomic SVF stability, sinc DC unity & signed-weight L1 gain bound (+ negative-lobe overshoot witness), ultrasonic LPF Nyquist guard, tempo-map bijective roundtrips, and M/S Cauchy-Schwarz correlation bounds) are verified across 17 Z3 SMT checks (`scripts/verify_dsp_invariants_z3.py`).

---

### 2.3 `forge-vocal` — YIN F0 Pitch Tracker, Sibilant Bypass & Levinson-Durbin LPC Formant Shifter
- **File:** `crates/forge-vocal/src/lib.rs`
- **Key Components:**
  - `VocalScale`: Parses keys (`"D minor"`, `"F# major"`, `"Am"`, `"G mixolydian"`, `"A minor pentatonic"`; major, minor, the church modes, harmonic/melodic minor, pentatonic, blues and chromatic, with unknown modes rejected) into a 12-semitone pitch-class mask and computes continuous MIDI pitch quantization (`snap_midi`) and diatonic scale-degree transposition (`diatonic_shift_semitones`, e.g., `+2` degrees = diatonic 3rd above).
  - `track_vocal_pitch`: Implements the **de Cheveigné & Kawahara (2002) YIN** cumulative mean normalized difference function $d'(\tau)$ on `20 ms` hops (`75 Hz` to `900 Hz` range). It takes the first dip below the `0.15` threshold, follows it to the bottom of the dip and refines the lag by parabolic interpolation, so synthetic sines and sawtooths at 44.1, 48 and 96 kHz track within 3 cents. Every lag compares samples centred on the analysis window, and each frame is timestamped at that centre.
  - `estimate_lpc_formant_tilt_db`: 10th-order **Levinson-Durbin recursion** solving the Toeplitz autocorrelation equations in $O(p^2)$ time to measure the vocal tract's spectral tilt and F1/F2 resonance balance.
  - `is_unvoiced_sibilant_frame`: Zero-Crossing Rate (`ZCR > 2200 Hz`) + first-difference HF energy detector that identifies unvoiced consonants and sibilants (`s`, `sh`, `t`, `k`, `f`, breath).
  - `shift_vocal_pitch_formant_preserved`: Combines **Melodyne 5-style Sibilant Separation** (keeping unvoiced consonants `100%` dry and unshifted so they never sound lispy) with dual-grain Hanning crossfade PSOLA pitch shifting on voiced vowels and LPC F1 (`650 Hz`) / F2 (`2150 Hz`) formant envelope restoration.
  - `generate_vocal_harmony_stack`: Generates a 3-part humanized diatonic vocal harmony stack (3rd Above, 3rd/4th Below, and Formant-Lowered Octave Double) with decorrelated `4.8–5.6 Hz` vibrato LFOs.
  - `compile_reaper_take_pitch_envelope`: Serializes the `PitchFrame` contour into a native REAPER `<PITCHENV` chunk so every pitch node can be visually inspected and dragged inside REAPER.
  - `pitch_frames_from_external_f0`: Converts external `(time_secs, f0_hz)` contours (`f0-track` `RMVPE` / `FCPE` / autocorrelation) into scale-snapped `PitchFrame` trajectories with octave-glitch suppression.

---

### 2.4 `forge-theory` — Minimal-Motion Voice Leading, Neo-Soul Reharmonizer, Dilla Groove & MIDI/ABC
- **File:** `crates/forge-theory/src/lib.rs`
- **Key Components:**
  - `parse_chord_symbol` / `parse_chord`: Parses 25+ common jazz, pop, and cinematic chord qualities (`maj9`, `m11`, `13`, `7alt`, `7#9`, `m7b5`, `dim7`, `sus4`, etc.) into pitch-class intervals, and spells any other quality from its family, extension and modifiers (`maj7#11`, `7b5`, `9sus4`, `13b9`, `7(b9,#11)`, `6/9`). `parse_chord` also returns the slash bass (`C/E`). Unknown qualities and invalid slash basses are errors, not guesses.
  - `reharmonize_progression`: Upgrades plain triads/7ths into lush Neo-Soul / Jazz extended voicings (`Dm7 -> Dm9`, `G7 -> G13`, `Cmaj7 -> Cmaj9`).
  - `solve_voice_leading`: Splits harmony into a phase-pure Sub-Bass root track (`C2..B2`, MIDI `36..47`) and an upper-structure voicing (`C3..G5`) whose inversions are chosen to **minimize $L_1$ semitone distance** from the previous chord's pitch centroid. Supports `Close`, `Drop2`, `NeoSoulRootless` (3rd, 7th, 9th, 13th), and `CinematicSpread`.
  - `GrooveStyle`: Applies micro-timing pocket and velocity humanization (`NeoSoulDilla` lays back chords `+12 ticks` with `8-tick` upward finger strum; `MpcSwing58`; `AcousticStrum`).
  - `extract_drum_midi_triggers`: 3-band (`<130 Hz` Kick, `160–2500 Hz` Snare, `>4500 Hz` Hi-Hat) transient detector with `75 ms` debounce that converts audio drums into velocity-sensitive General MIDI Channel 10 triggers (`C1 = 36`, `D1 = 38`, `F#1 = 42` — `Slate Trigger 2` equivalent).
  - `parse_abc_score`, `export_abc_score`, and `write_midi_file`: Bi-directional bridge between symbolic ABC notation (`YuE2-3B` / `SheetSage2` lead sheets) and multi-track Type-1 Standard MIDI Files (`.mid`) via `midly`. The ABC reader (`crates/forge-theory/src/abc/`) applies `K:` keys and modes, `L:`/`M:` unit lengths, bar accidentals, fractional and multi-digit lengths, rests, ties, broken rhythm, tuplets and `[CEG]` chords, reads only the first voice, and returns an error naming the line for malformed input.

---

### 2.5 `forge-reaper` — REAPER 7.82 `.RPP` AST Compiler, EEL2 JSFX Installer, OSC & ISO 3901 ISRC
- **File:** `crates/forge-reaper/src/lib.rs` & `reaper-jsfx/*.jsfx`
- **Key Components:**
  - `install_jsfx_plugins`: Embeds all 9 EEL2 `JSFX` plugins at compile time via `include_str!` and installs them into `Effects/ForgeAudio` under REAPER's resource folder (`%APPDATA%\REAPER` on Windows, `~/Library/Application Support/REAPER` on macOS, `$XDG_CONFIG_HOME/REAPER` or `~/.config/REAPER` on Linux), where the session's `<JS "ForgeAudio/...">` references resolve. It returns an error when that folder cannot be found, instead of writing somewhere REAPER never looks. `forge_ingest_to_reaper` installs there too and reports the outcome in its `jsfx` result field.
  - `ReaperProjectBuilder`: Generates complete REAPER 7.82 `.RPP` project files containing:
    - Song structure timeline markers (`[Intro]`, `[Verse 1]`, `[Chorus]`, etc.)
    - Master bus `<MASTERFXLIST>` with `Forge_OpenSoothe_DeFizz.jsfx`
    - 4-channel tracks (`NCHAN 4`) with automatic sidechain routing (`AUXRECV <src_track> ... 1024` routing source channels `1/2` into destination sidechain channels `3/4`)
    - Non-destructive `élastique 3.3.3 Pro` pitch-preserving playback (`PLAYRATE 1.0 1 0.0 229376`)
    - Embedded `SM` Stretch Markers, `<PITCHENV` Take Pitch Envelopes, and `<TEMPOENVEX` variable beat-grid tempo maps (`tempo_map: Vec<TempoPoint>`)
    - `<RENDER_METADATA>` chunks with `ISRC` and `ID3:TSRC`
    - Absolute `FILE` media paths (REAPER resolves relative paths against the `.rpp` folder), quoted with whichever of `"`, `'` or a backtick the string does not contain, as REAPER does; `save_rpp` rejects paths it cannot represent (line breaks, NULs, all three quote characters, non-UTF-8)
  - `send_reaper_osc`: Sends live UDP Open Sound Control (`OSC`) packets (`rosc`) to `127.0.0.1:9000` for real-time transport, fader, and action triggering. It rejects addresses that are not OSC patterns (must start with `/`) and hosts that do not resolve, and sends from the unspecified address for a non-loopback host. UDP has no acknowledgement, so success means the packet was sent.
  - `validate_isrc` & `write_distrokid_metadata`: Enforces ISO 3901 12-character ISRC syntax (`CC-XXX-YY-NNNNN`) and writes `ID3v2.3` (`TSRC`, `TIT2`, `TPE1`, `TBPM`, `TKEY`) tags to WAV/FLAC/MP3 files via `ffmpeg`.

---

### 2.6 `forge-worker` — Hybrid AI Model Dispatcher (Local RTX GPU + Colab A100 + Lyria 3.5)
- **Files:** `crates/forge-worker/src/lib.rs`, `crates/forge-worker/src/{routing.rs, local_gpu.rs, colab.rs}`, `python-worker/forge_gpu_worker.py`, `notebooks/ForgeAudio_Colab_A100_Worker.ipynb`
- **Key Components:**
  - `separate_stems`: Supports 4 backends (`WorkerBackend::Auto`, `LocalGpu`, `RemoteColab`, `PureRustDsp`). `forge-mcp` and `forge-cli` build a `SeparationConfig::from_env()`:
    - `FORGE_WORKER_BACKEND` picks the backend: `auto` (default), `local_gpu`, `colab` or `dsp`.
    - `Auto` tries the local GPU worker, then the Colab worker when `FORGE_COLAB_WORKER_URL` is set, then the Rust DSP splitter. `LocalGpu` and `RemoteColab` fall back to the Rust DSP splitter if they fail.
    - Every skipped or failed backend is logged to stderr with its reason. The returned `SeparationReport` names the backend that ran (`local_gpu`, `remote_colab` or `pure_rust_dsp`), fallback reasons, and non-fatal `warnings`; `forge_ingest_to_reaper` returns them as `stem_separation`.
    - To fail instead of falling back to the Rust DSP splitter, set `FORGE_WORKER_REQUIRE_NEURAL=1`, pass `forge ingest --require-neural`, or pass `require_neural: true` to `forge_ingest_to_reaper`. The error lists why each neural backend failed or was skipped. `forge ingest` also prints the backend that ran and every fallback reason.
    - The local worker is an ephemeral `uv run --no-sync --project python-worker python-worker/forge_gpu_worker.py separate` subprocess running verified `audio-separator` checkpoints (`vocals_mel_band_roformer.ckpt`, `model_bs_roformer_ep_317_sdr_12.9755.ckpt`, `BS-Roformer-SW.ckpt` primary with `htdemucs_ft.yaml`/`htdemucs_6s.yaml` fallback, `deverb_bs_roformer_8_384dim_10depth.ckpt`, `dereverb-echo_mel_band_roformer_sdr_13.4843_v2.ckpt`, `mel_band_roformer_bleed_suppressor_v1.ckpt`, `aspiration_mel_band_roformer_sdr_18.9845.ckpt`, `MDX23C-DrumSep-aufr33-jarredou.ckpt`, and `bs_roformer_vocals_revive_v3e_unwa.ckpt`), writing separated stems to disk and exiting immediately so **0 MB of VRAM** remains occupied while mixing in REAPER.
    - Hybrid AI restoration & telemetry dispatchers: `neural_restore_hybrid` (Apollo / FlowHigh / AudioSR / SonicMaster / spectral exciter), `vocal_rescue_hybrid` (Resemble Enhance / Seed-VC / RoFormer chain), `track_beats_hybrid` (`beat-this` / `librosa` / pure-Rust `analyze_beat_grid` fallback), `run_local_f0_track` (`f0-track` `RMVPE`/`FCPE`/autocorrelation), `list-models` & `warm-cache` SHA-256 checkpoint pre-warming, and `evaluate_quality_hybrid` (Audiobox Aesthetics / SingMOS / acoustic proxy fallback).
    - The Colab worker receives the input as base64 in `POST /api/v1/execute` (`separate_stems`, `restore`, `vocal_rescue`, `beat_track`, `evaluate_quality`) and returns base64 WAV stems (up to 23 slots via `StemBundle`) or JSON telemetry. Requests are limited by `FORGE_COLAB_TIMEOUT_SECS` (default 900).
    - The Python worker picks each stem by the `_(<Stem>)_` tag that `audio-separator` writes, so the input file name cannot change which file is returned as the vocal.
    - When `PureRustDsp` (or fallback) runs, executes a `<80 ms`, 0-VRAM Mid/Side + 4th-order Linkwitz-Riley + transient-mask 4-stem separator (`Vocals`, `Drums`, `Bass`, `Other`), while `forge_dsp` provides `DeFizzConfig::{ai_mix_from_audit, ai_vocal}` (with HPSS shimmer suppression & `hard_mode`), `RestorationConfig::from_audit`, `sum_audio_buffers`, `beat_grid::{analyze_beat_grid, warp_buffer_wsola, quantize_to_constant_bpm}`, and `align_vocal_double_dtw_elastic`.
  - `generate_music_lyria`: Native async Rust client calling Google DeepMind's `Lyria 3.5` (`lyria-3.5`) or `Lyria 3 Clip` via `https://generativelanguage.googleapis.com/v1beta/interactions` using `GEMINI_API_KEY`.
  - `index_drum_sample_library`, `DrumHit::from_ticks`, & `render_drum_sample_layer`: Scans local `.wav` drum sample folders, classifies one-shots (`Kick`, `Snare`, `HiHat`) by `<120 Hz` sub-energy ratio, spectral centroid, and crest factor, and renders phase-locked replacement layers.

---

### 2.7 `forge-plug` — 11 Native Cross-DAW VST3 & CLAP Real-Time Plugins (`nih-plug` + `egui`)
- **`crates/forge-plug/src/lib.rs` (7 modules):**
- **Architecture:** Built on `nih-plug` (`rev de421011` + vendored CLAP/audio fixes) and `nih_plug_egui` (`egui 0.31.1` + `egui_glow` + `baseview`). Each plugin builds as its own standalone VST3/CLAP bundle via `plugins/forge-*` (`cargo xtask bundle-all`), or into one combined `forge-plug.{vst3,clap}` library when compiled with `--features all-in-one-export`:
  1. **`ForgeOpenSoothePlug`** (`Forge OpenSoothe De-Fizz`) — 2048-pt OLA STFT Dynamic Spectral Resonance & AI Fizz Suppressor (`2048`-sample STFT delay plus the limiter lookahead reported to the host for PDC, ultrasonic LPF `#[id = "ulpf"]`, `egui` 60 FPS spectrum GUI with live 2–12 kHz correlation & M/S fizz readout, 8-slot Shared Spectrum Bus).
  2. **`ForgeOpenSpacerPlug`** (`Forge OpenSpacer Unmask`) — 4-Channel Sidechain Spectral Unmasker (`aux_input_ports: &[new_nonzero_u32(2)]`).
  3. **`ForgeVocalSurgicalPlug`** (`Forge Vocal Surgical Strip`): Zero-Latency Mouth De-Click, `<115 Hz` Plosive Duck, Split-Band De-Esser & Breath Gate. All four controls ramp linearly over `20 ms` through `nih-plug` smoothers read every sample, so automation never steps.
  4. **`ForgeSubAndTapePlug`** (`Forge SubMono & Console Tape`) — Linkwitz-Riley `<160 Hz` Sub Mono-Maker, Harmonic Bass Reinforcer & Console8/ChowTape Saturation.
  5. **`ForgeMasterLimiterPlug`** (`Forge Master True-Peak Limiter`) — Lookahead 4x Inter-Sample True-Peak `-1.0 dBTP` Brickwall Limiter.
  6. **`ForgeDrumTriggerPlug`** (`Forge Drum Trigger & Theory MIDI`): Real-Time Audio-to-MIDI 3-Band Drum Replacer (`C1/D1/F#1`, each hit gated to a `20 ms` note with its own `NoteOff`) + 1-Finger MIDI-to-Neo-Soul 9th Chord Voicer (`NoteEvent::NoteOn` / `NoteOff`). `forge_dsp::DrumTriggerNotes` tracks every forwarded root and generated note in one occupancy count per channel and key: a NoteOn on a sounding key re-articulates it, and the key's `NoteOff` reaches the host only when its last holder releases, so a chord tone never cuts off a held root and shared chord tones never stack. Each root instance is matched by voice ID (a `NoteOff` without one releases every voice on that key), so it releases only the chord it started, even if voicing is toggled mid-note. Up to 64 root instances are held at once (the oldest is released early to make room), and reset or transport stop releases everything still held, forwarded roots included.
  7. **`ForgePhaseAndMatchPlug`** (`Forge PhaseAlign & 18-Band EQ`) — Sample-Accurate Phase/Polarity Aligner + 18-Band AI De-Harsh EQ + 6 Built-In Genre Tonal Balance Target Curves.
  8. **`ForgeSplitEqPlug`** (`Forge SplitEQ Transient & Tonal`) — 3-Band Structural Transient Attack vs. Tonal Sustain Equalizer & Shaper with 60 FPS `egui` GUI.
  9. **`ForgeDensityClipperPlug`** (`Forge Density & 3-Band ADAA Clipper`) — Upward Low-Level Density Compressor + 3-Band 4x-Oversampled 1st-Order ADAA Soft Clipper with 60 FPS `egui` GUI.
  10. **`ForgeSpaceVerbAndPreampPlug`** (`Forge SpaceVerb FDN & Neural Preamp`): Dilated Causal WaveNet Hardware Preamp (`Neve 1073`, `1176 All-Buttons`, `V76 Triode`, `Studer A800`) + 8x8 Walsh-Hadamard FDN Reverb with Vocal Auto-Ducking & `+12 st` Octave Shimmer + 60 FPS `egui` GUI. The stored `decay` knob keeps its `0.05` to `0.98` range (same ID, same saved state) and maps onto an RT60 of `0.2` to `20 s` on a log curve; the host and GUI show the value in seconds. The FDN's `0.985` feedback-gain ceiling holds the measured tail at about `13.5 s` at the top of the knob with default damping.
  11. **`ForgeVocalTunePlug`** (`Forge Vocal Tune`): Real-time low-latency YIN F0 pitch tracker and scale-locked dual-grain PSOLA pitch corrector with formant shift.

---

### 2.8 `forge-cli` & `forge-mcp` — Unified CLI Binary & `rmcp 3.11` MCP Agent Server
- **`crates/forge-cli/src/main.rs` (`forge` binary):** Exposes 22 top-level subcommands (`audit`, `restore`, `unmask`, `phase-align`, `vocal`, `theory`, `deliver`, `master`, `ingest`, `reaper`, `sample-index`, `lyria`, `denoise`, `transcribe`, `separate`, `daw`, `neural-restore`, `vocal-rescue`, `beat-track`, `evaluate`, `f0-track`, `spatial-qc`) via `clap` derive macros.
- **`crates/forge-mcp/src/main.rs` (`forge-mcp` binary):** Built on the official Rust `rmcp 3.11.0` SDK (negotiating `2026-07-28`, `2025-11-25`, and `2024-11-05` over `stdio` or loopback-guarded `--http`), exposing 20 structured tools with `outputSchema`, `structuredContent`, `ToolAnnotations`, read-only resources (`forge://targets`, `forge://models`, `forge://roots`, `forge://apps/audit-dashboard`), and workflow prompts (`master_ai_track`, `rescue_ai_vocals`, `prepare_reaper_session`) (`forge_deliver`, `forge_audit_audio`, `forge_restore_and_defizz`, `forge_spectral_unmask`, `forge_phase_align`, `forge_vocal_suite`, `forge_music_theory_midi`, `forge_master_distrokid`, `forge_ingest_to_reaper`, `forge_neural_denoise`, `forge_transcribe_midi`, `forge_separate_stems`, `forge_daw_inspect`, `forge_daw_bounce`, `forge_neural_restore`, `forge_vocal_rescue`, `forge_beat_track`, `forge_evaluate_quality`, `forge_f0_track`, `forge_spatial_qc`) to Claude Code, Antigravity, Cursor, or custom studio agents.

---

### 2.9 `forge-engine`, `forge-daw` & `xtask` — Multitrack DAW Engine, Studio UI & Bundle Packager
- **`crates/forge-engine/` (`project.rs`, `renderer.rs`, `audio_io.rs`, `midi.rs`, `fx.rs`):** Object-oriented multitrack DSP engine (`ObjectOrientedEngine`) supporting non-destructive per-object 3-band EQ, fade curves preserved across splits, per-object/track/aux/master FX inserts, automatic intra-track and inter-track PDC, polyphonic `PolySynth`, hardware playback/recording via `cpal 0.18` with `RealtimeSincResampler` + lock-free `StereoSpscRingBuffer`, and schema-validated `.forgeproj` persistence.
- **`crates/forge-daw/` (`main.rs`, `inspector.rs`, `fx_ui.rs`, `mixer.rs`, `gpu.rs`):** Hardware-accelerated `eframe 0.37` (`wgpu`/`glow`) Studio UI with multi-track timeline, AI Track Studio workflows (Stem Split, AI Rescue, Pitch/Beat alignment), scrollable Piano Roll, channel mixer, and native `rfd 0.18` file dialogs.
- **`xtask/src/main.rs`:** Multi-package plugin bundler (`bundle`, `bundle-all`, `install --all`, `list`, `check`) compiling all 11 standalone `plugins/forge-*` crates into individual `.vst3` / `.clap` bundles under `target/bundled/`, while also supporting `--features all-in-one-export` on `forge-plug` when a combined multi-plugin bundle is explicitly requested.

---

## 3. Deep-Dive DSP Algorithms & Mathematical Foundations

### 3.1 First-Order Anti-Derivative Anti-Aliasing (`ADAA`) (`elite_dsp.rs`)
Memoryless nonlinearities such as $f(x) = \tanh(g \cdot x)$ generate infinite harmonic series that fold back across the Nyquist frequency ($f_s / 2$) as non-harmonic aliasing distortion. Based on **Parker, Zavalishin & Le Bivic (DAFx 2016)**, `AdaaTanh` represents the discrete signal as piecewise-linear in continuous time and evaluates the first antiderivative $F_1(x) = \int \tanh(x)\,dx = \ln(\cosh(x))$:

$$y[n] = \frac{F_1(u[n]) - F_1(u[n-1])}{u[n] - u[n-1]}, \quad u[n] = g \cdot x[n]$$

To prevent floating-point overflow for large drives $|u| \gg 1$, $F_1(u)$ is evaluated via the numerically stable identity:

$$\ln(\cosh(u)) = |u| + \ln\left(1 + e^{-2|u|}\right) - \ln(2)$$

When $|u[n] - u[n-1]| < 10^{-5}$, `AdaaTanh::process` smoothly falls back to L'Hôpital's midpoint rule $\tanh\left(\frac{u[n] + u[n-1]}{2}\right)$. Combined with `Oversampler2x` (2x polyphase half-band upsampling/downsampling), aliasing products are suppressed by $>50\text{ dB}$ at zero lookahead latency.

---

### 3.2 8x8 Fast Walsh-Hadamard Feedback Delay Network (`FDN`) Reverb (`elite_dsp.rs`)
Following **Jean-Marc Jot (1991)** and **Julius O. Smith III**, `RealtimeFdnReverb` uses 8 mutually prime delay lines (`29.3, 37.1, 43.7, 53.1, 61.9, 71.3, 79.7, 89.3 ms`) coupled through an orthogonal $8 \times 8$ normalized Hadamard scattering matrix $\mathbf{H}_8 = \frac{1}{\sqrt{8}} \begin{bmatrix} \mathbf{H}_4 & \mathbf{H}_4 \\ \mathbf{H}_4 & -\mathbf{H}_4 \end{bmatrix}$.
- Instead of an $O(N^2)$ matrix multiplication ($64$ multiply-adds), `fast_hadamard_8` executes an in-place 3-stage butterfly Fast Walsh-Hadamard Transform (`FWHT`) in $N \log_2 N = 24$ additions and $8$ scaling multiplications.
- Each delay line $i \in \{0..7\}$ applies Jot's calibrated $T_{60}$ feedback gain:

$$g_i = 10^{\frac{-3 \cdot \tau_i}{T_{60}}}$$

- **Octave Shimmer (`+12 st`):** A dual-grain complementary-Hann pitch-shifting ring buffer runs at $-1.0\times$ relative delay rate (doubling frequency) and injects $+12\text{ semitone}$ harmonic bloom directly into the FDN feedback loop.
- **Vocal Sidechain Ducking:** An asymmetric envelope follower tracks the dry vocal level and attenuates the wet reverb tail by up to $-16\text{ dB}$ while lyrics are sung, releasing smoothly during pauses.

---

### 3.3 Dilated Causal WaveNet Preamp Modeler (`elite_dsp.rs`)
Inspired by **Neural Amp Modeler (`NAM`)** and **RTNeural**, `RealtimeNeuralPreamp` runs a 16-sample ring buffer with dilated causal taps at lags $d \in \{0, 1, 4, 12\}$:

$$z[n] = w_0 x[n] + w_1 x[n-1] + w_4 x[n-4] + w_{12} x[n-12] + b_{\text{asym}} x^2[n]$$

The quadratic bias term $b_{\text{asym}} x^2[n]$ models the asymmetric duty-cycle shift of Class-A triode tubes and Neve iron transformers (generating warm 2nd-order even harmonics), followed by a gated activation $\sigma(z) \cdot \text{ADAA}_{\tanh}(z)$ and a 1st-order DC-blocking high-pass filter ($y[n] = x[n] - x[n-1] + 0.9985\,y[n-1]$).

---

### 3.4 Dynamic Spectral Resonance Suppression (`spectral_defizz.rs` & `realtime.rs`)
AI-generated audio (`Suno`, `Udio`, `YuE2`, `ACE-Step`) and harsh close-mic recordings exhibit high-Q whistling resonances between `2.5 kHz` and `6.5 kHz`. For each STFT frame $m$ and frequency bin $k$:
1. Compute the log-power spectrum $L_m[k] = 10 \log_{10}(|X_m[k]|^2 + 10^{-12})$.
2. Compute a local smoothed spectral baseline $\bar{L}_m[k]$ across `[k - R, k + R]` (excluding the 3-bin main lobe `[k-1, k+1]` so pure tones are not self-masked).
3. Compute the excess resonance prominence $\Delta_m[k] = L_m[k] - \bar{L}_m[k] - T_{\text{sens}}$.
4. When $\Delta_m[k] > 0$, apply a smooth attenuation mask $G_m[k] = 10^{-\min(\Delta_m[k] \cdot \alpha, D_{\max}) / 20}$, leaving broadband warmth untouched while surgically carving out narrowband whistles.

---

## 4. REAPER 7.82 Native Integration (`JSFX`, `<PITCHENV`, Stretch Markers & Sidechain Routing)

ForgeAudio integrates with REAPER 7.82 at four distinct layers:
1. **EEL2 `JSFX` Plugins (`reaper-jsfx/`, all 9 Apache-2.0):**
   - `Forge_OpenSoothe_DeFizz.jsfx` — Real-time dynamic M/S resonance & AI fizz tamer, `<160 Hz` Sub Mono-Maker, `slider7` ultrasonic LPF, `slider8` M/S focus, `slider9` Soft/Hard curve.
   - `Forge_OpenSpacer_Unmask.jsfx` — 4-channel sidechain dynamic spectral unmasker reading main audio on `spl0/spl1` and sidechain trigger on `spl2/spl3`.
   - `Forge_SubBass_Reinforce.jsfx` — Sub-harmonic synthesizer & Linkwitz-Riley mono-maker.
   - `Forge_Vocal_Surgical.jsfx` — Zero-latency vocal de-clicker, de-plosive high-pass, split-band de-esser, and breath gate.
   - `Forge_Master_Limiter.jsfx` — Lookahead brickwall true-peak limiter with drive, ceiling dBTP, and dual-stage release.
   - `Forge_SplitEQ.jsfx` — 3-band structural transient/tonal splitter and shaper.
   - `Forge_Density_Clipper.jsfx` — Upward density compressor + first-order ADAA `tanh` clipper.
   - `Forge_SpaceVerb.jsfx` — Orthogonal 4x4 Walsh-Hadamard FDN stereo reverb with RT60, damping, and ducking.
   - `Forge_Phase_MatchEQ.jsfx` — Integer sample delay aligner, polarity flip, and 3-band Low/Mid/Air tilt EQ.
2. **Programmatic `.RPP` Multitrack Session Generation (`forge-reaper`):**
   - Automatically configures 4-channel sidechain buses (`NCHAN 4` + `AUXRECV <src> 0 1.0 0.0 0 0 0 0 1024`), routing Lead Vocal (`Ch 1/2`) into the Instrumental Bus (`Ch 3/4`) and Kick (`Ch 1/2`) into the Sub-Bass Bus (`Ch 3/4`).
3. **Non-Destructive Take Pitch Envelopes (`<PITCHENV`):**
   - `forge-vocal` writes YIN pitch-correction nodes as editable REAPER `<PITCHENV` `PT <time> <semitones> 0` points rather than baking destructive artifacts into the audio item.
4. **Non-Destructive DTW Stretch Markers (`SM`):**
   - `forge-dsp::align_vocal_double_dtw` writes `SM <timeline_sec> <source_sec> 0.0` markers using REAPER's `élastique 3.3.3 Pro` engine (`PLAYRATE ... 229376`).

---

## 5. Step-by-Step Build, Installation & Operating Instructions

### Step 1: Build & Test the Complete Rust Workspace
```bash
# Clone the repository
git clone https://github.com/The-40-Thieves/audio-forge.git
cd audio-forge

# Run strict static analysis (Clippy) and all unit tests
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Build release binaries (`forge` CLI, `forge-mcp` server, and `forge-daw` Studio GUI)
cargo build --release --workspace

# Launch the ForgeStudio multitrack DAW UI
cargo run --release -p forge-daw
```

### Step 2: Bundle & Install Individual (or All 11) VST3 & CLAP Plugins (`plugins/forge-*`)
Every plugin in ForgeAudio has its own standalone crate under `plugins/` so you can build, bundle, and install any single VST3/CLAP plugin on its own—or all 11 at once:

```bash
# List all 11 standalone VST3 & CLAP plugin packages
cargo run --package xtask -- list

# Bundle a single standalone plugin (e.g., only Forge OpenSoothe or Forge SplitEQ)
cargo run --package xtask -- bundle forge-opensoothe --release
cargo run --package xtask -- bundle forge-spliteq --release

# Bundle all 11 standalone VST3 & CLAP plugins into target/bundled/
cargo run --package xtask -- bundle-all --release

# Install a single plugin (or --all 11 plugins) directly into your system VST3 & CLAP folders
cargo run --package xtask -- install forge-opensoothe --release
cargo run --package xtask -- install --all --release
```
This produces individual standalone `.vst3` and `.clap` bundles in `target/bundled/`:
- `forge-opensoothe.vst3` / `forge-opensoothe.clap`
- `forge-openspacer.vst3` / `forge-openspacer.clap`
- `forge-vocal-surgical.vst3` / `forge-vocal-surgical.clap`
- `forge-vocal-tune.vst3` / `forge-vocal-tune.clap`
- `forge-submono-tape.vst3` / `forge-submono-tape.clap`
- `forge-master-limiter.vst3` / `forge-master-limiter.clap`
- `forge-drum-trigger.vst3` / `forge-drum-trigger.clap`
- `forge-phase-eq.vst3` / `forge-phase-eq.clap`
- `forge-spliteq.vst3` / `forge-spliteq.clap`
- `forge-density-clipper.vst3` / `forge-density-clipper.clap`
- `forge-spaceverb.vst3` / `forge-spaceverb.clap`

### Step 3: Run the 1-Command End-to-End Studio Pipeline (`forge ingest`)
```bash
./target/release/forge ingest \
  my_song.wav \
  --output-dir ./studio_session \
  --bpm 96 \
  --scale "D minor" \
  --chords "Dm7 G7 Cmaj7 A7" \
  --isrc "US-S1Z-26-00001"
```
This single command separates stems, cleans & de-fizzes vocals, tracks YIN pitch contours, extracts Kick/Snare/Hat MIDI triggers, solves Neo-Soul voice-led chords + Sub-Bass MIDI, renders a `-14.0 LUFS / -1.0 dBTP` 24-bit DistroKid master with ISO 3901 ISRC tags, and writes `studio_session/ForgeAudio_Session.rpp`. It does not install the `JSFX` plugins; run `forge reaper --install-jsfx` once so the session's FX references resolve.

### Step 4: Register `forge-mcp` with Claude Code / Antigravity / Cursor
Add the following entry to your MCP configuration (`mcp_config.json` or `.mcp.json`):
```json
{
  "mcpServers": {
    "forge-audio": {
      "command": "/path/to/audio-forge/target/release/forge-mcp",
      "args": [],
      "env": { "FORGE_MCP_ROOT": "/path/to/your/audio/workspace" }
    }
  }
}
```
(On Windows, point `"command"` to `<repo>\target\release\forge-mcp.exe` and `"FORGE_MCP_ROOT"` to your project folder, e.g. `E:/Music`.)
`FORGE_MCP_ROOT` lists the directories the server may read and write (separated like `PATH`). If it is unset, the server's launch directory is used. Any tool path that resolves outside these roots, or contains `..`, is rejected before any file I/O.

**MCP file-access security.** The path check runs when a request arrives; the I/O itself is anchored so a later swap cannot redirect it. At startup the server opens each root once as a `cap-std` directory handle (`crates/forge-mcp/src/sandbox.rs`). Every read, write, `mkdir` and remove then goes through that handle by root-relative path (`crates/forge-mcp/src/anchored.rs`), and `cap-std` refuses `..` and any symlink that leads out of the root. A directory or file that a local process swaps for an escaping symlink after the check therefore fails to open instead of being followed. `forge-mcp` opens the files itself and passes the handles to the reader/writer APIs of the library crates (`AudioBuffer::load_from_reader` / `save_wav_to_writer`, `write_midi_to_writer`, `ReaperProjectBuilder::write_rpp`). Non-WAV input is decoded by FFmpeg from a private copy of the opened file, never from the client path.

External steps that invoke path-based tools — ISRC tagging in `forge_master_distrokid` (FFmpeg) and stem separation in `forge_ingest_to_reaper` (the stem worker) — never point those tools directly at paths inside `FORGE_MCP_ROOT`. Instead, `crates/forge-mcp/src/external.rs` opens client inputs through `cap-std` root handles, copies them into a private process-owned temporary directory (`in/`), runs the external tool exclusively inside that private staging directory (`out/`), and commits every produced artifact back into `FORGE_MCP_ROOT` strictly through `cap-std`-anchored `create_file` handles, closing the residual TOCTOU window.

### Step 5: Optional GPU Sidecar Setup (`Mel-Band-RoFormer` / `YuE2-3B`)
```bash
uv sync --project python-worker --extra gpu
```
(Or use `--extra cpu` for CPU-only ONNX execution, and use `uv run --with deepfilternet ...` when running DeepFilterNet3 in isolation due to its `numpy<2` pin.)

Or open `notebooks/ForgeAudio_Colab_A100_Worker.ipynb` in Google Colab (A100/L4) for cloud-accelerated separation (`FORGE_COLAB_WORKER_URL` + `FORGE_COLAB_API_TOKEN`). Depending on flags (`--stems`, `--quality`, `--drum-sep`, `--split-lead-backing`, `--split-male-female`, `--split-guitar`, `--split-orchestral`, `--split-crowd`, `--all-stems`), the neural worker populates up to **23 audio stem slots** (`StemBundle`), while the offline Rust DSP splitter returns four (`Vocals`, `Drums`, `Bass`, `Other`).
