# ForgeAudio (`audio-forge`)

[![audio-forge project overview](https://the40thieves.dev/og/card/audio-forge.svg?v=glass-1)](https://the40thieves.dev/audio-forge/)

[Project page](https://the40thieves.dev/audio-forge/) · [Demo](https://the40thieves.dev/audio-forge/#demo) · [Docs](https://docs.the40thieves.dev/audio-forge) · [Install](https://the40thieves.dev/audio-forge/#install) · [Issues](https://github.com/The-40-Thieves/audio-forge/issues)

**An audio delivery pipeline that AI agents can drive.** Hand it a track and a target (Spotify, Apple Music, YouTube, broadcast), and it returns a repaired, spec-compliant master plus a measured report that says whether the file is ready to ship and why. On request it also produces separated stems, MIDI and a REAPER session.

[![CodSpeed](https://img.shields.io/endpoint?url=https://codspeed.io/badge.json)](https://app.codspeed.io/The-40-Thieves/audio-forge?utm_source=badge)
[![CI](https://github.com/The-40-Thieves/audio-forge/actions/workflows/ci.yml/badge.svg)](https://github.com/The-40-Thieves/audio-forge/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](Cargo.toml)
[![VST3 / CLAP](https://img.shields.io/badge/Plugins-VST3%20%7C%20CLAP%20%7C%20JSFX-purple.svg)](crates/forge-plug/)
[![REAPER](https://img.shields.io/badge/REAPER-7.82%2B%20Native%20JSFX%20%26%20RPP-green.svg)](reaper-jsfx/)

The same Rust DSP engine ships in five forms:

- **`forge-daw`** (+ `forge-engine`), a native GPU-accelerated (`wgpu` DX12/Metal/Vulkan) Samplitude-style Object-Oriented Mixing, MIDI & Mastering DAW with AI Track Studio, variable `tempo_map` snapping, and sinc resampling.
- **`forge-mcp`**, an official `rmcp 3.11` Model Context Protocol server (`2026-07-28`, `2025-11-25`, and `2024-11-05`) with `outputSchema`, `ToolAnnotations`, resources, prompts, stdio and loopback-guarded `--http` transport.
- **`forge`**, a command-line tool.
- **`forge-plug`**, eleven VST3 and CLAP plugins with live 2–12 kHz correlation and M/S fizz telemetry.
- **Nine Native REAPER JSFX** effects (Apache-2.0).

---

## The agent pipeline

An agent makes one tool call. The pipeline:

1. Audits the input.
2. Repairs DC offset, clipping and mains hum.
3. Suppresses harsh spectral resonances ("AI fizz").
4. Can tone-match the mix to a reference track or a genre curve.
5. Normalizes loudness and true-peak limits to the target.
6. Audits the result again.

Each requirement gets an explicit pass or fail, so an agent never has to judge from loose numbers whether a master meets spec.

```
input.wav ──► audit ──► repair ──► de-fizz ──► tone match ──► loudness + true-peak limit ──► audit ──► checks
                                               (optional)                                              │
                                               master.wav + master.delivery.json  ◄──────────────────────┘
```

### Connect an agent

Build the server, then register it with any MCP client. For example, with Claude Code:

```bash
cargo build --release -p forge-mcp
claude mcp add forge -e FORGE_MCP_ROOT=/path/to/your/music -- /path/to/audio-forge/target/release/forge-mcp
```

The server only reads and writes files inside `FORGE_MCP_ROOT` (several roots can be listed, separated like `PATH`). If it is unset, the directory the server was launched from is used. Relative paths in tool arguments resolve against the first root, `..` is rejected, and every path in a result is absolute.

### Deliver a track

```json
{ "name": "forge_deliver",
  "arguments": { "input": "mix.wav", "output": "out/master.wav", "target": "apple_music" } }
```

The response, also written to `out/master.delivery.json`, holds both audits and these checks:

```
apple_music (-16.0 LUFS, -1.0 dBTP): -4.45 -> -16.00 LUFS, -0.59 -> -11.95 dBTP
  [PASS] integrated_loudness: -16.00 LUFS (target -16.0 +/- 1.0 LU)
  [PASS] true_peak: -11.95 dBTP (ceiling -1.0 dBTP)
  [PASS] no_clipping: 0 clipped samples
  [PASS] sample_rate: 48000 Hz (minimum 44100 Hz)
READY
```

### MCP tools

| Tool | What it returns |
| :--- | :--- |
| `forge_deliver` | A verified master for a target: before and after audits, pass/fail checks and the WAV, plus a `.delivery.json` report (with optional `ai_track_mode` telemetry tuning). |
| `forge_ingest_to_reaper` | The full AI/live session from one song: separated stems, cleaned vocal/other stems, vocal-unmasked instruments, optional sample-layered drums, beat-grid quantization or `<TEMPOENVEX>`, re-summed telemetry master, and a REAPER `.rpp` project with JSFX inserts. |
| `forge_audit_audio` | BS.1770-4 integrated, short-term and momentary loudness, LRA, sample and true peak, crest factor, DC, clipping, stereo & 2–12 kHz correlation, Mid/Side fizz p95, effective bandwidth cutoff, transient sharpness, and AI fizz index. |
| `forge_restore_and_defizz` | The restoration chain and spectral de-fizz (`ai_mode`, `hard_mode`, `hpss_shimmer`, `ultrasonic_lpf_hz`), with an optional vocal clean-up pass. |
| `forge_spectral_unmask` | Sidechain spectral ducking that clears space for a vocal or kick. |
| `forge_phase_align` | Delay and polarity alignment of two stems (GCC-PHAT) or DTW / WSOLA-elastic vocal double alignment. |
| `forge_vocal_suite` | Scale-locked pitch correction, formant-preserving shifting and harmonies. |
| `forge_music_theory_midi` | Voice-led chord and bass MIDI, optional reharmonization, and an ABC score. |
| `forge_master_distrokid` | Low-level mastering with an explicit LUFS and ceiling, reference-match EQ and ISRC tagging. |
| `forge_neural_denoise` | Neural audio denoising via DeepFilterNet3 or Mel-Band-RoFormer on the local Python GPU worker. |
| `forge_transcribe_midi` | Polyphonic audio-to-MIDI transcription via basic-pitch on the local Python GPU worker. |
| `forge_separate_stems` | Studio-grade neural stem separation (BS-RoFormer 1297 / Mel-Band-RoFormer / BS-RoFormer SW cascade, 23-slot hierarchical sub-splitters + `debleed`, `de_aspiration`, `dereverb_echo` & bandwidth restore) with Rust DSP fallback. |
| `forge_neural_restore` | Neural bandwidth restoration and AI artifact cleanup via Apollo, FlowHigh, AudioSR, SonicMaster, or spectral exciter fallback. |
| `forge_vocal_rescue` | Robotic/phasey AI vocal rescue via Resemble Enhance, Seed-VC zero-shot timbre transfer, or verified RoFormer chain. |
| `forge_beat_track` | Beat, downbeat, median BPM, and tempo-drift map extraction (`beat-this`, `librosa`, `energy`, or pure-Rust onset DP). |
| `forge_evaluate_quality` | Perceptual audio quality scoring (Meta Audiobox Aesthetics PQ/PC/CE/CU, SingMOS, or acoustic proxy metrics). |
| `forge_daw_inspect` | Validate and inspect a ForgeStudio DAW `.forgeproj` session (BPM, sample rate, tracks, objects, MIDI clips, aux buses, total PDC). |
| `forge_daw_bounce` | Headless 24-bit WAV mastering bounce (with BS.1770-4 audit) and optional batch per-track stem WAV export from a `.forgeproj` session. |
| `forge_f0_track` | Fundamental frequency (F0) contour extraction via RMVPE, SwiftF0/FCPE, autocorrelation, or pure-Rust YIN pitch tracking. |
| `forge_spatial_qc` | ITU-R BS.2076 ADM BWF (`axml`/`chna`/`bext`) bed/object metadata validation, 3D VBAP reference object rendering (`5.1`/`7.1`/`7.1.4`), and preliminary BS.1770-5 Annex 3/4 loudness QC (not Atmos certification). |

### Delivery targets

| `target` | Integrated loudness | True-peak ceiling |
| :--- | ---: | ---: |
| `spotify`, `youtube`, `amazon_music`, `tidal` | -14 LUFS | -1 dBTP |
| `deezer` | -15 LUFS | -1 dBTP |
| `apple_music`, `podcast` | -16 LUFS | -1 dBTP |
| `ebu_r128` | -23 LUFS | -1 dBTP |
| `atsc_a85` | -24 LUFS | -2 dBTP |
| `custom` | `target_lufs` | `ceiling_dbtp` |

These are the reference levels each service publishes for playback normalization, not upload requirements, and they change. Check the platform's current documentation before a release.

A master passes when:

- Integrated loudness is within 1 LU of the target.
- True peak is at or below the ceiling.
- No samples are clipped.
- The sample rate is at least 44.1 kHz.

Sources:

- [Spotify loudness normalization](https://support.spotify.com/artists/article/loudness-normalization/)
- [EBU R 128](https://tech.ebu.ch/publications/r128)
- [ITU-R BS.1770](https://www.itu.int/rec/R-REC-BS.1770)
- Platform summaries from [Soundbridge](https://www.soundbridge.io/mastering-for-streaming-your-2026-platform-guide) and [MasteringBox](https://www.masteringbox.com/learn/mastering-for-streaming)

---

## Verified, not claimed

| What | Evidence |
| :--- | :--- |
| BS.1770-4 loudness, LRA and true peak meet the EBU conformance cases | [`tests/ebu_reference.rs`](crates/forge-dsp/tests/ebu_reference.rs) runs EBU Tech 3341 and 3342 reference signals. True peak uses the BS.1770-4 Annex 2 48-tap 4x polyphase FIR. |
| Delivery reaches every target it reports as passed | Unit tests in [`delivery.rs`](crates/forge-dsp/src/delivery.rs) push quiet, hot and low-sample-rate mixes through each target. |
| DSP stays finite and stable for arbitrary input | [`tests/proptest_invariants.rs`](crates/forge-dsp/tests/proptest_invariants.rs) and [`verify_dsp_invariants_z3.py`](scripts/verify_dsp_invariants_z3.py) pair `proptest` invariants with 17 Z3 SMT checks (`UNSAT` bounds for clamp safety, Walsh-Hadamard orthogonality, FDN Lyapunov contraction, sinc DC unity & signed-weight L1 gain bound (+ negative-lobe overshoot witness), ultrasonic LPF Nyquist guard, tempo-map roundtrips, and M/S correlation bounds). |
| Plugins load and behave in hosts | [CI](.github/workflows/ci.yml) runs pluginval (strictness 5) on every VST3 and clap-validator on every CLAP, on Linux, macOS and Windows. |
| Performance regressions are tracked | [CodSpeed](https://app.codspeed.io/The-40-Thieves/audio-forge) runs `divan 6.1.0` benchmarks across [`forge-dsp`](crates/forge-dsp/benches/dsp.rs), [`forge-vocal`](crates/forge-vocal/benches/vocal.rs) and [`forge-theory`](crates/forge-theory/benches/theory.rs). |

nih-plug's CLAP state-loading bugs are patched in a [vendored copy](vendor/nih-plug/PATCHES.md) until [robbert-vdh/nih-plug#280](https://github.com/robbert-vdh/nih-plug/pull/280) is released, so CI runs the full clap-validator suite. See [SECURITY.md](SECURITY.md).

---

## Modules and what inspired them

These are independent implementations of well-known techniques. They are not clones of, or substitutes for, the commercial products named in the "Inspired by" column.

| Module | What it actually does | Inspired by | Source and tests |
| :--- | :--- | :--- | :--- |
| Spectral de-fizz | 2048-point overlap-add STFT. Detects narrow resonances against a smoothed spectral envelope and attenuates them dynamically, with a capped depth. | oeksound Soothe | [`spectral_defizz.rs`](crates/forge-dsp/src/spectral_defizz.rs) and its unit test (suppresses a harsh whistle) |
| Spectral unmask | Sidechain-keyed per-band attenuation of a target stem, in vocal (200 Hz to 7.5 kHz) or kick (30 to 130 Hz) mode. | Wavesfactory Trackspacer | [`spectral_unmask.rs`](crates/forge-dsp/src/spectral_unmask.rs), proptest totality |
| Phase align | GCC-PHAT cross-correlation over the highest-energy window finds the delay and polarity between two stems. The reported confidence is the energy-normalized correlation at that delay. | Sound Radix Auto-Align | [`phase_align.rs`](crates/forge-dsp/src/phase_align.rs) and its unit tests (exact delay and inverted polarity, a 2 s silent intro, confidence on uncorrelated noise) |
| Vocal double align | 10 ms log-energy and zero-crossing features, aligned with banded (Sakoe-Chiba) DTW whose memory grows linearly with length. Renders the warped double (silent past the end of the dub) and emits REAPER stretch markers. | Synchro Arts VocAlign | [`dtw_align.rs`](crates/forge-dsp/src/dtw_align.rs) and its unit tests (a known stretch, a 10-minute memory bound, a shorter dub) |
| Pitch and formant | YIN F0 tracking with a bypass for unvoiced consonants, LPC formant preservation, diatonic harmonies, and REAPER `<PITCHENV` output. | Melodyne, Auto-Tune | [`forge-vocal`](crates/forge-vocal/src/lib.rs): YIN unit test and proptests |
| Restoration | DC removal, cubic Hermite de-clip, a 50/60 Hz hum notch across 10 harmonics, and vocal de-click, de-plosive and breath gate. | iZotope RX | [`restoration.rs`](crates/forge-dsp/src/restoration.rs), proptest totality |
| Loudness and limiter | BS.1770-4 metering, then gain to target and a 3 ms lookahead true-peak limiter with a final true-peak trim. | FabFilter Pro-L, loudness meters | [`loudness_limiter.rs`](crates/forge-dsp/src/loudness_limiter.rs), EBU reference tests |
| Mastering EQ and tone match | 18-band EQ, plus curves matched to a reference track or to built-in genre tonal-balance targets. | Ozone, Tonal Balance Control | [`elite_dsp.rs`](crates/forge-dsp/src/elite_dsp.rs), [`restoration.rs`](crates/forge-dsp/src/restoration.rs) |
| Transient and tonal split | A 3-band transient/sustain split with independent shaping. | Eventide SplitEQ | [`elite_dsp.rs`](crates/forge-dsp/src/elite_dsp.rs), proptest partition of unity |
| Density and clipper | Upward low-level compression and a 3-band, 4x oversampled, first-order ADAA `tanh` clipper. | oeksound Bloom, multiband clippers | [`elite_dsp.rs`](crates/forge-dsp/src/elite_dsp.rs), ADAA proptests |
| SpaceVerb and preamp | An 8x8 Walsh-Hadamard FDN reverb with ducking and shimmer, plus a small dilated causal WaveNet preamp model. | Valhalla reverbs, NAM-style amp modeling | [`elite_dsp.rs`](crates/forge-dsp/src/elite_dsp.rs), FDN decay and hysteresis proptests |
| Music theory | A voice-leading solver, Neo-Soul and jazz reharmonization, Dilla/MPC micro-timing, audio-to-MIDI drum triggers, and ABC export. | Scaler, Slate Trigger | [`forge-theory`](crates/forge-theory/src/lib.rs): unit test and proptests |
| Stem separation | Dispatches to a local or Colab GPU worker that runs Mel-Band-RoFormer (`FORGE_WORKER_BACKEND`, `FORGE_COLAB_WORKER_URL`). Without a worker it falls back to a basic Rust DSP band split and reports which backend ran. | Stem-splitting services | [`forge-worker`](crates/forge-worker/), [`python-worker/`](python-worker/) |

---

## Architecture

```
audio-forge/
├── crates/
│   ├── forge-core/      # 64-bit planar AudioBuffer, pure-Rust Symphonia 0.6.1 & FFmpeg I/O, TPDF dither, AuditReport
│   ├── forge-dsp/       # Delivery pipeline, BS.1770-4 meter/limiter, sinc/polyphase resampler, de-fizz (ulpf + M/S telemetry), unmask, alignment, RT kernels
│   ├── forge-engine/    # Object-oriented multitrack DAW engine, zero-alloc polyphase output resampler, 12 FX slot models, tempo_map
│   ├── forge-daw/       # GPU-accelerated ForgeStudio DAW UI with AI Track Studio & tempo-map snapping
│   ├── forge-plug/      # Shared nih-plug VST3/CLAP plugin implementations
│   ├── forge-theory/    # Voice leading, reharmonization, groove, drum-to-MIDI, ABC
│   ├── forge-vocal/     # YIN & external F0 pitch tracking, LPC formant-preserving shift, harmonies, REAPER <PITCHENV
│   ├── forge-reaper/    # .RPP builder, OSC control, ISRC validation and tagging, 9-effect JSFX installer
│   ├── forge-worker/    # GPU worker dispatch (local uv worker with f0-track/list-models/warm-cache, Colab, Lyria API)
│   ├── forge-cli/       # `forge` binary
│   └── forge-mcp/       # `forge-mcp` official rmcp 3.11 server (stdio & loopback --http)
├── plugins/forge-*/     # One crate per standalone VST3/CLAP plugin
├── xtask/               # Plugin bundler and installer
├── reaper-jsfx/         # 9 Native REAPER EEL2 JSFX effects
├── python-worker/       # GPU sidecar (pytorch-cu130 index, stem separation, f0-track, restore, vocal-rescue)
└── notebooks/           # Colab worker notebook
```

---

## Quick start

### Deliver from the command line

Build from source with Rust and Cargo. From the repository root, put a copy of your input at `mix.wav` and create the `out` directory. Start with the first command below, then check the printed measurements before choosing another target.

```bash
cargo run --release --bin forge -- deliver mix.wav -o out/master.wav --target spotify
cargo run --release --bin forge -- deliver mix.wav -o out/master.wav --lufs -10 --ceiling-dbtp -1.5
cargo run --release --bin forge -- deliver vocal.wav -o out/vocal.wav --target apple_music --vocal --no-defizz
cargo run --release --bin forge -- deliver mix.wav -o out/master.wav --reference ref.wav
```

`forge deliver` prints each check and exits with code 2 when the master is not ready, which makes it usable as a CI gate.

### Full session from one song

```bash
cargo run --release --bin forge -- ingest raw_track.wav -o ./session_out --bpm 96 --chords "Am9 Fmaj9 Cmaj9 G13"
```

### Individual commands

```bash
cargo run --release --bin forge -- audit track.wav
cargo run --release --bin forge -- restore track.wav -o cleaned.wav --defizz-depth 9.5
cargo run --release --bin forge -- unmask instrumental.wav --sidechain vocal.wav -o unmasked.wav --mode vocal
cargo run --release --bin forge -- phase-align overhead.wav snare_top.wav -o snare_aligned.wav
cargo run --release --bin forge -- vocal lead_vox.wav -o ./vox_out --scale "A minor" --harmonize
cargo run --release --bin forge -- theory --chords "Dm9 G13 Cmaj9 A7" -o chords.mid --style neo-soul --groove dilla
cargo run --release --bin forge -- master mix.wav -o master.wav --target-lufs -14 --ceiling-dbtp -1 --isrc USABC2600001
```

### ForgeStudio DAW

```bash
cargo run --release -p forge-daw
```

Native GPU-accelerated (`wgpu` DX12/Metal/Vulkan with OpenGL fallback) Object-Oriented Mixing, MIDI & Mastering DAW with per-object EQ/fades/FX chains, full parity across all 12 native FX presets (`OpenSoothe` with `ulpf`/M-S/hard mode, `OpenSpacer`, `PhaseMatchEq`, `NeuralPreamp`, `DrumTrigger`, `VocalSurgical`, `VocalTune`, `SubMonoTape`, `SplitEq`, `DensityClipper`, `SpaceVerb`, `MasterLimiter`), an interactive **AI Track Studio** panel, variable `tempo_map` bar/beat grid snapping, Elastic Time-Stretch & Pitch-Shift, 16-voice PolySynth + Piano Roll, Automation Lanes, Aux/Send buses with automatic PDC, live `cpal` playback & zero-alloc polyphase output resampling, 24-bit WAV bounce with BS.1770-4 audit, and batch stem export.

### Plugins

```bash
cargo run --package xtask -- list                            # list the 11 plugins
cargo run --package xtask -- bundle forge-opensoothe --release
cargo run --package xtask -- bundle-all --release            # everything into target/bundled/
cargo run --package xtask -- install --all --release         # copy into system VST3 and CLAP folders
```

| Package | What it does |
| :--- | :--- |
| `forge-opensoothe` | Dynamic spectral resonance suppressor (STFT, 2048-sample / 256-sample low-latency modes, egui GUI) |
| `forge-openspacer` | Sidechain spectral unmasker (vocal over music, kick over bass) |
| `forge-vocal-surgical` | Zero-latency de-click, plosive suppression below 115 Hz, split-band de-esser and breath gate |
| `forge-vocal-tune` | Real-time low-latency YIN + scale-locked dual-grain pitch corrector with formant shift |
| `forge-submono-tape` | Linkwitz-Riley sub mono below 160 Hz, harmonic bass reinforcement, console and tape saturation |
| `forge-master-limiter` | Lookahead 4x/8x true-peak limiter with a BS.1770-4 meter & unity audition |
| `forge-drum-trigger` | Real-time 3-band drum-to-MIDI triggers and a one-finger chord voicer |
| `forge-phase-eq` | Phase and polarity aligner with an 18-band EQ and genre tonal-balance targets |
| `forge-spliteq` | 3-band transient/tonal split equalizer and shaper |
| `forge-density-clipper` | Upward density compressor and a 3-band 4x ADAA soft clipper |
| `forge-spaceverb` | FDN reverb with ducking, shimmer, decay-rate EQ, and a WaveNet `.nam` preamp engine |

---

## License

Licensed under the **Apache License, Version 2.0** ([`LICENSE`](LICENSE)).
