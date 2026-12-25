# Browser mastering

The `forge-browser` workspace member builds the existing `forge_dsp` loudness limiter as a self-contained WebAssembly module. It runs offline in a dedicated worker. The module has no imports or file access.

From the repository root, use Node.js 24 or newer and the Rust `wasm32-unknown-unknown` target. The comparison pipes binary PCM directly to Node. Use a POSIX shell or PowerShell 7.4 or newer.

```sh
cargo test --locked -p forge-browser
cargo clippy --locked -p forge-browser --all-targets -- -D warnings
cargo build --locked -p forge-browser --profile browser --target wasm32-unknown-unknown
cargo run --locked --quiet -p forge-browser --example reference | node browser/compare.mjs
cargo test --locked -p forge-browser --example notices
cargo run --locked --quiet -p forge-browser --example notices > target/THIRD-PARTY.txt
```

Distribute `target/wasm32-unknown-unknown/browser/forge_browser.wasm` with the project license, notice and generated third-party notices. Generate notices only from the trusted local checkout. The notice generator repeats the locked browser build, including cached artifacts. It uses only the package IDs reported by this build to look up license files in Cargo metadata. The comparison checks both channels against a native render of the same intersample and impulse test signal at a tolerance of 0.000001.

Call `prepare(rate, channels, frames)` with 44100 or 48000 Hz, one or two channels and 0.5 through 30 seconds. Zero indicates invalid dimensions. Write planar Float32 PCM to the returned byte offset in exported memory. Call `master(target, ceiling)` with −30 to −8 LUFS and −6 to −0.1 dBTP. Return codes are 0 for success, 1 for invalid parameters or missing input, 2 for invalid PCM and 3 for processing failure. Reacquire the memory view after processing because the heap can grow. Copy the result before calling `reset()` or preparing the next input.

Decoding, stereo matrix processing and monitor volume belong to the browser host. The bridge performs offline loudness processing and does not perform model-based stem separation.
