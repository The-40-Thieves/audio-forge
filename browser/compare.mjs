// Pipe the native reference renderer's little-endian output to stdin.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const frames = 48_000;
const native = readFileSync(0);
assert.equal(native.length, frames * 2 * Float32Array.BYTES_PER_ELEMENT);
const bytes = readFileSync('target/wasm32-unknown-unknown/browser/forge_browser.wasm');
const module = new WebAssembly.Module(bytes);
assert.deepEqual(WebAssembly.Module.imports(module), []);
const wasm = new WebAssembly.Instance(module).exports;
const ptr = wasm.prepare(48_000, 2, frames);
assert.notEqual(ptr, 0);

const input = new Float32Array(wasm.memory.buffer, ptr, frames * 2);
const wave = Float32Array.of(0.85, 0.85, -0.85, -0.85);
for (let offset = 0; offset < frames; offset += wave.length) {
  input.set(wave, offset);
}
input.fill(0.03125, frames);
input.set([1], frames + 23_999);

assert.equal(wasm.master(-14, -1), 0);
const output = new Float32Array(wasm.memory.buffer, ptr, frames * 2);
let maximum = 0;
for (const [index, sample] of output.entries()) {
  maximum = Math.max(maximum, Math.abs(native.readFloatLE(index * 4) - sample));
}
assert(maximum <= 1e-6);
console.log('Native vs WASM stereo, 96000 samples. Max absolute error', maximum);
wasm.reset();
assert.equal(wasm.master(-14, -1), 1);
