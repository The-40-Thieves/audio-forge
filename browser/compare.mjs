import {execFileSync} from 'node:child_process';
import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';
const module=new WebAssembly.Module(readFileSync('target/wasm32-unknown-unknown/release/forge_browser.wasm'));
assert.deepEqual(WebAssembly.Module.imports(module),[]);
const wasm=new WebAssembly.Instance(module).exports;
const ptr=wasm.prepare(48000,2,48000);
const src=new Float32Array(wasm.memory.buffer,ptr,96000);
for(let i=0;i<48000;i++){src[i]=[.85,.85,-.85,-.85][i%4];src[48000+i]=i===23999?1:.03125}
assert.equal(wasm.master(-14,-1),0);
const out=new Float32Array(wasm.memory.buffer,ptr,96000);
const buf=execFileSync("cargo",["run","--quiet","--locked","--example","reference"]);
const native=new Float32Array(buf.buffer,buf.byteOffset,buf.byteLength/4);
assert.equal(native.length,out.length);
let max=0;
for(let i=0;i<out.length;i++) max=Math.max(max,Math.abs(native[i]-out[i]));
assert(max<=1e-6);
console.log('Native vs WASM stereo, 96000 samples. Max absolute error',max);
wasm.reset();assert.equal(wasm.master(-14,-1),1);
