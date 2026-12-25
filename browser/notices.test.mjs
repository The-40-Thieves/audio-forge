import assert from 'node:assert/strict';
import test from 'node:test';
import { dependencies, header } from './notices.mjs';

const library = {
  id: 'lib',
  name: 'example',
  version: '1.0.0',
  license: 'MIT',
  source: 'registry+https://github.com/rust-lang/crates.io-index',
};

test('walk only the browser build graph, including shared and build dependencies once', () => {
  const edge = (pkg, kind = null) => ({ pkg, dep_kinds: [{ kind }] });
  const metadata = {
    workspace_members: ['root', 'other'],
    packages: [
      { id: 'root', name: 'forge-browser', source: null },
      { id: 'core', name: 'forge-core', source: null },
      { ...library, id: 'off-target' },
      library,
    ],
    resolve: {
      nodes: [
        { id: 'root', deps: [edge('core'), edge('lib', 'build'), edge('test-only', 'dev')] },
        { id: 'core', deps: [edge('lib')] },
        { id: 'lib', deps: [] },
        { id: 'other', deps: [edge('off-target')] },
      ],
    },
  };
  assert.deepEqual(dependencies(metadata), [library]);
  metadata.resolve.nodes.pop();
  metadata.resolve.nodes.pop();
  assert.throws(() => dependencies(metadata), /Incomplete Cargo/);
});

test('only crates.io packages link to crates.io', () => {
  assert.equal(header(library), 'example 1.0.0 (MIT) https://crates.io/crates/example/1.0.0');
  for (const source of ['git+https://example.org/lib#abc', 'registry+https://example.org/index']) {
    assert.equal(header({ ...library, source }), 'example 1.0.0 (MIT) ' + source);
  }
});

test('license-file is attributed when there is no SPDX expression', () => {
  const pkg = { ...library, license: null };
  assert.match(header({ ...pkg, license_file: 'terms.txt' }), /see terms\.txt/);
  assert.throws(() => header(pkg), /Missing license declaration/);
});
