// Read the locked, platform-filtered Cargo graph from stdin. Include build
// dependencies and crates eliminated by LTO, but not tests or other workspaces.
import { open, opendir, realpath } from 'node:fs/promises';
import { dirname, isAbsolute, relative, resolve, sep } from 'node:path';
import { json } from 'node:stream/consumers';

const cratesIo = 'registry+https://github.com/rust-lang/crates.io-index';

export function dependencies(metadata) {
  const { packages, workspace_members: members, resolve: graph } = metadata;
  const root = packages.find(p => p.name === 'forge-browser' && members.includes(p.id));
  if (!root) throw new Error('Missing forge-browser workspace member');
  const nodes = new Map(graph.nodes.map(node => [node.id, node]));
  const byId = new Map(packages.map(pkg => [pkg.id, pkg]));
  const seen = new Set([root.id]);
  const result = [];
  for (const id of seen) {
    const pkg = byId.get(id);
    const node = nodes.get(id);
    if (!node || !pkg) throw new Error('Incomplete Cargo dependency graph');
    if (pkg.source !== null) result.push(pkg);
    for (const dep of node.deps) {
      if (dep.dep_kinds.some(edge => edge.kind !== 'dev')) seen.add(dep.pkg);
    }
  }
  return result.sort((a, b) => Buffer.compare(Buffer.from(a.id), Buffer.from(b.id)));
}

export function header(pkg) {
  const source = pkg.source === cratesIo
    ? `https://crates.io/crates/${pkg.name}/${pkg.version}`
    : pkg.source;
  const license = pkg.license || (pkg.license_file && 'see ' + pkg.license_file);
  if (!license) throw new Error('Missing license declaration for ' + pkg.name);
  return `${pkg.name} ${pkg.version} (${license}) ${source}`;
}

async function licenseText(root, file) {
  const path = await realpath(resolve(root, file));
  const local = relative(root, path);
  if (!local || local === '..' || local.startsWith('..' + sep) || isAbsolute(local)) {
    throw new Error('License outside crate directory');
  }
  const handle = await open(path, 'r');
  try {
    if (!(await handle.stat()).isFile()) throw new Error('Expected a regular license file');
    const body = await handle.readFile('utf8');
    return body.split('\n').map(line => line.trimEnd()).join('\n').trim();
  } finally {
    await handle.close();
  }
}

async function addLicenses(pkg, notices) {
  const root = await realpath(dirname(pkg.manifest_path));
  const files = new Set();
  if (pkg.license_file) files.add(pkg.license_file);
  for await (const entry of await opendir(root)) {
    if (entry.isFile() && /^(LICENSE|COPYING|NOTICE)/i.test(entry.name)) files.add(entry.name);
  }
  if (!files.size) throw new Error('Missing license for ' + pkg.name);
  for (const file of [...files].sort()) {
    const text = await licenseText(root, file);
    if (!text) throw new Error('Empty license for ' + pkg.name);
    if (!notices.has(text)) notices.set(text, []);
    notices.get(text).push(`${pkg.name} ${pkg.version} / ${file}`);
  }
}

export async function generate(metadata) {
  const notices = new Map();
  const output = ['Audio Forge browser build · third-party notices', ''];
  for (const pkg of dependencies(metadata)) {
    output.push(header(pkg));
    await addLicenses(pkg, notices);
  }
  for (const [body, labels] of notices) output.push('', '='.repeat(72), ...labels, '', body);
  return output.join('\n') + '\n';
}

if (import.meta.main) process.stdout.write(await generate(await json(process.stdin)));
