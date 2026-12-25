// Retain the complete target dependency set, including libraries eliminated by LTO.
import {execFileSync} from 'node:child_process';
import {dirname,join} from 'node:path';
import {readdirSync,readFileSync} from 'node:fs';
const {packages}=JSON.parse(execFileSync('cargo',['metadata','--locked','--offline','--format-version','1','--filter-platform','wasm32-unknown-unknown'],{encoding:'utf8',maxBuffer:16*1024*1024}));
const notices=new Map();
const output=['Audio Forge browser build · third-party notices','Registry sources are unmodified. Each crate page links to the corresponding source.',''];
for(const pkg of packages.filter(p=>p.source).sort((a,b)=>a.id<b.id?-1:1)){
 const root=dirname(pkg.manifest_path);
 const files=readdirSync(root,{withFileTypes:true}).filter(f=>f.isFile()&&/^(LICENSE|COPYING|NOTICE)/i.test(f.name)).map(f=>f.name).sort();
 if(!files.length) throw Error('Missing license for '+pkg.name);
 const label=pkg.name+' '+pkg.version;
 output.push(label+' ('+pkg.license+') https://crates.io/crates/'+pkg.name+'/'+pkg.version);
 for(const f of files){
  const license=readFileSync(join(root,f),'utf8').replace(/\r\n/g,'\n').replace(/[ \t]+$/gm,'').trim();
  if(!license)throw Error('Empty license for '+pkg.name);
  if(!notices.has(license))notices.set(license,[]);
  notices.get(license).push(label+' / '+f);
 }
}
for(const [body,labels] of notices)output.push('','='.repeat(72),...labels,'',body);
process.stdout.write(output.join('\n')+'\n');
