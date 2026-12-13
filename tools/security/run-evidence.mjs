import { spawnSync } from "node:child_process";
import { mkdir, writeFile } from "node:fs/promises";
await mkdir("evidence/security",{recursive:true});
const run=spawnSync(process.execPath,["--test","--test-reporter=tap","tests/security.test.mjs"],{encoding:"utf8"});
await writeFile("evidence/security/test-results.tap",run.stdout+(run.stderr||""),"utf8");
if(run.status!==0){process.stderr.write(run.stderr||run.stdout);process.exit(run.status??1);}
process.stdout.write(run.stdout);

[executed on device: ZDH (abdeb9bd-0f47-4f7f-bb39-37b9c1f443b5)]