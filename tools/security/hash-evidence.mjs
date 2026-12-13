import { readFile, writeFile, mkdir } from "node:fs/promises";
import { createHash } from "node:crypto";
const files=[
["src/security/egress-policy.mjs","src/security/egress-policy.mjs"],
["src/security/media-guardian.mjs","src/security/media-guardian.mjs"],
["src/security/encrypted-vault.mjs","src/security/encrypted-vault.mjs"],
["src/security/index.mjs","src/security/index.mjs"],
["tests/security.test.mjs","tests/security.test.mjs"],
["tools/verify-ledger.mjs","tools/security/verify-ledger.mjs"],
["tools/hash-evidence.mjs","tools/security/hash-evidence.mjs"],
["tools/run-evidence.mjs","tools/security/run-evidence.mjs"],
["README.md","src/security/README.md"],
["THREAT-MODEL.md","docs/security/SOPHIA-ROOM-THREAT-MODEL.md"],
["security-headers.example.txt","docs/security/security-headers.example.txt"],
["evidence/security/test-results.tap","evidence/security/test-results.tap"]];
const lines=[];for(const [local,repoPath] of files){const b=await readFile(local);lines.push(createHash("sha256").update(b).digest("hex")+"  "+repoPath);}
await mkdir("evidence/security",{recursive:true});await writeFile("evidence/security/SHA256SUMS.txt",lines.join("\n")+"\n");

[executed on device: ZDH (abdeb9bd-0f47-4f7f-bb39-37b9c1f443b5)]