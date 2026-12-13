import { readFile } from "node:fs/promises";
import { createHash } from "node:crypto";
const path=process.argv[2];if(!path){console.error("Usage: node tools/verify-ledger.mjs <audit.jsonl>");process.exit(2);}
const lines=(await readFile(path,"utf8")).split(/\r?\n/).filter(Boolean);let previous="0".repeat(64);
for(let i=0;i<lines.length;i++){const {digest,...entry}=JSON.parse(lines[i]);const expected=createHash("sha256").update(JSON.stringify(entry)).digest("hex");
 if(entry.previous!==previous||digest!==expected){console.error("INVALID at line "+(i+1));process.exit(1);}previous=digest;}
console.log(JSON.stringify({valid:true,entries:lines.length,head:previous}));

[executed on device: ZDH (abdeb9bd-0f47-4f7f-bb39-37b9c1f443b5)]