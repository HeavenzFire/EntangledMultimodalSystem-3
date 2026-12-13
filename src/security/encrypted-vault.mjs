import { createCipheriv,createDecipheriv,randomBytes,scrypt as scryptCb } from "node:crypto";
import { promisify } from "node:util";
import { mkdir,readFile,rename,writeFile,chmod } from "node:fs/promises";
import { dirname } from "node:path";
const scrypt=promisify(scryptCb),MAGIC=Buffer.from("HFV1"),AAD=Buffer.from("HeavenzFire.LocalVault.v1");
async function derive(passphrase,salt){if(typeof passphrase!=="string"||passphrase.length<12)throw new TypeError("Passphrase must contain at least 12 characters");return scrypt(passphrase,salt,32,{N:32768,r:8,p:1,maxmem:64*1024*1024});}
export async function encryptBytes(plain,passphrase){const salt=randomBytes(16),iv=randomBytes(12),key=await derive(passphrase,salt);try{const c=createCipheriv("aes-256-gcm",key,iv);c.setAAD(AAD);const ciphertext=Buffer.concat([c.update(Buffer.from(plain)),c.final()]);const tag=c.getAuthTag();return Buffer.concat([MAGIC,salt,iv,tag,ciphertext]);}finally{key.fill(0);}}
export async function decryptBytes(envelope,passphrase){const b=Buffer.from(envelope);if(b.length<48||!b.subarray(0,4).equals(MAGIC))throw new Error("Invalid vault envelope");const key=await derive(passphrase,b.subarray(4,20));try{const d=createDecipheriv("aes-256-gcm",key,b.subarray(20,32));d.setAAD(AAD);d.setAuthTag(b.subarray(32,48));return Buffer.concat([d.update(b.subarray(48)),d.final()]);}finally{key.fill(0);}}
export class EncryptedLocalVault{
 constructor(path){this.path=path;}
 async write(value,passphrase){const envelope=await encryptBytes(Buffer.from(JSON.stringify(value)),passphrase);await mkdir(dirname(this.path),{recursive:true,mode:0o700});const temp=this.path+"."+randomBytes(8).toString("hex")+".tmp";await writeFile(temp,envelope,{mode:0o600,flag:"wx"});try{await chmod(temp,0o600);}catch{}await rename(temp,this.path);try{await chmod(this.path,0o600);}catch{}return{bytes:envelope.length,algorithm:"AES-256-GCM",kdf:"scrypt(N=32768,r=8,p=1)",localOnly:true};}
 async read(passphrase){return JSON.parse((await decryptBytes(await readFile(this.path),passphrase)).toString("utf8"));}
}

[executed on device: ZDH (abdeb9bd-0f47-4f7f-bb39-37b9c1f443b5)]