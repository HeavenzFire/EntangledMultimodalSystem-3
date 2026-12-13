'use strict';
const PROTOCOL = 'heavenzfire.peerlink/1';
const encoder = new TextEncoder(), decoder = new TextDecoder();
function canonical(v) {
  if (Array.isArray(v)) return '[' + v.map(canonical).join(',') + ']';
  if (v && typeof v === 'object') return '{' + Object.keys(v).sort().map(k => JSON.stringify(k) + ':' + canonical(v[k])).join(',') + '}';
  return JSON.stringify(v);
}
function b64(bytes) { let s=''; for (const b of bytes) s+=String.fromCharCode(b); return btoa(s); }
function un64(s) { return Uint8Array.from(atob(s), c=>c.charCodeAt(0)); }
function hex(bytes) { return Array.from(bytes,b=>b.toString(16).padStart(2,'0')).join(''); }
async function sha(cryptoApi, data) { return new Uint8Array(await cryptoApi.subtle.digest('SHA-256',data)); }
async function fingerprintPublicKey(jwk, cryptoApi=globalThis.crypto) { return hex(await sha(cryptoApi,encoder.encode(canonical(jwk)))); }
async function createIdentity(cryptoApi=globalThis.crypto) {
  if (!cryptoApi?.subtle) throw new Error('WebCrypto is required');
  const pair=await cryptoApi.subtle.generateKey({name:'ECDSA',namedCurve:'P-256'},true,['sign','verify']);
  const publicKey=await cryptoApi.subtle.exportKey('jwk',pair.publicKey);
  return {publicKey,privateKey:pair.privateKey,fingerprint:await fingerprintPublicKey(publicKey,cryptoApi)};
}
async function createHandshake(identity,cryptoApi=globalThis.crypto) {
  const pair=await cryptoApi.subtle.generateKey({name:'ECDH',namedCurve:'P-256'},true,['deriveBits']);
  const unsigned={protocol:PROTOCOL,identityPublicKey:identity.publicKey,fingerprint:identity.fingerprint,
    ephemeralPublicKey:await cryptoApi.subtle.exportKey('jwk',pair.publicKey),
    nonce:b64(cryptoApi.getRandomValues(new Uint8Array(24))),issuedAt:Date.now()};
  if (!identity.privateKey) throw new Error('Identity private signing key is unavailable');
  const signature=await cryptoApi.subtle.sign({name:'ECDSA',hash:'SHA-256'},identity.privateKey,encoder.encode(canonical(unsigned)));
  return {hello:{...unsigned,signature:b64(new Uint8Array(signature))},ephemeralPrivateKey:pair.privateKey};
}
async function verifyHandshake(hello,pinned,cryptoApi=globalThis.crypto) {
  if (!hello || hello.protocol!==PROTOCOL) throw new Error('Unsupported PeerLink protocol');
  if (!pinned || hello.fingerprint!==pinned) throw new Error('Peer identity fingerprint mismatch');
  if (!Number.isFinite(hello.issuedAt) || Math.abs(Date.now()-hello.issuedAt)>120000) throw new Error('Handshake expired');
  if (await fingerprintPublicKey(hello.identityPublicKey,cryptoApi)!==pinned) throw new Error('Identity key does not match pinned fingerprint');
  const {signature,...unsigned}=hello;
  const key=await cryptoApi.subtle.importKey('jwk',hello.identityPublicKey,{name:'ECDSA',namedCurve:'P-256'},false,['verify']);
  const ok=await cryptoApi.subtle.verify({name:'ECDSA',hash:'SHA-256'},key,un64(signature),encoder.encode(canonical(unsigned)));
  if (!ok) throw new Error('Handshake signature invalid');
}
async function establishSecureChannel(local,remote,pinned,cryptoApi=globalThis.crypto) {
  await verifyHandshake(local.hello,local.hello.fingerprint,cryptoApi);
  await verifyHandshake(remote,pinned,cryptoApi);
  const pub=await cryptoApi.subtle.importKey('jwk',remote.ephemeralPublicKey,{name:'ECDH',namedCurve:'P-256'},false,[]);
  const shared=await cryptoApi.subtle.deriveBits({name:'ECDH',public:pub},local.ephemeralPrivateKey,256);
  const transcript=encoder.encode(canonical([local.hello,remote].sort((a,b)=>a.fingerprint.localeCompare(b.fingerprint))));
  const salt=await sha(cryptoApi,transcript);
  const material=await cryptoApi.subtle.importKey('raw',shared,'HKDF',false,['deriveKey']);
  const derive=(from,to)=>cryptoApi.subtle.deriveKey({name:'HKDF',hash:'SHA-256',salt,info:encoder.encode(PROTOCOL+'/'+from+'->'+to)},material,{name:'AES-GCM',length:256},false,['encrypt','decrypt']);
  const [sendKey,receiveKey]=await Promise.all([derive(local.hello.fingerprint,remote.fingerprint),derive(remote.fingerprint,local.hello.fingerprint)]);
  return new EncryptedChannel({cryptoApi,sendKey,receiveKey,sessionId:hex(await sha(cryptoApi,transcript)).slice(0,32)});
}
class EncryptedChannel {
  constructor({cryptoApi,sendKey,receiveKey,sessionId}) { Object.assign(this,{crypto:cryptoApi,sendKey,receiveKey,sessionId}); this.sendSequence=0n; this.receiveSequence=-1n; this.closed=false; }
  nonce(n) { const iv=new Uint8Array(12); new DataView(iv.buffer).setBigUint64(4,n,false); return iv; }
  async encrypt(value) {
    if (this.closed) throw new Error('Secure channel is closed');
    const seq=this.sendSequence++, aad=encoder.encode(this.sessionId+':'+seq);
    const data=encoder.encode(JSON.stringify(value));
    const encrypted=await this.crypto.subtle.encrypt({name:'AES-GCM',iv:this.nonce(seq),additionalData:aad,tagLength:128},this.sendKey,data);
    return {protocol:PROTOCOL,sessionId:this.sessionId,sequence:seq.toString(),ciphertext:b64(new Uint8Array(encrypted))};
  }
  async decrypt(packet) {
    if (this.closed) throw new Error('Secure channel is closed');
    if (!packet || packet.protocol!==PROTOCOL || packet.sessionId!==this.sessionId) throw new Error('Invalid secure envelope');
    if (!/^(0|[1-9][0-9]*)$/.test(packet.sequence)) throw new Error('Invalid sequence');
    const seq=BigInt(packet.sequence);
    if (seq<=this.receiveSequence) throw new Error('Replay or out-of-order packet rejected');
    const aad=encoder.encode(this.sessionId+':'+seq);
    const plain=await this.crypto.subtle.decrypt({name:'AES-GCM',iv:this.nonce(seq),additionalData:aad,tagLength:128},this.receiveKey,un64(packet.ciphertext));
    this.receiveSequence=seq;
    return JSON.parse(decoder.decode(plain));
  }
  close() { this.closed=true; this.sendKey=null; this.receiveKey=null; }
}
module.exports={PROTOCOL,canonical,createIdentity,createHandshake,verifyHandshake,establishSecureChannel,EncryptedChannel,fingerprintPublicKey};
