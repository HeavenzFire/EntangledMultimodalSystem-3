'use strict';
const { sign, verify } = require('node:crypto');
function stable(value) {
  if (Array.isArray(value)) return `[${value.map(stable).join(',')}]`;
  if (value && typeof value === 'object') return `{${Object.keys(value).sort().map(k => `${JSON.stringify(k)}:${stable(value[k])}`).join(',')}}`;
  return JSON.stringify(value);
}
function canonicalizeManifest(manifest) { return Buffer.from(stable(manifest), 'utf8'); }
function signManifest(manifest, privateKey) { return sign(null, canonicalizeManifest(manifest), privateKey).toString('base64'); }
function verifyManifest(manifest, signature, publicKey) {
  try { return verify(null, canonicalizeManifest(manifest), publicKey, Buffer.from(signature, 'base64')); }
  catch { return false; }
}
module.exports = { canonicalizeManifest, signManifest, verifyManifest };
