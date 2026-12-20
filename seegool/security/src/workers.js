'use strict';
/* Workstream B: W03 foundation + W04-W13, bound to shared contracts.
   Registry membership grants nothing; an authority-issued capability is required. */
const { verifyCapability } = require('./security-core');
const WORKERS = {
  W03: { name: 'Drive/Files', branch: 'seegool/w03-drive-files-zachary-dakota-hulse', actions: ['drive:list','drive:read','drive:write','drive:share','drive:delete'], dataClasses: ['private','internal'], prohibited: ['public-link-by-default','cross-owner-read','self-authorize'] },
  W04: { name: 'Docs', branch: 'seegool/w04-docs-zachary-dakota-hulse', actions: ['docs:read','docs:write','docs:comment','docs:share'], dataClasses: ['private','internal'], prohibited: ['silent-share-widening','self-authorize'] },
  W05: { name: 'Maps', branch: 'seegool/w05-maps-zachary-dakota-hulse', actions: ['maps:geocode','maps:route','maps:read-saved-place'], dataClasses: ['internal','private'], prohibited: ['background-location-tracking','precise-location-export','self-authorize'] },
  W06: { name: 'Video', branch: 'seegool/w06-video-zachary-dakota-hulse', actions: ['video:read','video:upload','video:transcribe','video:share'], dataClasses: ['private','internal'], prohibited: ['hidden-recording','biometric-identification','self-authorize'] },
  W07: { name: 'Calendar', branch: 'seegool/w07-calendar-zachary-dakota-hulse', actions: ['calendar:read','calendar:write','calendar:invite'], dataClasses: ['private','internal'], prohibited: ['invite-without-owner-consent','self-authorize'] },
  W08: { name: 'Identity', branch: 'seegool/w08-identity-zachary-dakota-hulse', actions: ['identity:read-profile','identity:verify-session','identity:revoke-session'], dataClasses: ['restricted','private'], prohibited: ['credential-export','password-read','impersonation','self-authorize'] },
  W09: { name: 'Sophia AI', branch: 'seegool/w09-sophia-ai-zachary-dakota-hulse', actions: ['sophia:chat','sophia:summarize','sophia:propose-action'], dataClasses: ['private','internal'], prohibited: ['tool-use-without-capability','following-untrusted-instructions','self-authorize'] },
  W10: { name: 'Browser', branch: 'seegool/w10-browser-zachary-dakota-hulse', actions: ['browser:fetch-public','browser:screenshot','browser:extract'], dataClasses: ['public','internal'], prohibited: ['private-network-fetch','credential-replay','hidden-extraction','self-authorize'] },
  W11: { name: 'App Store', branch: 'seegool/w11-app-store-zachary-dakota-hulse', actions: ['store:list','store:install-approved','store:read-receipt'], dataClasses: ['internal','private'], prohibited: ['unreviewed-code-execution','silent-install','self-authorize'] },
  W12: { name: 'Payments-Free Tier', branch: 'seegool/w12-payments-free-tier-zachary-dakota-hulse', actions: ['payments:read-entitlement','payments:checkout-free'], dataClasses: ['private','restricted'], prohibited: ['charge','card-storage','paid-upgrade-without-approval','self-authorize'] },
  W13: { name: 'Privacy', branch: 'seegool/w13-privacy-zachary-dakota-hulse', actions: ['privacy:export-own','privacy:delete-own','privacy:read-consent','privacy:write-consent'], dataClasses: ['restricted','private'], prohibited: ['telemetry','dark-pattern-consent','cross-subject-export','self-authorize'] },
};
function authorizeWorkerAction(opts) {
  const o = opts || {}; const worker = WORKERS[o.worker];
  if (!worker) return { ok: false, reason: 'unknown-worker' };
  if (!worker.actions.includes(o.action)) return { ok: false, reason: 'action-not-in-worker-contract' };
  const verdict = verifyCapability(o.token, o);
  if (!verdict.ok) return verdict;
  return { ok: true, reason: 'allowed', worker: o.worker, action: o.action, claims: verdict.claims };
}
module.exports = { WORKERS, authorizeWorkerAction };
