'use strict';
const STATES=new Set(['available','busy','away','offline']);
class PresenceRegistry {
  constructor({clock=()=>Date.now(),defaultTtlMs=45000,maxTtlMs=300000}={}) {
    Object.assign(this,{clock,defaultTtlMs,maxTtlMs}); this.consent=false;
    this.local={state:'offline',capabilities:[],updatedAt:0}; this.peers=new Map(); this.sequence=0; this.listeners=new Set();
  }
  subscribe(fn) { if(typeof fn!=='function') throw new TypeError('listener must be a function'); this.listeners.add(fn); return ()=>this.listeners.delete(fn); }
  emit(e) { for(const fn of this.listeners) fn(e); }
  grantConsent() { this.consent=true; this.emit({type:'consent',granted:true}); }
  revokeConsent() { this.consent=false; this.local={state:'offline',capabilities:[],updatedAt:this.clock()}; this.sequence++; this.emit({type:'consent',granted:false}); this.emit({type:'local',presence:this.snapshotLocal()}); }
  publish({state='available',capabilities=[],ttlMs=this.defaultTtlMs}={}) {
    if(!this.consent) throw new Error('Presence publication requires explicit consent');
    if(!STATES.has(state)||state==='offline') throw new Error('Invalid published presence state');
    if(!Array.isArray(capabilities)||capabilities.some(x=>typeof x!=='string'||x.length>64)) throw new TypeError('Invalid capabilities');
    if(!Number.isFinite(ttlMs)||ttlMs<1000||ttlMs>this.maxTtlMs) throw new RangeError('Presence TTL out of range');
    const now=this.clock(); this.local={state,capabilities:[...new Set(capabilities)],updatedAt:now,expiresAt:now+ttlMs}; this.sequence++;
    const event={type:'local',presence:this.snapshotLocal(),sequence:this.sequence}; this.emit(event); return event;
  }
  snapshotLocal() {\n    if(this.local.expiresAt&&this.local.expiresAt<=this.clock()) this.local={state:'offline',capabilities:[],updatedAt:this.clock()};\n    return {...this.local,capabilities:[...this.local.capabilities],consent:this.consent};\n  }
  ingest(peerId,presence,sequence) {
    if(typeof peerId!=='string'||!peerId||peerId.length>128) throw new TypeError('Invalid peer id');
    if(!Number.isSafeInteger(sequence)||sequence<1) throw new TypeError('Invalid presence sequence');
    if(!presence||!STATES.has(presence.state)||!Array.isArray(presence.capabilities)) throw new TypeError('Invalid presence payload');
    const old=this.peers.get(peerId); if(old&&sequence<=old.sequence) return false;
    const ttl=Math.min(Math.max(Number(presence.ttlMs)||this.defaultTtlMs,1000),this.maxTtlMs), now=this.clock();
    this.peers.set(peerId,{state:presence.state,capabilities:presence.capabilities.filter(x=>typeof x==='string').slice(0,32),sequence,receivedAt:now,expiresAt:now+ttl});
    this.emit({type:'peer',peerId,presence:this.getPeer(peerId)}); return true;
  }
  getPeer(id) { const p=this.peers.get(id); if(!p)return null; if(p.expiresAt<=this.clock()){this.peers.delete(id);return null;} return {...p,capabilities:[...p.capabilities]}; }
  listPeers() { for(const [id,p] of this.peers) if(p.expiresAt<=this.clock())this.peers.delete(id); return Array.from(this.peers.keys(),peerId=>({peerId,...this.getPeer(peerId)})); }
  removePeer(id) { const ok=this.peers.delete(id); if(ok)this.emit({type:'peer-removed',peerId:id}); return ok; }
  close() { this.revokeConsent(); this.peers.clear(); this.listeners.clear(); }
}
module.exports={PresenceRegistry,PRESENCE_STATES:STATES};
