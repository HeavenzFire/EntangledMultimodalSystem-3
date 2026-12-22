/**
 * Distance/priority LOD scheduler with hysteresis, concurrency bounds and cancellation.
 * Adapter contract: load({signal, level, key}) -> Promise<resource>; dispose(resource).
 */
export class LodStreamer {
  constructor({ levels, load, dispose = () => {}, maxConcurrent = 2, maxResident = 64,
    enterScale = 1, exitScale = 1.18 } = {}) {
    if (!Array.isArray(levels) || levels.length < 2 || typeof load !== "function") throw new TypeError("levels and load adapter are required");
    this.levels=[...levels]; this.load=load; this.disposeResource=dispose; this.maxConcurrent=maxConcurrent; this.maxResident=maxResident;
    this.enterScale=enterScale; this.exitScale=exitScale; this.records=new Map(); this.queue=[]; this.active=0; this.sequence=0;
  }
  desiredLevel(distance, thresholds, previous = null) {
    if (!(distance >= 0) || !Array.isArray(thresholds) || thresholds.length !== this.levels.length-1) throw new RangeError("invalid distance or thresholds");
    let index=thresholds.findIndex(t=>distance<t); if(index<0)index=this.levels.length-1;
    if(previous!==null && Number.isInteger(previous)) {
      while(index>previous && distance<thresholds[previous]*this.exitScale) index--;
      while(index<previous && distance>thresholds[index]*this.enterScale) index++;
    }
    return index;
  }
  request(key, level, priority = 0) {
    const existing=this.records.get(key);
    if(existing?.level===level && (existing.state==="ready"||existing.state==="queued"||existing.state==="loading")) return existing.promise ?? Promise.resolve(existing.resource);
    if(existing?.controller) existing.controller.abort("superseded");
    const controller=new AbortController(), record={key,level,state:"queued",controller,resource:null,promise:null,lastUsed:++this.sequence};
    this.records.set(key,record);
    record.promise=new Promise((resolve,reject)=>{record.resolve=resolve;record.reject=reject;});
    this.queue.push({record,priority,sequence:this.sequence}); this.queue.sort((a,b)=>b.priority-a.priority||a.sequence-b.sequence);
    this.pump(); return record.promise;
  }
  pump() {
    while(this.active<this.maxConcurrent && this.queue.length) {
      const {record}=this.queue.shift(); if(record.controller.signal.aborted || this.records.get(record.key)!==record) continue;
      this.active++; record.state="loading";
      Promise.resolve().then(()=>this.load({signal:record.controller.signal,level:this.levels[record.level],key:record.key}))
        .then(resource=>{ if(record.controller.signal.aborted || this.records.get(record.key)!==record){this.disposeResource(resource);record.reject(new DOMException("Superseded","AbortError"));return;}
          record.resource=resource;record.state="ready";record.lastUsed=++this.sequence;record.resolve(resource);this.evict(); })
        .catch(error=>{record.state="error";record.reject(error);})
        .finally(()=>{this.active--;this.pump();});
    }
  }
  evict() {
    const ready=[...this.records.values()].filter(r=>r.state==="ready").sort((a,b)=>a.lastUsed-b.lastUsed);
    while(ready.length>this.maxResident){const r=ready.shift();this.records.delete(r.key);this.disposeResource(r.resource);}
  }
  release(key) { const r=this.records.get(key); if(!r)return false; r.controller?.abort("released"); if(r.resource)this.disposeResource(r.resource); this.records.delete(key); return true; }
  dispose() { for(const key of [...this.records.keys()])this.release(key); this.queue=[]; }
  snapshot() { return Object.freeze({resident:[...this.records.values()].filter(r=>r.state==="ready").length,queued:this.queue.length,active:this.active,states:Object.fromEntries([...this.records].map(([k,v])=>[k,v.state]))}); }
}
