/**
 * Low-overhead CPU + optional WebGL2 GPU timer profiler.
 * GPU queries are polled asynchronously; disjoint samples are discarded.
 */
export class PerformanceProfiler {
  constructor({ capacity = 240, now = () => performance.now(), gl = null } = {}) {
    this.capacity = capacity; this.now = now; this.cpu = new Map(); this.longTasks = [];
    this.gl = gl; this.gpu = []; this.pending = []; this.ext = gl?.getExtension?.("EXT_disjoint_timer_query_webgl2") ?? null;
    this.observer = null;
    if (typeof PerformanceObserver !== "undefined") {
      try { this.observer = new PerformanceObserver(list => { for (const e of list.getEntries()) this.longTasks.push(e.duration); }); this.observer.observe({ type:"longtask", buffered:true }); } catch {}
    }
  }
  start(label) { return { label, startedAt: this.now() }; }
  end(token) {
    if (!token || typeof token.label !== "string" || !Number.isFinite(token.startedAt)) throw new TypeError("invalid profiling token");
    const duration = Math.max(0, this.now() - token.startedAt);
    const values = this.cpu.get(token.label) ?? []; values.push(duration);
    if (values.length > this.capacity) values.shift(); this.cpu.set(token.label, values); return duration;
  }
  measure(label, fn) {
    const token = this.start(label);
    try { const result = fn(); if (result?.then) return result.finally(() => this.end(token)); this.end(token); return result; }
    catch (error) { this.end(token); throw error; }
  }
  beginGpu(label) {
    if (!this.gl || !this.ext) return null;
    const query = this.gl.createQuery(); this.gl.beginQuery(this.ext.TIME_ELAPSED_EXT, query);
    return { label, query };
  }
  endGpu(token) { if (token && this.gl && this.ext) { this.gl.endQuery(this.ext.TIME_ELAPSED_EXT); this.pending.push(token); } }
  pollGpu() {
    if (!this.gl || !this.ext) return [];
    const gl=this.gl, ext=this.ext, disjoint=gl.getParameter(ext.GPU_DISJOINT_EXT), completed=[];
    for (let i=this.pending.length-1;i>=0;i--) {
      const item=this.pending[i];
      if (!gl.getQueryParameter(item.query, gl.QUERY_RESULT_AVAILABLE)) continue;
      const ns=gl.getQueryParameter(item.query, gl.QUERY_RESULT);
      gl.deleteQuery(item.query); this.pending.splice(i,1);
      if (!disjoint && Number.isFinite(ns)) { const sample={label:item.label,durationMs:ns/1e6}; this.gpu.push(sample); if(this.gpu.length>this.capacity)this.gpu.shift(); completed.push(sample); }
    }
    return completed;
  }
  report() {
    const summarize = values => { const s=[...values].sort((a,b)=>a-b); if(!s.length)return {count:0,meanMs:0,p50Ms:0,p95Ms:0,maxMs:0};
      const sum=s.reduce((a,b)=>a+b,0); return {count:s.length,meanMs:sum/s.length,p50Ms:s[Math.floor((s.length-1)*.5)],p95Ms:s[Math.ceil(s.length*.95)-1],maxMs:s[s.length-1]}; };
    return Object.freeze({ cpu:Object.fromEntries([...this.cpu].map(([k,v])=>[k,summarize(v)])),
      gpu:Object.fromEntries([...new Set(this.gpu.map(x=>x.label))].map(k=>[k,summarize(this.gpu.filter(x=>x.label===k).map(x=>x.durationMs))])),
      longTaskCount:this.longTasks.length,longTaskTotalMs:this.longTasks.reduce((a,b)=>a+b,0),gpuTimerSupported:!!this.ext,pendingGpuQueries:this.pending.length });
  }
  dispose() { this.observer?.disconnect(); if(this.gl) for(const q of this.pending)this.gl.deleteQuery(q.query); this.pending=[]; }
}
