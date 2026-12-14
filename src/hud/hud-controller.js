'use strict';
const { PANEL_IDS } = require('./panel-registry');
const MAX_ROWS=5, MAX_TEXT=160, DEFAULT_STALE_AFTER_MS=15_000;
function cleanText(value,fallback='—'){
 if(value===null||value===undefined)return fallback;
 return String(value).replace(/[\p{Cc}\p{Cf}\p{Zl}\p{Zp}]/gu,' ').replace(/ +/g,' ').trim().slice(0,MAX_TEXT)||fallback;
}
function normalizeMetric(metric){
 if(typeof metric==='string')return Object.freeze({label:'STATE',value:cleanText(metric)});
 if(!metric||typeof metric!=='object'||Array.isArray(metric))return Object.freeze({label:'STATE',value:'—'});
 return Object.freeze({label:cleanText(metric.label,'METRIC').toUpperCase().slice(0,32),value:cleanText(metric.value)});
}
class HudController{
 constructor(options={}){
  if(options.clock!==undefined&&typeof options.clock!=='function')throw new TypeError('clock must be a function');
  this.clock=options.clock||(()=>Date.now());
  this.staleAfterMs=Number.isFinite(options.staleAfterMs)?Math.max(1,options.staleAfterMs):DEFAULT_STALE_AFTER_MS;
  this.listeners=new Set();this.revision=0;this.notificationFailures=[];
  this.state=Object.fromEntries(PANEL_IDS.map(id=>[id,Object.freeze({id,status:'UNKNOWN',headline:'AWAITING TELEMETRY',metrics:Object.freeze([]),updatedAt:null,source:'none'})]));
 }
 subscribe(listener){if(typeof listener!=='function')throw new TypeError('listener must be a function');this.listeners.add(listener);return()=>this.listeners.delete(listener);}
 snapshot(now=this.clock()){
  if(!Number.isFinite(now)||now<0)throw new TypeError('snapshot time must be a non-negative finite number');
  const panels=PANEL_IDS.map(id=>{const panel=this.state[id],futureDated=panel.updatedAt!==null&&now<panel.updatedAt,ageMs=panel.updatedAt===null?null:Math.max(0,now-panel.updatedAt),stale=futureDated||(ageMs!==null&&ageMs>this.staleAfterMs);return Object.freeze({...panel,status:stale?'STALE':panel.status,ageMs});});
  return Object.freeze({revision:this.revision,generatedAt:now,panels:Object.freeze(panels)});
 }
 notify(view){
  const failures=[];
  for(const listener of [...this.listeners])try{listener(view);}catch(error){failures.push(Object.freeze({message:cleanText(error&&error.message,'subscriber failed')}));}
  this.notificationFailures=failures;
 }
 getNotificationFailures(){return Object.freeze(this.notificationFailures.slice());}
 update(panelId,payload){
  if(!PANEL_IDS.includes(panelId))throw new RangeError(`Unknown HUD panel: ${panelId}`);
  if(!payload||typeof payload!=='object'||Array.isArray(payload))throw new TypeError('panel payload must be an object');
  const updatedAt=Number.isFinite(payload.updatedAt)?payload.updatedAt:this.clock();
  if(!Number.isFinite(updatedAt)||updatedAt<0)throw new TypeError('updatedAt must be a non-negative finite number');
  const requestedStatus=payload.online===true?'ONLINE':payload.online===false?'OFFLINE':payload.status==='DEGRADED'?'DEGRADED':'UNKNOWN';
  const metrics=Array.isArray(payload.metrics)?Object.freeze(payload.metrics.slice(0,MAX_ROWS).map(normalizeMetric)):Object.freeze([]);
  this.state[panelId]=Object.freeze({id:panelId,status:requestedStatus,headline:cleanText(payload.headline,'NO STATUS REPORTED'),metrics,updatedAt,source:cleanText(payload.source,'unspecified')});
  this.revision+=1;const view=this.snapshot();this.notify(view);return view;
 }
 clear(panelId){
  if(!PANEL_IDS.includes(panelId))throw new RangeError(`Unknown HUD panel: ${panelId}`);
  this.state[panelId]=Object.freeze({id:panelId,status:'UNKNOWN',headline:'AWAITING TELEMETRY',metrics:Object.freeze([]),updatedAt:null,source:'none'});
  this.revision+=1;const view=this.snapshot();this.notify(view);return view;
 }
}
module.exports={HudController,cleanText,normalizeMetric,DEFAULT_STALE_AFTER_MS};
