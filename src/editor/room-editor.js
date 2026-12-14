'use strict';

const FORMAT = 'heavenzfire.room-layout';
const VERSION = 1;
const EPSILON = 1e-8;

function finite(value, name) {
  if (typeof value !== 'number' || !Number.isFinite(value)) throw new TypeError(`${name} must be a finite number`);
  return value;
}
function positive(value, name) {
  finite(value, name);
  if (value <= 0) throw new RangeError(`${name} must be greater than zero`);
  return value;
}
function nonNegative(value, name) {
  finite(value, name);
  if (value < 0) throw new RangeError(`${name} must not be negative`);
  return value;
}
function clone(value) { return JSON.parse(JSON.stringify(value)); }
function normalizeItem(item) {
  if (!item || typeof item !== 'object' || Array.isArray(item)) throw new TypeError('item must be an object');
  if (typeof item.id !== 'string' || !item.id.trim()) throw new TypeError('item.id must be a non-empty string');
  if (typeof item.type !== 'string' || !item.type.trim()) throw new TypeError('item.type must be a non-empty string');
  const p = item.position || {};
  const s = item.size || {};
  return {
    id: item.id, type: item.type,
    position: { x: finite(p.x ?? 0, 'position.x'), z: finite(p.z ?? 0, 'position.z'), y: finite(p.y ?? 0, 'position.y') },
    size: { width: positive(s.width ?? 1, 'size.width'), depth: positive(s.depth ?? 1, 'size.depth'), height: positive(s.height ?? 1, 'size.height') },
    rotation: finite(item.rotation ?? 0, 'rotation'),
    properties: item.properties && typeof item.properties === 'object' && !Array.isArray(item.properties) ? clone(item.properties) : {},
    nav: item.nav === undefined ? { blocks: true, clearance: 1 } : { blocks: item.nav.blocks !== false, clearance: nonNegative(item.nav.clearance ?? 1, 'nav.clearance') },
  };
}
function rotatePoint(x, z, angle) {
  const c = Math.cos(angle), s = Math.sin(angle);
  return { x: x * c - z * s, z: x * s + z * c };
}
function corners(item, inflate = 0) {
  const hx = item.size.width / 2 + inflate, hz = item.size.depth / 2 + inflate;
  return [[-hx,-hz],[hx,-hz],[hx,hz],[-hx,hz]].map(([x,z]) => {
    const r = rotatePoint(x,z,item.rotation);
    return { x: r.x + item.position.x, z: r.z + item.position.z };
  });
}
function axes(poly) {
  return poly.map((p,i) => { const q=poly[(i+1)%poly.length]; const dx=q.x-p.x, dz=q.z-p.z; const n=Math.hypot(dx,dz); return {x:-dz/n,z:dx/n}; });
}
function project(poly, axis) {
  const values=poly.map(p=>p.x*axis.x+p.z*axis.z);
  return [Math.min(...values),Math.max(...values)];
}
function overlaps(a,b) {
  const pa=corners(a), pb=corners(b);
  for (const axis of [...axes(pa),...axes(pb)]) {
    const [amin,amax]=project(pa,axis), [bmin,bmax]=project(pb,axis);
    if (amax <= bmin + EPSILON || bmax <= amin + EPSILON) return false;
  }
  return true;
}
function pointInPolygon(point, poly) {
  let inside=false;
  for(let i=0,j=poly.length-1;i<poly.length;j=i++) {
    const a=poly[i],b=poly[j];
    const cross=(point.x-a.x)*(b.z-a.z)-(point.z-a.z)*(b.x-a.x);
    if(Math.abs(cross)<EPSILON && point.x>=Math.min(a.x,b.x)-EPSILON && point.x<=Math.max(a.x,b.x)+EPSILON && point.z>=Math.min(a.z,b.z)-EPSILON && point.z<=Math.max(a.z,b.z)+EPSILON) return true;
    if(((a.z>point.z)!==(b.z>point.z)) && point.x<(b.x-a.x)*(point.z-a.z)/(b.z-a.z)+a.x) inside=!inside;
  }
  return inside;
}
function orientation(a,b,c) { return (b.x-a.x)*(c.z-a.z)-(b.z-a.z)*(c.x-a.x); }
function properIntersection(a,b,c,d) {
  const ab1=orientation(a,b,c), ab2=orientation(a,b,d);
  const cd1=orientation(c,d,a), cd2=orientation(c,d,b);
  return ((ab1>EPSILON && ab2< -EPSILON)||(ab1< -EPSILON && ab2>EPSILON)) &&
    ((cd1>EPSILON && cd2< -EPSILON)||(cd1< -EPSILON && cd2>EPSILON));
}
function insideRoom(item, room) {
  const footprint=corners(item);
  if(!footprint.every(p=>pointInPolygon(p,room.boundary))) return false;
  // Corner-only containment is insufficient for concave rooms: an edge can
  // leave and re-enter the polygon while both endpoints remain inside.
  for(let i=0;i<footprint.length;i++) {
    const a=footprint[i],b=footprint[(i+1)%footprint.length];
    for(let j=0;j<room.boundary.length;j++) {
      const c=room.boundary[j],d=room.boundary[(j+1)%room.boundary.length];
      if(properIntersection(a,b,c,d)) return false;
    }
  }
  return true;
}
function snapValue(value, increment, origin=0) { return origin + Math.round((value-origin)/increment)*increment; }
function snapTransform(transform, grid) {
  const out=clone(transform);
  if(grid.enabled) {
    out.position.x=snapValue(out.position.x,grid.size,grid.origin.x);
    out.position.z=snapValue(out.position.z,grid.size,grid.origin.z);
    if(grid.vertical) out.position.y=snapValue(out.position.y,grid.vertical,0);
    if(grid.rotation) out.rotation=snapValue(out.rotation,grid.rotation,0);
  }
  return out;
}

class RoomEditor {
  constructor(options={}) {
    const room=options.room || {};
    this.room={ id: room.id || 'room', boundary: (room.boundary || [{x:-10,z:-10},{x:10,z:-10},{x:10,z:10},{x:-10,z:10}]).map(p=>({x:finite(p.x,'boundary.x'),z:finite(p.z,'boundary.z')})), nav: clone(room.nav || { minClearance:0.9, maxSlope:0 }) };
    if(this.room.boundary.length<3) throw new RangeError('room boundary needs at least three vertices');
    this.items=new Map(); this.selection=new Set();
    this.grid={enabled:true,size:options.gridSize ?? 0.25,origin:{x:0,z:0},vertical:0,rotation:0};
    positive(this.grid.size,'gridSize');
    this.history=[]; this.redoStack=[]; this.historyLimit=options.historyLimit ?? 200;
    if(!Number.isInteger(this.historyLimit)||this.historyLimit<1) throw new RangeError('historyLimit must be a positive integer');
    this.revision=0;
  }
  _snapshot() { return {items:[...this.items.values()].map(clone),selection:[...this.selection]}; }
  _restore(snapshot) { this.items=new Map(snapshot.items.map(x=>[x.id,clone(x)])); this.selection=new Set(snapshot.selection); this.revision++; }
  _commit(label,before) {
    this.history.push({label,before,after:this._snapshot()});
    if(this.history.length>this.historyLimit) this.history.shift();
    this.redoStack=[]; this.revision++;
  }
  _mutate(label,fn) {
    const before=this._snapshot();
    try { const result=fn(); this._commit(label,before); return result; }
    catch(error) { this._restore(before); throw error; }
  }
  add(item) {
    const value=normalizeItem(item);
    if(this.items.has(value.id)) throw new Error(`duplicate item id: ${value.id}`);
    return this._mutate('add item',()=>{this.items.set(value.id,value);this.selection=new Set([value.id]);return clone(value);});
  }
  remove(ids=[...this.selection]) {
    const unique=[...new Set(ids)];
    for(const id of unique) if(!this.items.has(id)) throw new Error(`unknown item: ${id}`);
    return this._mutate('remove items',()=>{unique.forEach(id=>this.items.delete(id));this.selection.clear();return unique;});
  }
  select(ids) {
    const next=new Set(Array.isArray(ids)?ids:[ids]);
    for(const id of next) if(!this.items.has(id)) throw new Error(`unknown item: ${id}`);
    this.selection=next; return [...next];
  }
  setGrid(config={}) {
    const next={...this.grid,...config,origin:{...this.grid.origin,...(config.origin||{})}};
    positive(next.size,'grid.size');
    for(const k of ['x','z']) finite(next.origin[k],`grid.origin.${k}`);
    for(const k of ['vertical','rotation']) if(next[k]!==0) positive(next[k],`grid.${k}`);
    this.grid=next; return clone(next);
  }
  transform(id,patch,options={}) {
    if(!this.items.has(id)) throw new Error(`unknown item: ${id}`);
    return this._mutate(options.label || 'transform item',()=>{
      const current=this.items.get(id);
      const merged={...current,...clone(patch),position:{...current.position,...(patch.position||{})},size:{...current.size,...(patch.size||{})},properties:{...current.properties,...(patch.properties||{})}};
      let next=normalizeItem(merged);
      if(options.snap!==false) {
        const t=snapTransform({position:next.position,rotation:next.rotation},this.grid);
        next.position=t.position; next.rotation=t.rotation;
      }
      this.items.set(id,next); return clone(next);
    });
  }
  translateSelection(delta,options={}) {
    const ids=[...this.selection]; if(!ids.length) return [];
    for(const k of ['x','z','y']) finite(delta[k]??0,`delta.${k}`);
    return this._mutate('translate selection',()=>ids.map(id=>{
      const item=this.items.get(id);
      const position={x:item.position.x+(delta.x||0),z:item.position.z+(delta.z||0),y:item.position.y+(delta.y||0)};
      const snapped=options.snap===false?{position,rotation:item.rotation}:snapTransform({position,rotation:item.rotation},this.grid);
      const next=normalizeItem({...item,position:snapped.position}); this.items.set(id,next); return clone(next);
    }));
  }
  scaleSelection(factors,options={}) {
    const ids=[...this.selection]; if(!ids.length) return [];
    const scale={x:positive(factors.x ?? 1,'scale.x'),z:positive(factors.z ?? 1,'scale.z'),y:positive(factors.y ?? 1,'scale.y')};
    return this._mutate('scale selection',()=>ids.map(id=>{
      const item=this.items.get(id);
      const next=normalizeItem({...item,size:{width:item.size.width*scale.x,depth:item.size.depth*scale.z,height:item.size.height*scale.y}});
      this.items.set(id,next); return clone(next);
    }));
  }
  rotateSelection(radians,options={}) {
    finite(radians,'radians'); const ids=[...this.selection]; if(!ids.length) return [];
    return this._mutate('rotate selection',()=>ids.map(id=>{
      const item=this.items.get(id); let rotation=item.rotation+radians;
      if(options.snap!==false && this.grid.rotation) rotation=snapValue(rotation,this.grid.rotation);
      const next=normalizeItem({...item,rotation}); this.items.set(id,next); return clone(next);
    }));
  }
  validate() {
    const issues=[]; const items=[...this.items.values()];
    for(const item of items) {
      if(!insideRoom(item,this.room)) issues.push({code:'OUT_OF_BOUNDS',severity:'error',itemId:item.id,message:`${item.id} extends beyond the room boundary`});
      if(item.nav.blocks && item.size.height>0) {
        const clearance=item.nav.clearance ?? this.room.nav.minClearance ?? 0;
        if(clearance<(this.room.nav.minClearance ?? 0)) issues.push({code:'NAV_CLEARANCE',severity:'error',itemId:item.id,message:`${item.id} provides ${clearance}m clearance; ${this.room.nav.minClearance}m required`});
      }
    }
    for(let i=0;i<items.length;i++) for(let j=i+1;j<items.length;j++) {
      const a=items[i],b=items[j];
      const verticalOverlap=a.position.y < b.position.y+b.size.height-EPSILON && b.position.y < a.position.y+a.size.height-EPSILON;
      if(verticalOverlap && overlaps(a,b)) issues.push({code:'COLLISION',severity:'error',itemId:a.id,otherItemId:b.id,message:`${a.id} collides with ${b.id}`});
    }
    return {valid:issues.length===0,issues,revision:this.revision};
  }
  gizmo(id,options={}) {
    const item=this.items.get(id); if(!item) throw new Error(`unknown item: ${id}`);
    return {id,position:clone(item.position),rotation:item.rotation,axes:['x','y','z'],handles:['translate','rotate','scale'],snap:options.snap!==false,grid:clone(this.grid)};
  }
  undo() {
    const entry=this.history.pop(); if(!entry) return false;
    this.redoStack.push(entry); this._restore(entry.before); return {label:entry.label,revision:this.revision};
  }
  redo() {
    const entry=this.redoStack.pop(); if(!entry) return false;
    this.history.push(entry); this._restore(entry.after); return {label:entry.label,revision:this.revision};
  }
  export(options={}) {
    const payload={format:FORMAT,version:VERSION,room:clone(this.room),items:[...this.items.values()].sort((a,b)=>a.id.localeCompare(b.id)),metadata:{revision:this.revision,exportedAt:options.timestamp || null}};
    return options.pretty===false?JSON.stringify(payload):JSON.stringify(payload,null,2);
  }
  import(input,options={}) {
    const payload=typeof input==='string'?JSON.parse(input):clone(input);
    if(!payload||payload.format!==FORMAT) throw new Error('unsupported room layout format');
    if(payload.version!==VERSION) throw new Error(`unsupported room layout version: ${payload.version}`);
    if(!Array.isArray(payload.items)||!payload.room||!Array.isArray(payload.room.boundary)) throw new TypeError('invalid room layout payload');
    const staged=new Map();
    for(const raw of payload.items) { const item=normalizeItem(raw); if(staged.has(item.id)) throw new Error(`duplicate item id: ${item.id}`); staged.set(item.id,item); }
    const previous={room:this.room,items:this.items,selection:this.selection};
    try {
      this.room={id:payload.room.id,boundary:payload.room.boundary.map(p=>({x:finite(p.x,'boundary.x'),z:finite(p.z,'boundary.z')})),nav:clone(payload.room.nav||{})};
      if(this.room.boundary.length<3) throw new RangeError('room boundary needs at least three vertices');
      this.items=staged; this.selection=new Set();
      const report=this.validate();
      if(options.rejectInvalid && !report.valid) throw new Error(`import rejected: ${report.issues.map(x=>x.code).join(', ')}`);
      this.history=[]; this.redoStack=[]; this.revision++;
      return report;
    } catch(error) { this.room=previous.room;this.items=previous.items;this.selection=previous.selection;throw error; }
  }
  list() { return [...this.items.values()].map(clone); }
}

module.exports={RoomEditor,FORMAT,VERSION,geometry:{corners,overlaps,pointInPolygon,insideRoom,snapValue}};
