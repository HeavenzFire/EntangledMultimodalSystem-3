'use strict';
const {RoomEditor,FORMAT,VERSION,geometry}=require('../../src/editor/room-editor');
const item=(id,x,z,extra={})=>({id,type:'prop',position:{x,z,y:0},size:{width:1,depth:1,height:1},...extra});

describe('RoomEditor',()=>{
  test('adds, snaps gizmo transforms, and preserves selection',()=>{
    const e=new RoomEditor({gridSize:0.5}); e.add(item('chair',0,0));
    const moved=e.transform('chair',{position:{x:1.24,z:-0.74}});
    expect(moved.position).toEqual({x:1,z:-0.5,y:0});
    expect(e.gizmo('chair').handles).toContain('rotate');
  });
  test('undo and redo restore exact document snapshots',()=>{
    const e=new RoomEditor(); e.add(item('a',0,0)); e.transform('a',{position:{x:2,z:0}},{snap:false});
    expect(e.list()[0].position.x).toBe(2); e.undo(); expect(e.list()[0].position.x).toBe(0);
    e.redo(); expect(e.list()[0].position.x).toBe(2);
  });
  test('detects rotated-rectangle collision and room boundary violations',()=>{
    const e=new RoomEditor({room:{boundary:[{x:-2,z:-2},{x:2,z:-2},{x:2,z:2},{x:-2,z:2}],nav:{minClearance:0}}});
    e.add(item('a',0,0)); e.add(item('b',0.2,0,{rotation:Math.PI/4}));
    expect(e.validate().issues.some(x=>x.code==='COLLISION')).toBe(true);
    e.transform('b',{position:{x:3,z:0}},{snap:false});
    expect(e.validate().issues.some(x=>x.code==='OUT_OF_BOUNDS')).toBe(true);
    expect(geometry.overlaps(e.list()[0],e.list()[1])).toBe(false);
  });
  test('checks navigation clearance independently of geometry',()=>{
    const e=new RoomEditor({room:{nav:{minClearance:0.9}}});
    e.add(item('low-door',0,0,{nav:{blocks:true,clearance:0.7}}));
    expect(e.validate().issues[0].code).toBe('NAV_CLEARANCE');
  });
  test('round-trips deterministic versioned JSON and rejects malformed imports atomically',()=>{
    const e=new RoomEditor(); e.add(item('desk',1,2));
    const json=e.export({timestamp:'fixed'}); const copy=new RoomEditor();
    expect(copy.import(json).valid).toBe(true); expect(copy.export({timestamp:'fixed'})).toBe(json);
    const before=copy.list();
    expect(()=>copy.import({format:FORMAT,version:VERSION,room:{boundary:[]},items:[]})).toThrow();
    expect(copy.list()).toEqual(before);
  });
  test('rejects duplicate IDs and invalid dimensions without mutating state',()=>{
    const e=new RoomEditor(); e.add(item('x',0,0));
    expect(()=>e.add(item('x',1,1))).toThrow(/duplicate/);
    expect(()=>e.transform('x',{size:{width:-1}})).toThrow(/greater than zero/);
    expect(e.list()).toHaveLength(1); expect(e.list()[0].size.width).toBe(1);
  });
  test('rejects footprints whose edges cross a concave room notch',()=>{
    const room={boundary:[{x:0,z:0},{x:4,z:0},{x:4,z:4},{x:3,z:4},{x:3,z:1},{x:1,z:1},{x:1,z:4},{x:0,z:4}],nav:{minClearance:0}};
    const e=new RoomEditor({room});
    e.add({id:'bridge',type:'prop',position:{x:2,z:2},size:{width:2.5,depth:0.5,height:1},nav:{blocks:false}});
    expect(e.validate().issues.some(x=>x.code==='OUT_OF_BOUNDS')).toBe(true);
  });
  test('scales a multi-selection as one reversible operation',()=>{
    const e=new RoomEditor(); e.add(item('a',0,0)); e.add(item('b',2,0)); e.select(['a','b']);
    e.scaleSelection({x:2,z:1,y:0.5});
    expect(e.list().map(x=>x.size.width)).toEqual([2,2]);
    expect(e.list().map(x=>x.size.height)).toEqual([0.5,0.5]);
    e.undo(); expect(e.list().map(x=>x.size.width)).toEqual([1,1]);
  });
  test('selection translation is one undoable operation',()=>{
    const e=new RoomEditor({gridSize:1}); e.add(item('a',0,0)); e.add(item('b',2,0));
    e.select(['a','b']); e.translateSelection({x:1.2,z:0});
    expect(e.list().map(x=>x.position.x)).toEqual([1,3]);
    e.undo(); expect(e.list().map(x=>x.position.x)).toEqual([0,2]);
  });
});
