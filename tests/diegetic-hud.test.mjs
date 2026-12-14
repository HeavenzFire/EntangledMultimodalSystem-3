import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
const require=createRequire(import.meta.url),{HudController}=require('../src/hud/hud-controller.js'),{DiegeticHud}=require('../src/hud/diegetic-hud.js');
function fakeThree(){const disposed={textures:0,geometries:0,materials:0};
 class Group{constructor(){this.children=[];}add(x){this.children.push(x);}}
 class Geometry{dispose(){disposed.geometries++;}}
 class Material{constructor(o){Object.assign(this,o);}dispose(){disposed.materials++;}}
 class Mesh{constructor(geometry,material){this.geometry=geometry;this.material=material;this.position={set(){}};this.userData={};}lookAt(){}}
 class CanvasTexture{constructor(canvas){this.canvas=canvas;}dispose(){disposed.textures++;}}
 return {THREE:{Group,PlaneGeometry:Geometry,MeshBasicMaterial:Material,Mesh,CanvasTexture,DoubleSide:2,SRGBColorSpace:'srgb'},disposed};}
function installCanvas(){globalThis.document={createElement(){return {width:0,height:0,getContext(){return {fillRect(){},strokeRect(){},fillText(){},set fillStyle(v){},set strokeStyle(v){},set lineWidth(v){},set font(v){},set textAlign(v){}};}};}};}
test('renderer builds six panels, refreshes textures, and disposes resources',()=>{
 installCanvas();const {THREE,disposed}=fakeThree(),scene={children:[],add(x){this.children.push(x);},remove(x){this.children=this.children.filter(y=>y!==x);}};
 let now=100;const controller=new HudController({clock:()=>now,staleAfterMs:10}),hud=new DiegeticHud(THREE,scene,controller);
 assert.equal(hud.meshes.size,6);assert.equal(scene.children.length,1);const first=hud.meshes.get('peerlink').mesh.material.map;
 controller.update('peerlink',{online:true,headline:'ready'});assert.notEqual(hud.meshes.get('peerlink').mesh.material.map,first);assert.equal(disposed.textures,6);
 now=111;hud.refresh();assert.equal(hud.meshes.get('peerlink').mesh.material.map.canvas!==undefined,true);assert.equal(disposed.textures,12);
 hud.dispose();hud.dispose();assert.equal(scene.children.length,0);assert.equal(hud.meshes.size,0);
 assert.equal(disposed.geometries,6);assert.equal(disposed.materials,6);assert.equal(disposed.textures,18);delete globalThis.document;
});
test('renderer rejects missing DOM canvas context',()=>{
 globalThis.document={createElement(){return {getContext(){return null;}};}};const {THREE}=fakeThree();
 assert.throws(()=>new DiegeticHud(THREE,{add(){},remove(){}},new HudController()),/canvas context unavailable/);delete globalThis.document;
});
