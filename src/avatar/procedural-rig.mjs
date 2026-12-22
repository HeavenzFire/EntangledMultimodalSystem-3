/** Articulated procedural Three.js rig. Supply THREE explicitly; no global or network dependency. */
export function createProceduralAvatarRig(THREE,{height=1.72,skin=0xc88f73,clothing=0x24283b,hair=0x211a1b}={}){
  if(!THREE?.Group||!THREE?.Mesh||!THREE?.CapsuleGeometry||!THREE?.SphereGeometry)throw new TypeError("A compatible Three.js namespace is required");
  const root=new THREE.Group();root.name="SophiaAvatarRoot";const bones={};
  const mats={skin:new THREE.MeshStandardMaterial({color:skin,roughness:.78}),cloth:new THREE.MeshStandardMaterial({color:clothing,roughness:.86}),hair:new THREE.MeshStandardMaterial({color:hair,roughness:.92}),eyes:new THREE.MeshStandardMaterial({color:0x171b25,roughness:.32})};
  const sphere=new THREE.SphereGeometry(1,20,14),capsule=(r,l)=>new THREE.CapsuleGeometry(r,l,4,10);
  const part=(name,parent,g,m,pos,scale)=>{const o=new THREE.Mesh(g,m);o.name=name;o.position.set(...pos);if(scale)o.scale.set(...scale);o.castShadow=o.receiveShadow=true;parent.add(o);return o;};
  const joint=(name,parent,pos)=>{const o=new THREE.Group();o.name=name;o.position.set(...pos);parent.add(o);bones[name]=o;return o;};
  const torso=joint("root",root,[0,0,0]),pelvis=joint("pelvis",torso,[0,.88,0]);
  part("pelvis-mesh",pelvis,capsule(.19,.18),mats.cloth,[0,0,0],[1.05,.72,.72]);
  const spine=joint("spine",pelvis,[0,.12,0]);part("abdomen",spine,capsule(.16,.2),mats.cloth,[0,.16,0],[.88,1.05,.72]);
  const chest=joint("chest",spine,[0,.34,0]);part("chest-mesh",chest,capsule(.22,.22),mats.cloth,[0,.12,0],[1.18,1.08,.78]);
  const neck=joint("neck",chest,[0,.34,0]);part("neck-mesh",neck,capsule(.065,.09),mats.skin,[0,.045,0]);
  const head=joint("head",neck,[0,.13,0]);part("head-mesh",head,sphere,mats.skin,[0,.12,0],[.135,.17,.13]);
  part("hair-cap",head,sphere,mats.hair,[0,.22,-.025],[.145,.105,.145]);
  part("left-eye",head,sphere,mats.eyes,[-.05,.14,.115],[.012,.016,.008]);part("right-eye",head,sphere,mats.eyes,[.05,.14,.115],[.012,.016,.008]);
  const limb=(side,sign)=>{
    const ul=joint(side+"UpperLeg",pelvis,[sign*.105,-.08,0]);part(side+"-thigh",ul,capsule(.075,.27),mats.cloth,[0,-.18,0]);
    const ll=joint(side+"LowerLeg",ul,[0,-.36,0]);part(side+"-shin",ll,capsule(.052,.31),mats.skin,[0,-.18,0]);
    const foot=joint(side+"Foot",ll,[0,-.35,.035]);part(side+"-foot-mesh",foot,sphere,mats.cloth,[0,-.025,.075],[.065,.045,.13]);
    const ua=joint(side+"UpperArm",chest,[sign*.25,.25,0]);part(side+"-upper-arm",ua,capsule(.055,.2),mats.cloth,[0,-.15,0]);
    const la=joint(side+"LowerArm",ua,[0,-.31,0]);part(side+"-forearm",la,capsule(.042,.2),mats.skin,[0,-.14,0]);
    const hand=joint(side+"Hand",la,[0,-.28,0]);part(side+"-hand-mesh",hand,sphere,mats.skin,[0,-.025,0],[.045,.065,.025]);
  };limb("left",-1);limb("right",1);bones.root=torso;
  const ikTargets={};for(const n of ["leftHand","rightHand","leftFoot","rightFoot"]){const o=new THREE.Object3D();o.name="ik-target-"+n;o.visible=false;root.add(o);ikTargets[n]=o;}
  return{root,bones,ikTargets,metadata:{name:"Sophia",height,rigType:"procedural-articulated-hierarchy",skeletonReady:true,ik:{solver:null,chains:{leftArm:["leftUpperArm","leftLowerArm","leftHand"],rightArm:["rightUpperArm","rightLowerArm","rightHand"],leftLeg:["leftUpperLeg","leftLowerLeg","leftFoot"],rightLeg:["rightUpperLeg","rightLowerLeg","rightFoot"]}}},
    dispose(){root.traverse?.(o=>{o.geometry?.dispose?.();if(Array.isArray(o.material))o.material.forEach(m=>m.dispose?.());else o.material?.dispose?.();});Object.values(mats).forEach(m=>m.dispose?.());}};
}
