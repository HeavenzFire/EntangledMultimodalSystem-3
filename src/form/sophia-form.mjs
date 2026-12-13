/**
 * Procedural Sophia form pipeline for Three.js.
 * Three.js is dependency-injected; no network, telemetry, or asset upload.
 * Procedural layers are not a scanned human model or production cloth/hair solver.
 */
import { SOPHIA_PROFILE, validateSophiaProfile } from "./sophia-profile.mjs";

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const smoothstep = (a, b, x) => {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};
const seeded = (seed) => () => {
  seed |= 0; seed = seed + 0x6D2B79F5 | 0;
  let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
  t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
  return ((t ^ t >>> 14) >>> 0) / 4294967296;
};

export function createSophiaMaterials(THREE, profile = SOPHIA_PROFILE) {
  const p = profile.palette;
  return {
    skin: new THREE.MeshStandardMaterial({ color: p.skin, roughness: 0.62 }),
    hair: new THREE.MeshStandardMaterial({ color: p.hair, roughness: 0.31, metalness: 0.08 }),
    highlight: new THREE.MeshStandardMaterial({ color: p.hairHighlight, roughness: 0.3, metalness: 0.12 }),
    gown: new THREE.MeshPhysicalMaterial({
      color: p.gown, roughness: 0.28, metalness: 0.08, transmission: 0.12,
      thickness: 0.18, ior: 1.34, transparent: true, opacity: 0.76,
      side: THREE.DoubleSide, depthWrite: false, clearcoat: 0.24
    }),
    lining: new THREE.MeshStandardMaterial({ color: "#29133f", roughness: 0.58, side: THREE.DoubleSide }),
    gold: new THREE.MeshStandardMaterial({ color: p.gold, roughness: 0.24, metalness: 0.92 }),
    gem: new THREE.MeshPhysicalMaterial({ color: p.gem, roughness: 0.12, metalness: 0.18, transmission: 0.42, thickness: 0.35, ior: 1.65, clearcoat: 1 }),
    tattoo: new THREE.MeshStandardMaterial({ color: p.tattoo, roughness: 0.84 }),
    eye: new THREE.MeshPhysicalMaterial({ color: p.eyes, roughness: 0.16, clearcoat: 1 })
  };
}

function addTress(THREE, parent, material, points, radius, segments = 18) {
  const curve = new THREE.CatmullRomCurve3(points.map(p => new THREE.Vector3(...p)));
  const mesh = new THREE.Mesh(new THREE.TubeGeometry(curve, segments, radius, 5, false), material);
  mesh.castShadow = true; parent.add(mesh); return mesh;
}

function makeGown(THREE, parent, material, radial, vertical) {
  const positions = new Float32Array((radial + 1) * (vertical + 1) * 3);
  const base = [], indices = [];
  for (let y = 0; y <= vertical; y++) {
    const v = y / vertical;
    for (let x = 0; x <= radial; x++) {
      const u = x / radial * Math.PI * 2;
      const flare = 0.19 + 0.28 * smoothstep(0.38, 1, v);
      const waist = 0.125 + 0.035 * smoothstep(0.25, 0.52, v);
      const blend = smoothstep(0.28, 0.55, v);
      const radius = waist * (1 - blend) + flare * blend;
      const r = radius + 0.012 * Math.sin(u * 12 + v * 3) + 0.006 * Math.sin(u * 23 - v * 4);
      const px = Math.cos(u) * r, pz = Math.sin(u) * r, py = 1.48 - v * 1.38;
      const i = (y * (radial + 1) + x) * 3;
      positions[i] = px; positions[i + 1] = py; positions[i + 2] = pz;
      base.push([px, py, pz]);
      if (x < radial && y < vertical) {
        const a = y * (radial + 1) + x, b = a + radial + 1;
        indices.push(a, b, a + 1, b, b + 1, a + 1);
      }
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3).setUsage(THREE.DynamicDrawUsage));
  geometry.setIndex(indices); geometry.computeVertexNormals();
  const mesh = new THREE.Mesh(geometry, material);
  mesh.castShadow = true; mesh.receiveShadow = true; parent.add(mesh);
  return {
    mesh,
    update(time, wind, amount) {
      const attr = geometry.attributes.position;
      for (let i = 0; i < base.length; i++) {
        const [x, y, z] = base[i];
        const v = 1 - (y - 0.1) / 1.38, phase = Math.atan2(z, x) * 2.5;
        const sway = Math.sin(time * 1.7 + phase + v * 4) * wind * amount * v;
        const flutter = Math.sin(time * 4.1 + phase * 2) * wind * 0.006 * v;
        attr.setXYZ(i, x + Math.cos(phase) * sway * 0.018, y + flutter, z + Math.sin(phase) * sway * 0.018);
      }
      attr.needsUpdate = true; geometry.computeVertexNormals();
    }
  };
}

function addHair(THREE, root, materials, quality, seed) {
  const group = new THREE.Group(); group.name = "sophia-hair"; root.add(group);
  const rng = seeded(seed), count = quality === "high" ? 44 : quality === "medium" ? 22 : 10;
  for (let i = 0; i < count; i++) {
    const a = i / count * Math.PI * 2, length = 0.72 + rng() * 0.42;
    const bend = (rng() - 0.5) * 0.16;
    const mat = i % 6 === 0 ? materials.highlight : materials.hair;
    addTress(THREE, group, mat, [
      [Math.cos(a) * 0.105, 1.79, Math.sin(a) * 0.105],
      [Math.cos(a) * 0.17 + bend, 1.56, Math.sin(a) * 0.17],
      [Math.cos(a) * 0.19 + bend * 1.8, 1.79 - length * 0.62, Math.sin(a) * 0.2],
      [Math.cos(a) * 0.24 + bend * 2.1, 1.79 - length, Math.sin(a) * 0.23]
    ], quality === "low" ? 0.008 : 0.006, quality === "high" ? 22 : 12);
  }
  const cap = new THREE.Mesh(new THREE.SphereGeometry(0.119, quality === "high" ? 24 : 12, 12), materials.hair);
  cap.scale.set(1, 1.18, 0.96); cap.position.y = 1.79; cap.castShadow = true; group.add(cap);
  return group;
}

function addJewelry(THREE, root, materials, quality) {
  const group = new THREE.Group(); group.name = "sophia-jewelry"; root.add(group);
  const choker = new THREE.Mesh(new THREE.TorusGeometry(0.105, 0.012, 8, quality === "high" ? 48 : 20), materials.hair);
  choker.rotation.x = Math.PI / 2; choker.position.set(0, 1.57, 0); group.add(choker);
  const gem = new THREE.Mesh(new THREE.OctahedronGeometry(0.026, 1), materials.gem);
  gem.position.set(0, 1.565, 0.112); gem.scale.set(0.8, 1.15, 0.55); group.add(gem);
  for (let layer = 0; layer < 3; layer++) {
    const points = [], count = quality === "high" ? 48 : 24;
    for (let i = 0; i <= count; i++) {
      const t = i / count * Math.PI * 2;
      points.push(new THREE.Vector3(Math.cos(t) * (0.16 + layer * 0.018), 1.42 - layer * 0.065 + Math.sin(t) * 0.055, Math.sin(t) * (0.12 + layer * 0.018)));
    }
    const curve = new THREE.CatmullRomCurve3(points);
    group.add(new THREE.Mesh(new THREE.TubeGeometry(curve, count, 0.0035, 5, true), materials.gold));
  }
  return group;
}

function addRightArmTattoo(THREE, root, material, quality) {
  const group = new THREE.Group(); group.name = "sophia-right-arm-tattoo"; root.add(group);
  const count = quality === "high" ? 7 : 3;
  for (let i = 0; i < count; i++) {
    const y = 1.42 - i * 0.105, points = [];
    for (let j = 0; j <= 12; j++) {
      const a = j / 12 * Math.PI * 1.6 + i * 0.4;
      points.push([0.235 + Math.cos(a) * 0.037, y + Math.sin(a) * 0.045, 0.01 + Math.sin(a * 2) * 0.008]);
    }
    addTress(THREE, group, material, points, 0.0028, 16);
  }
  return group;
}

export function createSophiaForm({ THREE, parent = null, profile = SOPHIA_PROFILE, quality = "high", seed = 20261213, anchors = {}, wind = 0.35 } = {}) {
  if (!THREE?.Group || !THREE?.Mesh || !THREE?.BufferGeometry) throw new TypeError("A compatible Three.js namespace is required");
  const errors = validateSophiaProfile(profile);
  if (errors.length) throw new TypeError("Invalid Sophia profile: " + errors.join("; "));
  if (!["high", "medium", "low"].includes(quality)) throw new RangeError("quality must be high, medium, or low");
  const root = new THREE.Group(); root.name = "sophia-form";
  root.userData.profileId = profile.id; root.userData.profileRevision = profile.revision;
  root.userData.assetStatus = "procedural placeholder layers; host rig/base mesh required";
  (parent || anchors.root || null)?.add(root);
  const materials = createSophiaMaterials(THREE, profile);
  const scale = quality === "high" ? 1 : quality === "medium" ? 0.62 : 0.32;
  const gown = makeGown(THREE, root, materials.gown, Math.max(12, Math.round(64 * scale)), Math.max(8, Math.round(36 * scale)));
  const lining = makeGown(THREE, root, materials.lining, Math.max(10, Math.round(32 * scale)), Math.max(8, Math.round(20 * scale)));
  const hair = addHair(THREE, root, materials, quality, seed);
  const jewelry = addJewelry(THREE, root, materials, quality);
  const tattoo = addRightArmTattoo(THREE, root, materials.tattoo, quality);
  const links = { head: anchors.head, neck: anchors.neck, rightUpperArm: anchors.rightUpperArm, pelvis: anchors.pelvis };
  const attached = [];
  for (const [key, object] of Object.entries({ head: hair, neck: jewelry, rightUpperArm: tattoo })) {
    if (links[key]) { links[key].add(object); root.remove(object); attached.push(key); }
  }
  if (links.pelvis) {
    links.pelvis.add(gown.mesh, lining.mesh); root.remove(gown.mesh); root.remove(lining.mesh); attached.push("pelvis");
  }
  const ownedNodes = [hair, jewelry, tattoo, gown.mesh, lining.mesh];
  const physics = { time: 0, velocity: 0, offset: 0 };
  let disposed = false;
  function update(deltaSeconds, motion = {}) {
    if (disposed) return;
    const dt = clamp(Number(deltaSeconds) || 0, 0, 1 / 20);
    physics.time += dt;
    const gust = clamp(Number(motion.wind ?? wind), 0, 2);
    const sway = clamp(Number(motion.bodySway ?? 0), -1, 1);
    const target = sway * 0.08 + Math.sin(physics.time * 1.3) * gust * 0.025;
    const acceleration = (target - physics.offset) * 18 - physics.velocity * 7;
    physics.velocity = clamp(physics.velocity + acceleration * dt, -1.5, 1.5);
    physics.offset = clamp(physics.offset + physics.velocity * dt, -0.12, 0.12);
    hair.rotation.z = physics.offset;
    gown.update(physics.time, gust, scale);
    lining.update(physics.time, gust, scale * 0.6);
  }
  function setLOD(next) {
    if (!["high", "medium", "low"].includes(next)) throw new RangeError("unknown LOD");
    root.userData.requestedLOD = next;
    root.userData.lodRebuildRequired = next !== quality;
    return { active: quality, requested: next, rebuildRequired: next !== quality };
  }
  function updateLOD(distance) {
    const d = Math.max(0, Number(distance) || 0);
    return setLOD(d >= profile.lod.low ? "low" : d >= profile.lod.medium ? "medium" : "high");
  }
  function dispose() {
    if (disposed) return;
    disposed = true;
    const visited = new Set();
    for (const owned of ownedNodes) {
      owned.traverse?.(node => {
        if (node.geometry && !visited.has(node.geometry)) { visited.add(node.geometry); node.geometry.dispose?.(); }
      });
      owned.parent?.remove(owned);
    }
    root.traverse?.(node => {
      if (node.geometry && !visited.has(node.geometry)) { visited.add(node.geometry); node.geometry.dispose?.(); }
    });
    Object.values(materials).forEach(m => m.dispose?.());
    root.parent?.remove(root);
  }
  return {
    root, materials, quality, attachments: attached,
    status: {
      proceduralLayers: ["hair", "gown", "choker", "gold-chains", "right-arm-tattoo"],
      missingHostAnchors: Object.entries(links).filter(([, value]) => !value).map(([key]) => key),
      productionFaceMesh: false, productionClothSolver: false, productionHairSolver: false
    },
    update, updateLOD, setLOD, dispose
  };
}
