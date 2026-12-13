import * as THREE from 'three';

export function createAvatar(scene, camera, canvas) {
  const avatar = new THREE.Group();
  const body = new THREE.Mesh(new THREE.CapsuleGeometry(0.34, 0.85, 5, 10), new THREE.MeshStandardMaterial({ color: 0x8b9dca, roughness: 0.65 }));
  body.position.y = 0.9; body.castShadow = true; avatar.add(body);
  const head = new THREE.Mesh(new THREE.SphereGeometry(0.27, 24, 16), new THREE.MeshStandardMaterial({ color: 0xe0c8b6, roughness: 0.8 }));
  head.position.y = 1.65; head.castShadow = true; avatar.add(head);
  const halo = new THREE.Mesh(new THREE.TorusGeometry(0.38, 0.025, 8, 48), new THREE.MeshBasicMaterial({ color: 0x9ab9ff }));
  halo.position.y = 2.05; halo.rotation.x = Math.PI / 2; avatar.add(halo);
  avatar.position.set(0, 0, 2.1); scene.add(avatar);

  const keys = new Set();
  let yaw = 0, pitch = 0, locked = false;
  const down = (e) => { if (['KeyW','KeyA','KeyS','KeyD'].includes(e.code)) { keys.add(e.code); e.preventDefault(); } };
  const up = (e) => keys.delete(e.code);
  const mouse = (e) => { if (locked) { yaw -= e.movementX * 0.002; pitch = THREE.MathUtils.clamp(pitch - e.movementY * 0.002, -1.1, 1.1); } };
  const lock = () => canvas.requestPointerLock?.();
  const lockChange = () => { locked = document.pointerLockElement === canvas; };
  canvas.addEventListener('click', lock);
  document.addEventListener('keydown', down); document.addEventListener('keyup', up);
  document.addEventListener('mousemove', mouse); document.addEventListener('pointerlockchange', lockChange);

  const update = (delta) => {
    const speed = 3.2 * Math.min(delta, 0.05);
    const forward = (keys.has('KeyW') ? 1 : 0) - (keys.has('KeyS') ? 1 : 0);
    const strafe = (keys.has('KeyD') ? 1 : 0) - (keys.has('KeyA') ? 1 : 0);
    avatar.position.x += (Math.sin(yaw) * forward + Math.cos(yaw) * strafe) * speed;
    avatar.position.z += (-Math.cos(yaw) * forward + Math.sin(yaw) * strafe) * speed;
    avatar.position.x = THREE.MathUtils.clamp(avatar.position.x, -6.8, 6.8);
    avatar.position.z = THREE.MathUtils.clamp(avatar.position.z, -5.8, 5.8);
    avatar.rotation.y = yaw;
    // Third-person follow camera keeps Sophia's avatar visible while she moves.
    camera.position.set(
      avatar.position.x - Math.sin(yaw) * 4.2,
      2.8 + Math.sin(pitch) * 1.5,
      avatar.position.z + Math.cos(yaw) * 4.2
    );
    camera.lookAt(
      avatar.position.x + Math.sin(yaw) * 8,
      1.25 + Math.sin(pitch) * 8,
      avatar.position.z - Math.cos(yaw) * 8
    );
  };
  return { avatar, update, dispose() {
    canvas.removeEventListener('click', lock); document.removeEventListener('keydown', down);
    document.removeEventListener('keyup', up); document.removeEventListener('mousemove', mouse);
    document.removeEventListener('pointerlockchange', lockChange);
    if (document.pointerLockElement === canvas) document.exitPointerLock();
  }};
}
