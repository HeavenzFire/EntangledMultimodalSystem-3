import * as THREE from 'three';

export function createRoom(container, videoElement) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x090d17);
  scene.fog = new THREE.Fog(0x090d17, 14, 34);
  const camera = new THREE.PerspectiveCamera(68, 1, 0.1, 100);
  camera.position.set(0, 1.65, 6);
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.shadowMap.enabled = true;
  container.appendChild(renderer.domElement);

  scene.add(new THREE.HemisphereLight(0xbad5ff, 0x21162d, 2.1));
  const key = new THREE.DirectionalLight(0xffd7ad, 2.4);
  key.position.set(-4, 7, 5); key.castShadow = true; scene.add(key);
  const fill = new THREE.PointLight(0x668bff, 24, 18);
  fill.position.set(4, 3, -3); scene.add(fill);

  const roomMat = new THREE.MeshStandardMaterial({ color: 0x18243a, roughness: 0.82, metalness: 0.12 });
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(16, 16), new THREE.MeshStandardMaterial({ color: 0x111a2a, roughness: 0.72 }));
  floor.rotation.x = -Math.PI / 2; floor.position.y = 0; floor.receiveShadow = true; scene.add(floor);
  const back = new THREE.Mesh(new THREE.BoxGeometry(16, 7, 0.25), roomMat);
  back.position.set(0, 3.5, -7); back.receiveShadow = true; scene.add(back);
  for (const x of [-8, 8]) {
    const wall = new THREE.Mesh(new THREE.BoxGeometry(0.25, 7, 14), roomMat);
    wall.position.set(x, 3.5, 0); wall.receiveShadow = true; scene.add(wall);
  }
  const ceiling = new THREE.Mesh(new THREE.PlaneGeometry(16, 14), new THREE.MeshStandardMaterial({ color: 0x10192a, side: THREE.DoubleSide }));
  ceiling.rotation.x = Math.PI / 2; ceiling.position.y = 7; scene.add(ceiling);

  // A real mesh in the room; webcam pixels are supplied only by the local MediaStream.
  const screenFrame = new THREE.Mesh(new THREE.BoxGeometry(4.25, 2.55, 0.18), new THREE.MeshStandardMaterial({ color: 0x05080e, metalness: 0.7, roughness: 0.3 }));
  screenFrame.position.set(0, 3.25, -6.72); scene.add(screenFrame);
  const screenMaterial = new THREE.MeshBasicMaterial({ color: 0x17243a });
  const screen = new THREE.Mesh(new THREE.PlaneGeometry(4, 2.3), screenMaterial);
  screen.position.set(0, 3.25, -6.61); scene.add(screen);
  const placeholder = new THREE.Mesh(new THREE.PlaneGeometry(3.9, 2.2), new THREE.MeshBasicMaterial({ color: 0x17243a }));
  placeholder.position.set(0, 3.25, -6.60); scene.add(placeholder);

  const resize = () => {
    const width = container.clientWidth || window.innerWidth;
    const height = container.clientHeight || window.innerHeight;
    camera.aspect = width / height; camera.updateProjectionMatrix(); renderer.setSize(width, height);
  };
  window.addEventListener('resize', resize); resize();

  let videoTexture = null;
  const setVideo = (video) => {
    if (videoTexture) { videoTexture.dispose(); videoTexture = null; }
    if (video) {
      videoTexture = new THREE.VideoTexture(video);
      videoTexture.colorSpace = THREE.SRGBColorSpace;
      screen.material = new THREE.MeshBasicMaterial({ map: videoTexture });
      placeholder.visible = false;
    } else {
      screen.material = screenMaterial;
      placeholder.visible = true;
    }
  };
  const render = () => renderer.render(scene, camera);
  return { scene, camera, renderer, render, setVideo, dispose() {
    window.removeEventListener('resize', resize);
    if (videoTexture) videoTexture.dispose();
    renderer.dispose(); container.removeChild(renderer.domElement);
  }};
}
