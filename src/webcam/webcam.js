export function createLocalWebcam({ video, onStream, onStatus }) {
  let stream = null;
  async function start() {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('Camera access requires HTTPS or localhost and a supported browser.');
    // Invoked only from the user's explicit Enable webcam button.
    stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    video.srcObject = stream;
    await video.play();
    onStream(video);
    onStatus('Camera active — local display only');
  }
  function stop() {
    if (stream) for (const track of stream.getTracks()) track.stop();
    stream = null; video.pause(); video.srcObject = null;
    onStream(null); onStatus('Camera off');
  }
  return { start, stop, isActive: () => Boolean(stream) };
}
