const video = document.querySelector('#video');
const preview = document.querySelector('#preview');
const overlay = document.querySelector('#overlay');
const input = document.querySelector('#file');
const camera = document.querySelector('#camera');
const empty = document.querySelector('#empty');
const status = document.querySelector('#status');
const source = document.querySelector('#source');
const label = document.querySelector('#gesture');
const capture = document.createElement('canvas');
const captureContext = capture.getContext('2d', { alpha: false });
const previewContext = preview.getContext('2d', { alpha: false });
const overlayContext = overlay.getContext('2d');
const fields = ['detection', 'classification', 'total'];

let stream;
let generation = 0;
let inFlight = Promise.resolve();

function message(text, error = false) {
  status.textContent = text;
  status.dataset.error = error;
}

function stopCamera() {
  generation++;
  stream?.getTracks().forEach((track) => track.stop());
  stream = undefined;
  video.srcObject = null;
  video.hidden = true;
  overlay.hidden = true;
  empty.hidden = !preview.hidden;
  camera.textContent = 'Start camera';
}

function clearPrediction() {
  preview.hidden = true;
  empty.hidden = false;
  label.textContent = '—';
  for (const field of fields) document.getElementById(field).textContent = '—';
}

function drawBox(context, width, height, box) {
  if (!box) return;
  const [left, top, right, bottom] = box;
  context.strokeStyle = '#a4f0c2';
  context.lineWidth = Math.max(2, width / 220);
  context.strokeRect(left * width, top * height, (right - left) * width, (bottom - top) * height);
}

function drawPhoto(frame, box) {
  if (preview.width !== frame.width || preview.height !== frame.height) {
    preview.width = frame.width;
    preview.height = frame.height;
  }
  previewContext.drawImage(frame, 0, 0);
  drawBox(previewContext, frame.width, frame.height, box);
  empty.hidden = true;
  preview.hidden = false;
}

function drawOverlay(box) {
  const { videoWidth: width, videoHeight: height } = video;
  if (overlay.width !== width || overlay.height !== height) {
    overlay.width = width;
    overlay.height = height;
  }
  overlayContext.clearRect(0, 0, width, height);
  drawBox(overlayContext, width, height, box);
}

async function analyze(image, width, height, limit, token, live = false) {
  await inFlight;
  if (generation !== token) return;
  const work = async () => {
    const scale = Math.min(1, limit / Math.max(width, height));
    capture.width = Math.max(1, Math.round(width * scale));
    capture.height = Math.max(1, Math.round(height * scale));
    captureContext.fillStyle = '#ffffff';
    captureContext.fillRect(0, 0, capture.width, capture.height);
    captureContext.drawImage(image, 0, 0, capture.width, capture.height);
    if (!live && preview.hidden) drawPhoto(capture);
    const frame = await new Promise((resolve) => capture.toBlob(resolve, 'image/jpeg', 0.92));
    if (generation !== token) return;
    if (!frame) throw new Error('Could not capture an image from this source.');
    const reply = await fetch(live ? '/predict/live' : '/predict', { method: 'POST', body: frame });
    const prediction = await reply.json();
    if (!reply.ok) throw new Error(prediction.error);
    if (generation !== token) return;
    if (live) drawOverlay(prediction.box);
    else drawPhoto(capture, prediction.box);
    label.textContent = prediction.gesture?.replaceAll('_', ' ') ?? 'No candidate';
    for (const field of fields) {
      document.getElementById(field).textContent = `${prediction.timing_ms[field].toFixed(0)} ms`;
    }
    message(prediction.gesture ? 'Keep one hand visible for the best match.' : 'Try a larger, clearer view of one hand.');
  };
  const running = work();
  inFlight = running.catch(() => {});
  await running;
}

camera.addEventListener('click', async () => {
  if (stream || camera.textContent === 'Cancel') {
    stopCamera();
    source.textContent = 'Paused';
    message('Camera stopped.');
    return;
  }
  const token = ++generation;
  camera.textContent = 'Cancel';
  source.textContent = 'Camera';
  clearPrediction();
  message('Waiting for camera access…');
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('Camera access is unavailable in this browser.');
    const next = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
      audio: false,
    });
    if (generation !== token) {
      next.getTracks().forEach((track) => track.stop());
      return;
    }
    stream = next;
    video.srcObject = next;
    await video.play();
    if (generation !== token) return;
    camera.textContent = 'Stop camera';
    empty.hidden = true;
    video.hidden = false;
    drawOverlay(null);
    overlay.hidden = false;
    message('Analyzing camera frames…');
    while (generation === token && video.videoWidth) {
      await analyze(video, video.videoWidth, video.videoHeight, 640, token, true);
      await new Promise((resolve) => requestAnimationFrame(resolve));
    }
  } catch (error) {
    if (generation === token) {
      stopCamera();
      source.textContent = 'Paused';
      message(error.message || 'Could not start the camera.', true);
    }
  }
});

input.addEventListener('change', async () => {
  const file = input.files[0];
  if (!file) return;
  input.value = '';
  stopCamera();
  const token = generation;
  clearPrediction();
  source.textContent = 'Photo';
  message('Analyzing image…');
  try {
    const image = await createImageBitmap(file);
    try {
      await analyze(image, image.width, image.height, 1600, token);
    } finally {
      image.close();
    }
  } catch (error) {
    if (generation === token) message(error.message || 'Could not read the image.', true);
  }
});

window.addEventListener('pagehide', stopCamera);
