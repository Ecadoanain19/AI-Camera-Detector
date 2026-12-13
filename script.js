// model engine AI yang dipakai
const FACE = "https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.15";
const MP = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
const HAND_MODEL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

// Elemen halaman
const $ = id => document.getElementById(id);
const video = $("video"), canvas = $("overlay"), ctx = canvas.getContext("2d");
const startBtn = $("startBtn"), stopBtn = $("stopBtn"), switchBtn = $("switchBtn");

// Status aplikasi
let faceapi, handLandmarker, stream = null;
let facing = "user", deviceId = null, cameras = [], mirrored = true;
let session = 0, rafId = 0, faces = [], hands = [];

// Pemuatan model
async function loadModels() {
  if (!faceapi) {
    const lib = await import(`${FACE}/dist/face-api.esm.js`);
    await lib.nets.tinyFaceDetector.loadFromUri(`${FACE}/model/`);
    await lib.nets.ageGenderNet.loadFromUri(`${FACE}/model/`);
    faceapi = lib;
  }
  if (!handLandmarker) {
    const { FilesetResolver, HandLandmarker } = await import(`${MP}/vision_bundle.mjs`);
    const files = await FilesetResolver.forVisionTasks(`${MP}/wasm`);
    const create = delegate => HandLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: HAND_MODEL, delegate },
      runningMode: "VIDEO", numHands: 2, minHandDetectionConfidence: 0.55
    });
    // Sebagian HP tidak mendukung GPU, jadi ada cadangan CPU.
    handLandmarker = await create("GPU").catch(() => create("CPU"));
  }
}

// Kontrol kamera
async function openStream() {
  const size = { width: { ideal: 1280 }, height: { ideal: 720 } };
  const get = extra => navigator.mediaDevices.getUserMedia({ audio: false, video: { ...size, ...extra } });
  if (deviceId) return get({ deviceId: { exact: deviceId } });
  try {
    return await get({ facingMode: { exact: facing } });
  } catch (error) {
    if (error.name !== "OverconstrainedError") throw error;
    return get({ facingMode: { ideal: facing } }); // mis. webcam PC
  }
}

async function startCamera() {
  stopCamera();
  const id = session;
  startBtn.disabled = true;

  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("insecure");
    $("status").textContent = "Load System…";
    await loadModels();

    const newStream = await openStream();
    if (id !== session) return newStream.getTracks().forEach(t => t.stop());
    stream = newStream;
    video.srcObject = stream;
    await video.play();

    const track = stream.getVideoTracks()[0];
    const actual = track.getSettings().facingMode;
    const isBack = actual ? actual === "environment" : /back|rear|belakang|environment/i.test(track.label);
    mirrored = !isBack; // depan & webcam PC: mirror, belakang: normal
    video.classList.toggle("mirror", mirrored);

    cameras = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === "videoinput");
    if (id !== session) return;

    $("placeholder").hidden = true;
    stopBtn.disabled = false;
    switchBtn.disabled = cameras.length < 2;
    $("status").textContent = (isBack ? "Kamera belakang (normal)" : "Kamera depan (mirror)") +
      (cameras.length < 2 ? ". Perangkat ini hanya punya satu kamera." : "");

    faceLoop(id);
    handLoop(id);
  } catch (error) {
    if (id !== session) return;
    console.error(error);
    stopCamera();
    const messages = {
      NotAllowedError: "Izin kamera ditolak. Izinkan kamera di pengaturan browser.",
      NotFoundError: "Kamera tidak ditemukan.",
      NotReadableError: "Kamera sedang dipakai aplikasi lain."
    };
    $("status").textContent = error.message === "insecure"
      ? "Buka halaman ini lewat HTTPS atau localhost."
      : messages[error.name] || "Gagal memuat kamera atau AI. Periksa koneksi internet.";
  }
}

function stopCamera() {
  session++;
  cancelAnimationFrame(rafId);
  stream?.getTracks().forEach(t => t.stop());
  stream = null;
  video.srcObject = null;
  faces = [];
  hands = [];
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ["faceCount", "genderCount", "handCount", "fingerCount"].forEach(k => $(k).textContent = "–");
  $("placeholder").hidden = false;
  $("status").textContent = "Kamera belum aktif";
  startBtn.disabled = false;
  stopBtn.disabled = switchBtn.disabled = true;
}

function switchCamera() {
  const settings = stream.getVideoTracks()[0].getSettings();
  if (settings.facingMode) {
    facing = settings.facingMode === "user" ? "environment" : "user";
    deviceId = null;
  } else {
    // Perangkat tanpa info depan/belakang: putar daftar kamera.
    const i = cameras.findIndex(c => c.deviceId === settings.deviceId);
    deviceId = cameras[(i + 1) % cameras.length].deviceId;
  }
  startCamera();
}

// Deteksi wajah dan perkiraan gender
// Wajah dan gender cukup dicek beberapa kali per detik agar ringan di HP.
async function faceLoop(id) {
  if (id !== session) return;
  try {
    if (video.readyState >= 2) {
      const options = new faceapi.TinyFaceDetectorOptions({ inputSize: 416, scoreThreshold: 0.5 });
      const result = await faceapi.detectAllFaces(video, options).withAgeAndGender();
      if (id !== session) return;
      faces = result.map(f => ({
        box: f.detection.box,
        gender: f.genderProbability < 0.75 ? "Belum yakin" : f.gender === "male" ? "Pria" : "Wanita"
      }));
      const total = name => faces.filter(f => f.gender === name).length;
      $("faceCount").textContent = faces.length;
      $("genderCount").textContent =
        `Pria: ${total("Pria")}\nWanita: ${total("Wanita")}\nBelum yakin: ${total("Belum yakin")}`;
    }
  } catch (error) {
    console.error(error);
  }
  setTimeout(() => faceLoop(id), 250);
}

// Deteksi tangan dan penghitungan jari
// Memakai sudut sendi (3D), sehingga tetap bekerja saat tangan miring.
function countFingers(points) {
  let count = 0;
  [[8, 6], [12, 10], [16, 14], [20, 18]].forEach(([tip, pip]) => {
    if (points[tip].y < points[pip].y - 0.015) count++;
  });

  const distance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
  if (distance(points[4], points[5]) > distance(points[3], points[5]) * 1.12) {
    count++;
  }

  return count;
}

function drawFace(detection) {
  const box = detection.boundingBox;
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = Math.max(2, canvas.width / 450);
  ctx.strokeRect(box.originX, box.originY, box.width, box.height);
  ctx.fillStyle = "#ffffff";
  ctx.font = `600 ${Math.max(14, canvas.width / 55)}px system-ui`;
  ctx.fillText("WAJAH", box.originX, Math.max(18, box.originY - 8));
}

function drawHand(points, label) {
  const links = [
    [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7],
    [7, 8], [5, 9], [9, 10], [10, 11], [11, 12], [9, 13],
    [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19],
    [19, 20], [0, 17]
  ];

  ctx.lineWidth = Math.max(2, canvas.width / 550);
  ctx.strokeStyle = "#0400ff";
  links.forEach(([a, b]) => {
    ctx.beginPath();
    ctx.moveTo(points[a].x * canvas.width, points[a].y * canvas.height);
    ctx.lineTo(points[b].x * canvas.width, points[b].y * canvas.height);
    ctx.stroke();
  });

  points.forEach(point => {
    ctx.beginPath();
    ctx.arc(
      point.x * canvas.width,
      point.y * canvas.height,
      Math.max(2, canvas.width / 260),
      0,
      Math.PI * 2
    );
    ctx.fillStyle = "#ffffff";
    ctx.fill();
  });

  const wrist = points[0];
  ctx.fillStyle = "#dbeafe";
  ctx.font = `600 ${Math.max(13, canvas.width / 60)}px system-ui`;
  ctx.fillText(label, wrist.x * canvas.width + 8, wrist.y * canvas.height - 10);
}

function handLoop(id, lastTime = -1) {
  if (id !== session) return;
  if (video.readyState >= 2 && video.currentTime !== lastTime) {
    lastTime = video.currentTime;
    if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      $("stage").style.setProperty("--r", video.videoWidth / video.videoHeight);
    }
    try {
      const result = handLandmarker.detectForVideo(video, performance.now());
      hands = result.landmarks.map((points, i) => ({
        points, fingers: countFingers(result.worldLandmarks[i])
      }));
      $("handCount").textContent = hands.length;
      $("fingerCount").textContent = hands.reduce((sum, hand) => sum + hand.fingers, 0);
      draw();
    } catch (error) {
      console.error(error);
    }
  }
  rafId = requestAnimationFrame(() => handLoop(id, lastTime));
}

// Gambar overlay deteksi
function drawFingerChain(points, joints, flip, width, height) {
  const point = index => ({
    x: flip(points[index].x * width),
    y: points[index].y * height
  });
  const first = point(joints[0]);

  ctx.beginPath();
  ctx.moveTo(first.x, first.y);
  for (let i = 1; i < joints.length - 1; i++) {
    const joint = point(joints[i]);
    const next = point(joints[i + 1]);
    ctx.quadraticCurveTo(joint.x, joint.y, (joint.x + next.x) / 2, (joint.y + next.y) / 2);
  }

  const last = point(joints[joints.length - 1]);
  ctx.lineTo(last.x, last.y);
  ctx.stroke();
}

function draw() {
  const w = canvas.width, h = canvas.height;
  const flip = x => mirrored ? w - x : x; // koordinat dibalik, teks tetap terbaca
  ctx.clearRect(0, 0, w, h);
  ctx.lineWidth = Math.max(2, w / 400);
  ctx.font = `600 ${Math.max(16, w / 40)}px system-ui`;

  faces.forEach(({ box, gender }) => {
    const x = mirrored ? w - box.x - box.width : box.x;
    ctx.strokeStyle = ctx.fillStyle = "#ffffff";
    ctx.strokeRect(x, box.y, box.width, box.height);
    ctx.fillText(gender, x, Math.max(24, box.y - 8));
  });

  hands.forEach(({ points, fingers }) => {
    ctx.strokeStyle = "#FFFF00";
    ctx.lineWidth = Math.max(2, w / 550);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    [[0, 5], [5, 9], [9, 13], [13, 17], [0, 17]].forEach(([a, b]) => {
      ctx.beginPath();
      ctx.moveTo(flip(points[a].x * w), points[a].y * h);
      ctx.lineTo(flip(points[b].x * w), points[b].y * h);
      ctx.stroke();
    });

    [[0, 1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]
      .forEach(chain => drawFingerChain(points, chain, flip, w, h));

    points.forEach(point => {
      ctx.beginPath();
      ctx.arc(flip(point.x * w), point.y * h, Math.max(2, w / 260), 0, Math.PI * 2);
      ctx.fillStyle = "#FFFF00";
      ctx.fill();
    });

    ctx.fillStyle = "#FFFF00";
    ctx.fillText(`${fingers} jari`, flip(points[0].x * w), points[0].y * h + 24);
  });
}

// Pengendali tombol dan lifecycle halaman
startBtn.addEventListener("click", startCamera);
stopBtn.addEventListener("click", stopCamera);
switchBtn.addEventListener("click", switchCamera);
window.addEventListener("pagehide", stopCamera);
