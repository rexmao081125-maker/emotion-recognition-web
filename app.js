/*
 * 实时面部表情识别 —— 前端逻辑
 * 技术：@vladmandic/face-api（TensorFlow.js），全部推理在浏览器本地完成。
 * 关键流程：模型加载 -> 开启摄像头 -> 检测循环（人脸检测 + 表情识别）-> 更新结果面板。
 */

// 模型权重 CDN 地址（与 index.html 中引入的 face-api.js 版本保持一致）
const MODEL_URL = 'https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.15/model/';

// 表情类别：key 对应 face-api 返回的 expressions 字段，label 为中文展示名
const EMOTIONS = [
  { key: 'happy', label: '开心' },
  { key: 'sad', label: '难过' },
  { key: 'angry', label: '生气' },
  { key: 'surprised', label: '惊讶' },
  { key: 'fearful', label: '害怕' },
  { key: 'disgusted', label: '厌恶' },
  { key: 'neutral', label: '中性' },
];

// ---------- DOM 引用 ----------
const video = document.getElementById('video');
const overlay = document.getElementById('overlay');
const placeholder = document.getElementById('placeholder');
const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');
const statusEl = document.getElementById('status');
const faceCountEl = document.getElementById('faceCount');
const dominantEmotionEl = document.getElementById('dominantEmotion');
const dominantConfidenceEl = document.getElementById('dominantConfidence');
const barsEl = document.getElementById('bars');
const emptyHintEl = document.getElementById('emptyHint');

// ---------- 运行状态 ----------
let modelsLoaded = false;   // 模型是否已加载完成
let stream = null;          // 摄像头媒体流
let rafId = null;           // requestAnimationFrame 句柄
let running = false;         // 识别循环是否运行中
let detecting = false;       // 防止上一帧检测尚未结束就重复触发
let lastDetectTime = 0;      // 检测节流时间戳
const DETECT_INTERVAL = 200; // 每 200ms 检测一帧，降低计算压力

// ---------- 初始化条形图 ----------
const barRows = {}; // key -> { fill, pct }
EMOTIONS.forEach(({ key, label }) => {
  const row = document.createElement('div');
  row.className = 'bar-row';
  row.innerHTML = `
    <span class="name">${label}</span>
    <div class="bar-track"><div class="bar-fill"></div></div>
    <span class="pct">0%</span>`;
  barsEl.appendChild(row);
  barRows[key] = {
    fill: row.querySelector('.bar-fill'),
    pct: row.querySelector('.pct'),
  };
});

// ---------- 工具函数 ----------
function setStatus(message, isError = false) {
  statusEl.textContent = message;
  statusEl.classList.toggle('error', isError);
}

function resetResultPanel() {
  faceCountEl.textContent = '未检测到人脸';
  dominantEmotionEl.textContent = '—';
  dominantConfidenceEl.textContent = '';
  emptyHintEl.style.display = 'block';
  EMOTIONS.forEach(({ key }) => {
    barRows[key].fill.style.width = '0%';
    barRows[key].pct.textContent = '0%';
  });
}

function clearOverlay() {
  const ctx = overlay.getContext('2d');
  ctx.clearRect(0, 0, overlay.width, overlay.height);
}

// ---------- 模型加载 ----------
async function loadModels() {
  if (modelsLoaded) return;

  // 脚本 CDN 加载失败时，window.faceapi 不存在
  if (typeof faceapi === 'undefined') {
    throw new Error('识别库加载失败，请检查网络后刷新页面重试。');
  }

  setStatus('正在下载识别模型（首次使用需联网），请稍候……');

  // tinyFaceDetector：轻量人脸检测；faceExpressionNet：表情识别
  await Promise.all([
    faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_URL),
    faceapi.nets.faceExpressionNet.loadFromUri(MODEL_URL),
  ]);

  modelsLoaded = true;
  setStatus('模型已就绪。');
}

// ---------- 摄像头开启 ----------
async function startCamera() {
  stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 640 }, height: { ideal: 480 } },
    audio: false,
  });
  video.srcObject = stream;

  await new Promise((resolve) => {
    if (video.readyState >= 2) return resolve();
    video.onloadedmetadata = resolve;
  });

  // 画布像素尺寸与视频源一致，保证人脸框坐标对应正确
  overlay.width = video.videoWidth;
  overlay.height = video.videoHeight;

  await video.play();
}

// ---------- 检测循环 ----------
async function detectFrame() {
  if (!running) return;

  const options = new faceapi.TinyFaceDetectorOptions({
    inputSize: 320,
    scoreThreshold: 0.5,
  });

  // 检测所有人脸，并附带表情识别结果
  const results = await faceapi
    .detectAllFaces(video, options)
    .withFaceExpressions();

  clearOverlay();

  if (results.length > 0) {
    // 在视频画面上绘制人脸框
    await faceapi.draw.drawDetections(overlay, results);

    faceCountEl.textContent =
      results.length === 1 ? '检测到 1 张人脸' : `检测到 ${results.length} 张人脸`;
    emptyHintEl.style.display = 'none';

    // 取第一张人脸的表情结果更新面板
    const expressions = results[0].expressions;
    updateResultPanel(expressions);
  } else {
    resetResultPanel();
  }
}

function updateResultPanel(expressions) {
  // 找出概率最高的表情
  let topKey = EMOTIONS[0].key;
  let topValue = -1;
  EMOTIONS.forEach(({ key }) => {
    const value = expressions[key];
    if (value > topValue) {
      topValue = value;
      topKey = key;
    }
  });

  const topLabel = EMOTIONS.find((e) => e.key === topKey).label;
  dominantEmotionEl.textContent = topLabel;
  dominantConfidenceEl.textContent = `置信度 ${(topValue * 100).toFixed(1)}%`;

  // 更新各类别概率条形图
  EMOTIONS.forEach(({ key }) => {
    const pct = Math.max(0, Math.min(1, expressions[key])) * 100;
    barRows[key].fill.style.width = `${pct.toFixed(1)}%`;
    barRows[key].pct.textContent = `${pct.toFixed(1)}%`;
  });
}

function loop() {
  if (!running) return;
  rafId = requestAnimationFrame(loop);

  const now = Date.now();
  // 节流：距上次检测超过间隔，且上一帧已结束，才执行新检测
  if (!detecting && now - lastDetectTime >= DETECT_INTERVAL) {
    detecting = true;
    lastDetectTime = now;
    detectFrame()
      .catch((err) => console.error('检测出错：', err))
      .finally(() => {
        detecting = false;
      });
  }
}

// ---------- 开始 / 停止 ----------
async function start() {
  if (running) return;
  startBtn.disabled = true;
  stopBtn.disabled = false;

  try {
    await loadModels();
    await startCamera();

    running = true;
    placeholder.classList.add('hidden');
    resetResultPanel();
    setStatus('正在识别中…… 可移动面部观察表情变化。');
    loop();
  } catch (err) {
    handleStartError(err);
    stopCameraResources();
    startBtn.disabled = false;
    stopBtn.disabled = true;
  }
}

function stopCameraResources() {
  running = false;
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    stream = null;
  }
  video.srcObject = null;
  clearOverlay();
  resetResultPanel();
  placeholder.classList.remove('hidden');
}

function stop() {
  stopCameraResources();
  startBtn.disabled = false;
  stopBtn.disabled = true;
  setStatus('摄像头已关闭。');
}

function handleStartError(err) {
  let message;
  if (err && (err.name === 'NotAllowedError' || err.name === 'SecurityError')) {
    message = '摄像头权限被拒绝：请在浏览器地址栏的站点权限中允许摄像头访问后重试。';
  } else if (err && err.name === 'NotFoundError') {
    message = '未检测到可用摄像头设备。';
  } else if (err && err.name === 'NotReadableError') {
    message = '摄像头被其他应用占用，请关闭后重试。';
  } else {
    message = `启动失败：${err && err.message ? err.message : '未知错误'}。请检查网络与摄像头权限后刷新重试。`;
  }
  setStatus(message, true);
  console.error(err);
}

// ---------- 事件绑定 ----------
startBtn.addEventListener('click', start);
stopBtn.addEventListener('click', stop);

// 页面卸载时释放摄像头
window.addEventListener('beforeunload', () => {
  if (stream) stream.getTracks().forEach((t) => t.stop());
});
