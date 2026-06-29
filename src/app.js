(() => {
  "use strict";

  const HANDS_CDN = "https://cdn.jsdelivr.net/npm/@mediapipe/hands@0.4.1675469240/";
  const SEGMENTATION_CDN = "https://cdn.jsdelivr.net/npm/@mediapipe/selfie_segmentation@0.1.1675465747/";
  const TIP_IDS = [4, 8, 12, 20];
  const LOW_POWER_DEVICE =
    (navigator.hardwareConcurrency || 8) <= 4 ||
    (navigator.deviceMemory || 8) <= 4;
  const FILTER_SCALE = LOW_POWER_DEVICE ? 0.28 : 0.28;
  const MAX_FILTER_PIXELS = LOW_POWER_DEVICE ? 90000 : 98000;
  const BASE_FILTER_INTERVAL = LOW_POWER_DEVICE ? 135 : 118;
  const HANDS_PROCESS_INTERVAL = LOW_POWER_DEVICE ? 66 : 42;
  const SEGMENTATION_PROCESS_INTERVAL = LOW_POWER_DEVICE ? 180 : 120;
  const MAX_RENDER_WIDTH = 1280;

  const app = document.getElementById("app");
  const video = document.getElementById("camera");
  const stage = document.getElementById("stage");
  const ctx = stage.getContext("2d", { alpha: false });
  const status = document.getElementById("status");
  const statusText = document.getElementById("statusText");
  const startButton = document.getElementById("startButton");
  const demoButton = document.getElementById("demoButton");
  const resetButton = document.getElementById("resetButton");
  const smoothingInput = document.getElementById("smoothingInput");

  const sourceCanvas = document.createElement("canvas");
  const sourceCtx = sourceCanvas.getContext("2d", { willReadFrequently: true });
  const maskRawCanvas = document.createElement("canvas");
  const maskRawCtx = maskRawCanvas.getContext("2d");
  const maskCanvas = document.createElement("canvas");
  const maskCtx = maskCanvas.getContext("2d");
  const filterCanvases = {
    red: document.createElement("canvas"),
    blue: document.createElement("canvas"),
    green: document.createElement("canvas")
  };
  const filterContexts = Object.fromEntries(
    Object.entries(filterCanvases).map(([key, canvas]) => [
      key,
      canvas.getContext("2d")
    ])
  );

  const state = {
    mode: "idle",
    stream: null,
    hands: null,
    segmentation: null,
    modelsReady: false,
    processing: false,
    processingToken: 0,
    frameIndex: 0,
    filteredFrame: -1,
    latestHands: [],
    smoothedHands: null,
    activeRenderHands: null,
    fullHands: [],
    handRegions: [],
    lastHandsAt: 0,
    lastHandsSendAt: 0,
    lastSegmentationSendAt: 0,
    lastOneHandNotice: 0,
    lastMaskAt: 0,
    statusTimer: 0,
    renderWidth: 0,
    renderHeight: 0,
    filterWidth: 0,
    filterHeight: 0,
    gesturePrevious: null,
    gestureMotion: 0.18,
    vectorDynamics: 0.32,
    vectorPalette: 0.5,
    paintStroke: 0.36,
    paintSmear: 0.24,
    paintLight: 0.45,
    paintAngle: 0,
    paintDeposit: 0.38,
    paintSplatter: 0.16,
    swirlCenterX: 0.54,
    swirlCenterY: 0.42,
    swirlStrength: 0.48,
    yellowHighlight: 0.42,
    impastoStrength: 0.4,
    motionAngle: 0,
    motionPulse: 0,
    previousHandSpan: null,
    spreadVelocity: 0,
    expansionBurst: 0,
    contractionBurst: 0,
    brushLength: 0.42,
    brushCurvature: 0.4,
    brushDensity: 0.58,
    flowStrength: 0.45,
    vortexRadius: 0.55,
    blueIntensity: 0.44,
    strokeContrast: 0.48,
    fistAmount: 0,
    openAmount: 0.7,
    handsCrossed: false,
    crossLatch: false,
    paletteMode: 0,
    canvasTexture: null,
    filterBuffers: null,
    lastFilterUpdateAt: 0,
    lastFilterCost: 0,
    filterUpdateInterval: BASE_FILTER_INTERVAL,
    lowPerformance: LOW_POWER_DEVICE,
    cover: { x: 0, y: 0, width: 0, height: 0 }
  };

  function setStatus(message, type = "normal", autoHide = 0) {
    window.clearTimeout(state.statusTimer);
    statusText.textContent = message;
    status.classList.toggle("is-error", type === "error");
    status.classList.toggle("is-loading", type === "loading");
    status.classList.remove("is-hidden");
    if (autoHide > 0) {
      state.statusTimer = window.setTimeout(() => status.classList.add("is-hidden"), autoHide);
    }
  }

  function resizeCanvases() {
    const cssWidth = Math.max(1, window.innerWidth);
    const cssHeight = Math.max(1, window.innerHeight);
    const density = Math.min(window.devicePixelRatio || 1, 1.5);
    const widthLimit = Math.min(cssWidth * density, MAX_RENDER_WIDTH);
    const scale = widthLimit / cssWidth;
    const width = Math.max(1, Math.round(cssWidth * scale));
    const height = Math.max(1, Math.round(cssHeight * scale));

    if (stage.width === width && stage.height === height) return;

    stage.width = width;
    stage.height = height;
    state.renderWidth = width;
    state.renderHeight = height;

    let fxWidth = Math.max(280, Math.round(width * FILTER_SCALE));
    let fxHeight = Math.max(158, Math.round(height * FILTER_SCALE));
    const filterPixels = fxWidth * fxHeight;
    if (filterPixels > MAX_FILTER_PIXELS) {
      const pixelScale = Math.sqrt(MAX_FILTER_PIXELS / filterPixels);
      fxWidth = Math.max(280, Math.round(fxWidth * pixelScale));
      fxHeight = Math.max(158, Math.round(fxHeight * pixelScale));
    }
    state.filterWidth = fxWidth;
    state.filterHeight = fxHeight;
    state.filterBuffers = null;

    for (const canvas of [sourceCanvas, maskRawCanvas, maskCanvas, ...Object.values(filterCanvases)]) {
      canvas.width = fxWidth;
      canvas.height = fxHeight;
    }
    state.canvasTexture = new Uint8Array(fxWidth * fxHeight);
    for (let y = 0; y < fxHeight; y += 1) {
      for (let x = 0; x < fxWidth; x += 1) {
        const fiber =
          noiseAt(Math.floor(x / 3), Math.floor(y / 2), 31) * 0.58 +
          noiseAt(Math.floor(x / 13), Math.floor(y / 7), 47) * 0.28 +
          (Math.sin(x * 0.17 + y * 0.41) * 0.5 + 0.5) * 0.14;
        state.canvasTexture[y * fxWidth + x] = Math.round(fiber * 255);
      }
    }
    state.filteredFrame = -1;
    state.lastFilterUpdateAt = 0;
    updateCover();
  }

  function updateCover() {
    const sourceWidth = video.videoWidth || 1280;
    const sourceHeight = video.videoHeight || 720;
    const scale = Math.max(state.renderWidth / sourceWidth, state.renderHeight / sourceHeight);
    const width = sourceWidth * scale;
    const height = sourceHeight * scale;
    state.cover = {
      x: (state.renderWidth - width) / 2,
      y: (state.renderHeight - height) / 2,
      width,
      height
    };
  }

  function drawMirroredCover(targetCtx, image, targetWidth, targetHeight) {
    const sourceWidth = image.videoWidth || image.width || 1280;
    const sourceHeight = image.videoHeight || image.height || 720;
    const scale = Math.max(targetWidth / sourceWidth, targetHeight / sourceHeight);
    const width = sourceWidth * scale;
    const height = sourceHeight * scale;
    const x = (targetWidth - width) / 2;
    const y = (targetHeight - height) / 2;

    targetCtx.save();
    targetCtx.translate(targetWidth, 0);
    targetCtx.scale(-1, 1);
    targetCtx.drawImage(image, x, y, width, height);
    targetCtx.restore();
  }

  function mapLandmark(landmark) {
    return {
      x: state.renderWidth - (state.cover.x + landmark.x * state.cover.width),
      y: state.cover.y + landmark.y * state.cover.height
    };
  }

  function handCenterX(points) {
    return points.reduce((sum, point) => sum + point.x, 0) / points.length;
  }

  function pointDistance(a, b) {
    return Math.hypot(a.x - b.x, a.y - b.y);
  }

  function segmentsIntersect(a, b, c, d) {
    const cross = (p, q, r) =>
      (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x);
    const abC = cross(a, b, c);
    const abD = cross(a, b, d);
    const cdA = cross(c, d, a);
    const cdB = cross(c, d, b);
    return abC * abD < 0 && cdA * cdB < 0;
  }

  function handOpenness(hand) {
    const palmScale = Math.max(
      1,
      (pointDistance(hand[0], hand[5]) +
        pointDistance(hand[0], hand[9]) +
        pointDistance(hand[0], hand[17])) /
        3
    );
    const fingerPairs = [
      [8, 6],
      [12, 10],
      [16, 14],
      [20, 18]
    ];
    let extended = 0;
    for (const [tip, pip] of fingerPairs) {
      const tipDistance = pointDistance(hand[0], hand[tip]);
      const pipDistance = pointDistance(hand[0], hand[pip]);
      extended += Math.max(0, Math.min(1, (tipDistance - pipDistance * 0.92) / (palmScale * 0.42)));
    }
    const palmCenter = {
      x: (hand[0].x + hand[5].x + hand[9].x + hand[17].x) / 4,
      y: (hand[0].y + hand[5].y + hand[9].y + hand[17].y) / 4
    };
    const thumb = Math.max(
      0,
      Math.min(1, (pointDistance(hand[4], palmCenter) / palmScale - 0.5) / 0.72)
    );
    return (extended + thumb) / 5;
  }

  function updateHandPoseMetrics(fullHands) {
    if (fullHands.length !== 2) {
      state.handRegions = [];
      return;
    }

    const openness = fullHands.map(handOpenness);
    state.openAmount += ((openness[0] + openness[1]) / 2 - state.openAmount) * 0.15;
    const fistTarget = Math.max(1 - openness[0], 1 - openness[1]);
    state.fistAmount += (fistTarget - state.fistAmount) * 0.16;

    const palmCenters = fullHands.map((hand) => ({
      x: (hand[0].x + hand[5].x + hand[9].x + hand[17].x) / 4,
      y: (hand[0].y + hand[5].y + hand[9].y + hand[17].y) / 4
    }));
    const palmScales = fullHands.map(
      (hand) =>
        (pointDistance(hand[0], hand[5]) +
          pointDistance(hand[0], hand[9]) +
          pointDistance(hand[0], hand[17])) /
        3
    );
    state.handRegions = palmCenters.map((center, index) => ({
      x: center.x,
      y: center.y,
      radius: palmScales[index] * 1.65
    }));

    const closePalms =
      pointDistance(palmCenters[0], palmCenters[1]) <
      (palmScales[0] + palmScales[1]) * 1.45;
    const crossed =
      closePalms &&
      (segmentsIntersect(fullHands[0][0], fullHands[0][12], fullHands[1][0], fullHands[1][12]) ||
        (fullHands[0][0].x - fullHands[1][0].x) *
          (fullHands[0][12].x - fullHands[1][12].x) <
          0);
    state.handsCrossed = crossed;
    if (crossed && !state.crossLatch) {
      state.paletteMode = state.paletteMode === 0 ? 1 : 0;
      state.crossLatch = true;
    } else if (!crossed) {
      state.crossLatch = false;
    }
  }

  function smoothingAlpha() {
    const smoothness = Number(smoothingInput.value) / 100;
    return 0.72 - smoothness * 0.5;
  }

  function smoothHands(sortedHands) {
    if (sortedHands.length !== 2) return null;
    const alpha = smoothingAlpha();
    if (!state.smoothedHands) {
      state.smoothedHands = sortedHands.map((hand) => hand.map((point) => ({ ...point })));
      return state.smoothedHands;
    }

    for (let handIndex = 0; handIndex < 2; handIndex += 1) {
      for (let pointIndex = 0; pointIndex < TIP_IDS.length; pointIndex += 1) {
        const previous = state.smoothedHands[handIndex][pointIndex];
        const next = sortedHands[handIndex][pointIndex];
        previous.x += (next.x - previous.x) * alpha;
        previous.y += (next.y - previous.y) * alpha;
      }
    }
    return state.smoothedHands;
  }

  function handleHandsResults(results) {
    const landmarks = results.multiHandLandmarks || [];
    state.lastHandsAt = performance.now();

    const mappedFull = landmarks.map((hand) => hand.map(mapLandmark));
    mappedFull.sort((a, b) => handCenterX(a) - handCenterX(b));
    const mapped = mappedFull.map((hand) => TIP_IDS.map((id) => hand[id]));
    state.latestHands = mapped;
    state.fullHands = mappedFull;

    if (mapped.length === 2) {
      smoothHands(mapped);
      updateHandPoseMetrics(mappedFull);
      if (state.mode === "camera") {
        setStatus("双手已识别", "normal", 1200);
      }
      return;
    }

    state.smoothedHands = null;
    state.fullHands = [];
    state.handRegions = [];
    if (state.mode === "camera" && mapped.length === 1) {
      const now = performance.now();
      if (now - state.lastOneHandNotice > 1200) {
        state.lastOneHandNotice = now;
        setStatus("只识别到一只手，请将双手完整放入画面", "normal");
      }
    } else if (state.mode === "camera" && mapped.length === 0) {
      setStatus("请将双手伸开放入画面", "normal");
    }
  }

  function handleSegmentationResults(results) {
    const width = state.filterWidth;
    const height = state.filterHeight;
    if (!results.segmentationMask || !width || !height) return;

    maskRawCtx.save();
    maskRawCtx.clearRect(0, 0, width, height);
    maskRawCtx.filter = `blur(${Math.max(4, Math.round(width / 90))}px)`;
    drawMirroredCover(maskRawCtx, results.segmentationMask, width, height);
    maskRawCtx.restore();

    maskCtx.save();
    if (state.lastMaskAt) {
      maskCtx.globalCompositeOperation = "destination-out";
      maskCtx.globalAlpha = 0.42;
      maskCtx.fillRect(0, 0, width, height);
    }
    maskCtx.globalCompositeOperation = "source-over";
    maskCtx.globalAlpha = state.lastMaskAt ? 0.42 : 1;
    maskCtx.drawImage(maskRawCanvas, 0, 0);
    maskCtx.restore();
    state.lastMaskAt = performance.now();
  }

  async function loadModels() {
    if (state.modelsReady) return;
    if (typeof window.Hands !== "function" || typeof window.SelfieSegmentation !== "function") {
      throw new Error("MediaPipe 脚本未能加载");
    }

    setStatus("正在加载 MediaPipe 模型…", "loading");
    startButton.disabled = true;
    demoButton.disabled = true;

    try {
      state.hands = new window.Hands({
        locateFile: (file) => `${HANDS_CDN}${file}`
      });
      state.hands.setOptions({
        maxNumHands: 2,
        modelComplexity: 1,
        minDetectionConfidence: 0.65,
        minTrackingConfidence: 0.58
      });
      state.hands.onResults(handleHandsResults);

      state.segmentation = new window.SelfieSegmentation({
        locateFile: (file) => `${SEGMENTATION_CDN}${file}`
      });
      state.segmentation.setOptions({ modelSelection: 1 });
      state.segmentation.onResults(handleSegmentationResults);

      // MediaPipe solution bundles share temporary WASM globals during startup.
      // Initialize sequentially to prevent the two runtimes from clobbering each other.
      await state.hands.initialize();
      await state.segmentation.initialize();
      state.modelsReady = true;
    } catch (error) {
      console.error("MediaPipe 模型加载失败", error);
      throw new Error("MediaPipe 模型加载失败，请检查网络后重试");
    } finally {
      startButton.disabled = false;
      demoButton.disabled = false;
    }
  }

  function cameraErrorMessage(error) {
    if (!error) return "摄像头启动失败";
    if (error.name === "NotAllowedError" || error.name === "SecurityError") {
      return "摄像头权限被拒绝，请在浏览器地址栏中允许摄像头权限";
    }
    if (error.name === "NotFoundError" || error.name === "DevicesNotFoundError") {
      return "没有找到摄像头，请连接摄像头后重试";
    }
    if (
      error.name === "NotReadableError" ||
      error.name === "TrackStartError" ||
      error.name === "AbortError"
    ) {
      return "摄像头可能被其他软件占用，请关闭占用摄像头的程序后重试";
    }
    return `摄像头启动失败：${error.message || "未知错误"}`;
  }

  async function startCamera() {
    if (location.protocol === "file:") {
      setStatus("不能通过 file:// 使用摄像头，请双击“启动AR.bat”运行", "error");
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      setStatus("当前浏览器不支持摄像头访问，请使用最新版 Chrome 或 Edge", "error");
      return;
    }

    stopCurrentMode();
    state.mode = "loading";
    try {
      await loadModels();
      setStatus("正在请求摄像头权限…", "loading");
      state.stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: "user",
          width: { ideal: 1280 },
          height: { ideal: 720 },
          frameRate: { ideal: 30, max: 60 }
        }
      });
      video.srcObject = state.stream;
      await video.play();
      updateCover();
      state.mode = "camera";
      state.processingToken += 1;
      app.classList.add("is-running");
      setStatus("摄像头已启动，正在识别双手…", "loading");
      processCamera(state.processingToken);
    } catch (error) {
      state.mode = "idle";
      app.classList.remove("is-running");
      const message = error.message?.startsWith("MediaPipe")
        ? error.message
        : cameraErrorMessage(error);
      setStatus(message, "error");
      stopStream();
    }
  }

  function stopStream() {
    if (state.stream) {
      for (const track of state.stream.getTracks()) track.stop();
    }
    state.stream = null;
    video.srcObject = null;
  }

  function stopCurrentMode() {
    state.processingToken += 1;
    state.processing = false;
    stopStream();
    state.latestHands = [];
    state.smoothedHands = null;
    state.activeRenderHands = null;
    state.fullHands = [];
    state.handRegions = [];
    state.gesturePrevious = null;
    state.gestureMotion = 0.18;
    state.paintStroke = 0.36;
    state.paintSmear = 0.24;
    state.paintLight = 0.45;
    state.paintAngle = 0;
    state.paintDeposit = 0.38;
    state.paintSplatter = 0.16;
    state.swirlCenterX = 0.54;
    state.swirlCenterY = 0.42;
    state.swirlStrength = 0.48;
    state.yellowHighlight = 0.42;
    state.impastoStrength = 0.4;
    state.motionAngle = 0;
    state.motionPulse = 0;
    state.previousHandSpan = null;
    state.spreadVelocity = 0;
    state.expansionBurst = 0;
    state.contractionBurst = 0;
    state.brushLength = 0.42;
    state.brushCurvature = 0.4;
    state.brushDensity = 0.58;
    state.flowStrength = 0.45;
    state.vortexRadius = 0.55;
    state.blueIntensity = 0.44;
    state.strokeContrast = 0.48;
    state.fistAmount = 0;
    state.openAmount = 0.7;
    state.handsCrossed = false;
    state.crossLatch = false;
    state.paletteMode = 0;
    state.lastMaskAt = 0;
    state.lastHandsSendAt = 0;
    state.lastSegmentationSendAt = 0;
    state.lastFilterUpdateAt = 0;
    state.filterUpdateInterval = BASE_FILTER_INTERVAL;
    maskCtx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
    app.classList.remove("is-running");
  }

  async function processCamera(token) {
    if (state.processing || state.mode !== "camera" || token !== state.processingToken) return;
    if (video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
      requestAnimationFrame(() => processCamera(token));
      return;
    }

    const now = performance.now();
    const shouldProcessHands = now - state.lastHandsSendAt >= HANDS_PROCESS_INTERVAL;
    const shouldProcessSegmentation =
      now - state.lastSegmentationSendAt >= SEGMENTATION_PROCESS_INTERVAL;
    if (!shouldProcessHands && !shouldProcessSegmentation) {
      requestAnimationFrame(() => processCamera(token));
      return;
    }

    state.processing = true;
    try {
      if (shouldProcessHands) {
        state.lastHandsSendAt = now;
        await state.hands.send({ image: video });
        state.frameIndex += 1;
      }
      if (shouldProcessSegmentation && state.mode === "camera" && token === state.processingToken) {
        state.lastSegmentationSendAt = now;
        await state.segmentation.send({ image: video });
      }
    } catch (error) {
      console.error("MediaPipe 处理失败", error);
      setStatus("MediaPipe 处理发生错误，请重置后重试", "error");
    } finally {
      state.processing = false;
    }

    if (state.mode === "camera" && token === state.processingToken) {
      requestAnimationFrame(() => processCamera(token));
    }
  }

  function noiseAt(x, y, frame) {
    const value = Math.sin(x * 12.9898 + y * 78.233 + frame * 0.013) * 43758.5453;
    return value - Math.floor(value);
  }

  function lerpValue(a, b, amount) {
    return a + (b - a) * amount;
  }

  function softNoise(x, y, scale, frame) {
    const gx = x / scale;
    const gy = y / scale;
    const x0 = Math.floor(gx);
    const y0 = Math.floor(gy);
    const tx = smoothstep(0, 1, gx - x0);
    const ty = smoothstep(0, 1, gy - y0);
    const a = noiseAt(x0, y0, frame);
    const b = noiseAt(x0 + 1, y0, frame);
    const c = noiseAt(x0, y0 + 1, frame);
    const d = noiseAt(x0 + 1, y0 + 1, frame);
    return lerpValue(lerpValue(a, b, tx), lerpValue(c, d, tx), ty);
  }

  function clampByte(value) {
    return Math.max(0, Math.min(255, value));
  }

  function smoothstep(edge0, edge1, value) {
    const range = edge1 - edge0;
    const t = Math.max(
      0,
      Math.min(1, range === 0 ? 0 : (value - edge0) / range)
    );
    return t * t * (3 - 2 * t);
  }

  function mixColor(colorA, colorB, amount) {
    const mix = Math.max(0, Math.min(1, amount));
    return [
      colorA[0] + (colorB[0] - colorA[0]) * mix,
      colorA[1] + (colorB[1] - colorA[1]) * mix,
      colorA[2] + (colorB[2] - colorA[2]) * mix
    ];
  }

  function ensureFilterBuffers(width, height) {
    const buffers = state.filterBuffers;
    if (buffers && buffers.width === width && buffers.height === height) {
      return buffers;
    }

    state.filterBuffers = {
      width,
      height,
      outputs: {
        red: new ImageData(width, height),
        blue: new ImageData(width, height),
        green: new ImageData(width, height)
      },
      lumaMap: new Uint8Array(width * height)
    };
    return state.filterBuffers;
  }

  function updateGestureStyle(hands) {
    if (!hands || hands.length !== 2 || !state.renderWidth || !state.renderHeight) return;

    const current = hands.flat().map((point) => ({ x: point.x, y: point.y }));
    const diagonal = Math.hypot(state.renderWidth, state.renderHeight);
    let movementTarget = 0;
    let movementX = 0;
    let movementY = 0;

    if (state.gesturePrevious?.length === current.length) {
      let movement = 0;
      for (let index = 0; index < current.length; index += 1) {
        const deltaX = current[index].x - state.gesturePrevious[index].x;
        const deltaY = current[index].y - state.gesturePrevious[index].y;
        movement += Math.hypot(deltaX, deltaY);
        movementX += deltaX;
        movementY += deltaY;
      }
      movementTarget = Math.min(1, (movement / current.length / diagonal) * 48);
      movementX /= current.length;
      movementY /= current.length;
    }

    state.gesturePrevious = current;
    state.gestureMotion +=
      (movementTarget - state.gestureMotion) * (movementTarget > state.gestureMotion ? 0.14 : 0.07);
    if (Math.hypot(movementX, movementY) > diagonal * 0.0008) {
      const motionAngleTarget = Math.atan2(movementY, movementX);
      const motionAngleDifference = Math.atan2(
        Math.sin(motionAngleTarget - state.motionAngle),
        Math.cos(motionAngleTarget - state.motionAngle)
      );
      state.motionAngle += motionAngleDifference * 0.22;
      state.motionPulse = Math.max(state.motionPulse, movementTarget);
    }
    state.motionPulse += (0 - state.motionPulse) * 0.075;

    const left = hands[0];
    const right = hands[1];
    const handSpan = Math.hypot(
      right[1].x - left[1].x,
      right[1].y - left[1].y
    ) / state.renderWidth;
    const tilt = Math.min(
      1,
      Math.abs(right[2].y - left[2].y) / (state.renderHeight * 0.32)
    );
    const verticalCenter =
      (left.reduce((sum, point) => sum + point.y, 0) +
        right.reduce((sum, point) => sum + point.y, 0)) /
      8 /
      state.renderHeight;
    const spread = Math.max(0, Math.min(1, (handSpan - 0.24) / 0.48));
    const spanDelta =
      state.previousHandSpan === null ? 0 : handSpan - state.previousHandSpan;
    state.previousHandSpan = handSpan;
    state.spreadVelocity += (spanDelta - state.spreadVelocity) * 0.22;
    if (spanDelta > 0.012) {
      state.expansionBurst = Math.max(
        state.expansionBurst,
        Math.min(1, spanDelta * 34)
      );
    } else if (spanDelta < -0.012) {
      state.contractionBurst = Math.max(
        state.contractionBurst,
        Math.min(1, -spanDelta * 34)
      );
    }
    state.expansionBurst *= 0.91;
    state.contractionBurst *= 0.91;
    const dynamicsTarget = Math.max(
      0.12,
      Math.min(1, 0.12 + state.gestureMotion * 0.58 + spread * 0.2 + tilt * 0.28)
    );
    const paletteTarget = Math.max(
      0,
      Math.min(1, verticalCenter * 0.58 + spread * 0.3 + tilt * 0.22)
    );

    state.vectorDynamics += (dynamicsTarget - state.vectorDynamics) * 0.09;
    state.vectorPalette += (paletteTarget - state.vectorPalette) * 0.055;
    const paintStrokeTarget = Math.min(
      0.66,
      0.22 + state.gestureMotion * 0.24 + spread * 0.12 + tilt * 0.08
    );
    const paintSmearTarget = Math.min(
      0.52,
      0.1 + state.gestureMotion * 0.3 + tilt * 0.1
    );
    const paintLightTarget = Math.min(
      1,
      0.28 + spread * 0.35 + (1 - verticalCenter) * 0.22 + state.gestureMotion * 0.18
    );
    const paintDepositTarget = Math.min(
      1,
      0.2 + spread * 0.34 + tilt * 0.22 + state.gestureMotion * 0.32
    );
    const paintSplatterTarget = Math.min(
      1,
      0.06 + state.gestureMotion * 0.72 + tilt * 0.18
    );
    const paintAngleTarget = Math.atan2(
      right[2].y - left[2].y,
      right[2].x - left[2].x
    );
    const handMidX =
      (left.reduce((sum, point) => sum + point.x, 0) +
        right.reduce((sum, point) => sum + point.x, 0)) /
      8 /
      state.renderWidth;
    const handMidY =
      (left.reduce((sum, point) => sum + point.y, 0) +
        right.reduce((sum, point) => sum + point.y, 0)) /
      8 /
      state.renderHeight;
    const swirlStrengthTarget = Math.min(
      0.74,
      0.25 +
        state.gestureMotion * 0.13 +
        tilt * 0.07 +
        spread * 0.27 +
        state.expansionBurst * 0.18 -
        state.contractionBurst * 0.07
    );
    const yellowHighlightTarget = Math.min(
      0.82,
      0.32 +
        spread * 0.12 +
        state.gestureMotion * 0.08 +
        (1 - verticalCenter) * 0.22 +
        state.contractionBurst * 0.08
    );
    const impastoTarget = Math.min(
      0.88,
      0.24 +
        state.gestureMotion * 0.12 +
        (1 - spread) * 0.13 +
        state.fistAmount * 0.4 -
        state.openAmount * 0.1
    );
    const brushLengthTarget = Math.min(
      1,
      0.18 + spread * 0.66 + state.expansionBurst * 0.2 + state.openAmount * 0.06
    );
    const brushCurvatureTarget = Math.min(
      1,
      0.22 + spread * 0.56 + swirlStrengthTarget * 0.18 + state.expansionBurst * 0.06
    );
    const brushDensityTarget = Math.min(
      1,
      0.82 - spread * 0.38 + state.contractionBurst * 0.14
    );
    const flowStrengthTarget = Math.min(
      1,
      0.24 +
        spread * 0.5 +
        state.expansionBurst * 0.2 +
        state.openAmount * 0.16
    );
    const vortexRadiusTarget = Math.min(
      1,
      0.22 + spread * 0.64 + state.expansionBurst * 0.16 - state.contractionBurst * 0.12
    );
    const blueIntensityTarget = Math.min(
      1,
      0.3 + verticalCenter * 0.5 + state.contractionBurst * 0.1
    );
    const strokeContrastTarget = Math.min(
      1,
      0.4 + state.fistAmount * 0.4 + (1 - spread) * 0.12
    );

    state.paintStroke += (paintStrokeTarget - state.paintStroke) * 0.08;
    state.paintSmear += (paintSmearTarget - state.paintSmear) * 0.1;
    state.paintLight += (paintLightTarget - state.paintLight) * 0.065;
    state.paintDeposit += (paintDepositTarget - state.paintDeposit) * 0.075;
    state.paintSplatter += (paintSplatterTarget - state.paintSplatter) * 0.08;
    state.swirlCenterX += (handMidX - state.swirlCenterX) * 0.012;
    state.swirlCenterY += (handMidY - state.swirlCenterY) * 0.012;
    state.swirlStrength += (swirlStrengthTarget - state.swirlStrength) * 0.042;
    state.yellowHighlight +=
      (yellowHighlightTarget - state.yellowHighlight) * 0.065;
    state.impastoStrength += (impastoTarget - state.impastoStrength) * 0.075;
    state.brushLength += (brushLengthTarget - state.brushLength) * 0.07;
    state.brushCurvature +=
      (brushCurvatureTarget - state.brushCurvature) * 0.065;
    state.brushDensity += (brushDensityTarget - state.brushDensity) * 0.07;
    state.flowStrength += (flowStrengthTarget - state.flowStrength) * 0.065;
    state.vortexRadius += (vortexRadiusTarget - state.vortexRadius) * 0.055;
    state.blueIntensity += (blueIntensityTarget - state.blueIntensity) * 0.06;
    state.strokeContrast +=
      (strokeContrastTarget - state.strokeContrast) * 0.075;
    const angleDifference = Math.atan2(
      Math.sin(paintAngleTarget - state.paintAngle),
      Math.cos(paintAngleTarget - state.paintAngle)
    );
    state.paintAngle += angleDifference * 0.075;
  }

  function updateFilters(frameNumber) {
    if (state.filteredFrame === frameNumber) return 0;
    state.filteredFrame = frameNumber;
    const width = state.filterWidth;
    const height = state.filterHeight;
    if (!width || !height) return 0;
    const startedAt = performance.now();

    const imageData = sourceCtx.getImageData(0, 0, width, height);
    const source = imageData.data;
    const buffers = ensureFilterBuffers(width, height);
    const outputs = buffers.outputs;
    const red = outputs.red.data;
    const blue = outputs.blue.data;
    const green = outputs.green.data;
    const grainFrame = Math.floor(frameNumber / 2);
    const lumaMap = buffers.lumaMap;
    const maskPixels = maskCtx.getImageData(0, 0, width, height).data;
    let subjectMinX = width;
    let subjectMaxX = 0;
    let subjectMinY = height;
    let subjectMaxY = 0;

    for (let pixel = 0; pixel < lumaMap.length; pixel += 1) {
      const sourceIndex = pixel * 4;
      lumaMap[pixel] = clampByte(
        source[sourceIndex] * 0.299 +
        source[sourceIndex + 1] * 0.587 +
        source[sourceIndex + 2] * 0.114
      );
      if (maskPixels[sourceIndex + 3] > 128) {
        const pixelX = pixel % width;
        const pixelY = Math.floor(pixel / width);
        subjectMinX = Math.min(subjectMinX, pixelX);
        subjectMaxX = Math.max(subjectMaxX, pixelX);
        subjectMinY = Math.min(subjectMinY, pixelY);
        subjectMaxY = Math.max(subjectMaxY, pixelY);
      }
    }
    const subjectWidth = Math.max(1, subjectMaxX - subjectMinX);
    const subjectHeight = Math.max(1, subjectMaxY - subjectMinY);
    const faceCenterX = subjectMinX + subjectWidth * 0.5;
    const faceCenterY = subjectMinY + subjectHeight * 0.22;
    const faceRadiusX = subjectWidth * 0.23;
    const faceRadiusY = subjectHeight * 0.2;
    const handRegions = state.handRegions.map((region) => ({
      x: region.x * width / state.renderWidth,
      y: region.y * height / state.renderHeight,
      radius: region.radius * width / state.renderWidth
    }));
    const palette =
      state.paletteMode === 1
        ? {
            shadow0: [2, 7, 29],
            shadow1: [18, 25, 88],
            mid0: [22, 67, 151],
            mid1: [11, 153, 191],
            light: [116, 213, 225],
            warm0: [225, 225, 202],
            warm1: [255, 247, 222]
          }
        : {
            shadow0: [2, 7, 27],
            shadow1: [12, 21, 78],
            mid0: [22, 55, 148],
            mid1: [15, 118, 188],
            light: [46, 176, 196],
            warm0: [231, 170, 36],
            warm1: [255, 239, 177]
          };
    const backgroundBase0 = state.paletteMode === 1 ? [2, 7, 27] : [2, 8, 31];
    const backgroundBase1 = state.paletteMode === 1 ? [16, 52, 113] : [13, 48, 108];
    const backgroundTeal = state.paletteMode === 1 ? [10, 126, 164] : [17, 98, 151];
    const swirlX = state.swirlCenterX * width;
    const swirlY = state.swirlCenterY * height;
    const slowTime = frameNumber * 0.006;
    const reliefMode =
      state.lowPerformance ||
      state.filterUpdateInterval > BASE_FILTER_INTERVAL + 18 ||
      width * height > 90000;
    const useCanvasTexture = !reliefMode && state.canvasTexture;
    let moonCenterX = width * 0.22;
    let moonCenterY = height * 0.28;
    let moonPanelSize = Math.min(width, height) * 0.34;
    const moonHands = state.activeRenderHands || state.smoothedHands;
    if (moonHands?.length === 2 && state.renderWidth && state.renderHeight) {
      const [left, right] = moonHands;
      const blueTopLeft = left[1];
      const blueBottomLeft = left[2];
      const blueBottomRight = right[2];
      const blueTopRight = right[1];
      const moonU = 0.14;
      const moonV = 0.52;
      const topX = lerpValue(blueTopLeft.x, blueTopRight.x, moonU);
      const topY = lerpValue(blueTopLeft.y, blueTopRight.y, moonU);
      const bottomX = lerpValue(blueBottomLeft.x, blueBottomRight.x, moonU);
      const bottomY = lerpValue(blueBottomLeft.y, blueBottomRight.y, moonU);
      moonCenterX = lerpValue(topX, bottomX, moonV) * width / state.renderWidth;
      moonCenterY = lerpValue(topY, bottomY, moonV) * height / state.renderHeight;
      const panelWidth = Math.hypot(
        blueTopRight.x - blueTopLeft.x,
        blueTopRight.y - blueTopLeft.y
      ) * width / state.renderWidth;
      const panelHeight = Math.hypot(
        blueBottomLeft.x - blueTopLeft.x,
        blueBottomLeft.y - blueTopLeft.y
      ) * height / state.renderHeight;
      moonPanelSize = Math.max(28, Math.min(panelWidth * 0.24, panelHeight * 1.35));
    }
    const moonRadius =
      moonPanelSize *
      (0.38 +
        state.yellowHighlight * 0.0285 +
        state.expansionBurst * 0.0209 -
        state.contractionBurst * 0.012);
    const moonGlowRadius = moonRadius * (2.42 + state.flowStrength * 0.42);

    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        const pixelIndex = y * width + x;
        const i = pixelIndex * 4;
        const r = source[i];
        const g = source[i + 1];
        const b = source[i + 2];
        const luma = lumaMap[pixelIndex];
        const grain = (noiseAt(x, y, grainFrame) - 0.5) * 26;
        const personAlpha = maskPixels[i + 3] / 255;
        const featheredPerson = personAlpha * personAlpha * (3 - 2 * personAlpha);
        const nearPerson = smoothstep(0.015, 0.62, personAlpha);
        const normalizedFaceX = (x - faceCenterX) / Math.max(1, faceRadiusX);
        const normalizedFaceY = (y - faceCenterY) / Math.max(1, faceRadiusY);
        const faceShape = normalizedFaceX * normalizedFaceX + normalizedFaceY * normalizedFaceY;
        const isFace = faceShape < 1;
        let handDetail = 0;
        for (const region of handRegions) {
          const regionRadius = Math.max(1, region.radius);
          const regionDx = x - region.x;
          const regionDy = y - region.y;
          const regionDistanceSq = regionDx * regionDx + regionDy * regionDy;
          const regionRadiusSq = regionRadius * regionRadius;
          if (regionDistanceSq < regionRadiusSq) {
            handDetail = Math.max(handDetail, 1 - Math.sqrt(regionDistanceSq) / regionRadius);
          }
        }
        const gradientRadius = 2;
        const gradientLeftX = Math.max(0, x - gradientRadius);
        const gradientRightX = Math.min(width - 1, x + gradientRadius);
        const gradientTopY = Math.max(0, y - gradientRadius);
        const gradientBottomY = Math.min(height - 1, y + gradientRadius);
        const gradientX =
          lumaMap[y * width + gradientRightX] - lumaMap[y * width + gradientLeftX];
        const gradientY =
          lumaMap[gradientBottomY * width + x] - lumaMap[gradientTopY * width + x];
        const contourStrength = Math.min(
          1,
          (Math.abs(gradientX) + Math.abs(gradientY)) / 120
        );

        // Experimental mixed-media portrait: old paper, unstable hand-drawn lines,
        // dry black brush, restrained watercolor, and mild torn-paper collage drift.
        const stableFiber =
          (noiseAt(x, y, 101) - 0.5) * 7 +
          (softNoise(x, y, 5, 102) - 0.5) * 8;
        const creaseA =
          smoothstep(
            0.985,
            1,
            Math.sin(x * 0.019 + y * 0.006 + noiseAt(Math.floor(x / 72), 0, 103) * 1.4) *
              0.5 +
              0.5
          ) * 9;
        const creaseB =
          smoothstep(
            0.988,
            1,
            Math.sin(y * 0.023 - x * 0.004 + noiseAt(0, Math.floor(y / 64), 104) * 1.8) *
              0.5 +
              0.5
          ) * 7;
        let redR = 237 + stableFiber - creaseA * 0.65 - creaseB * 0.38;
        let redG = 227 + stableFiber * 0.55 - creaseA * 0.48 - creaseB * 0.5;
        let redB = 207 + stableFiber * 0.26 - creaseA * 0.22 - creaseB * 0.42;

        const redTone = Math.max(
          0,
          Math.min(1, (luma + (state.paintLight - 0.5) * 18) / 255)
        );
        const motionDragX = Math.cos(state.motionAngle) * state.motionPulse * (2.2 + state.paintSmear * 4);
        const motionDragY = Math.sin(state.motionAngle) * state.motionPulse * (2.2 + state.paintSmear * 4);
        const collageRaw =
          softNoise(x + y * 0.25, y - x * 0.16, 42, 120) * 0.52 +
          (Math.sin(x * 0.031 - y * 0.024 + softNoise(x, y, 96, 121) * 5.4) * 0.5 +
            0.5) *
            0.48;
        const collageStrength =
          nearPerson *
          (isFace ? 0.32 : 1) *
          smoothstep(0.63, 0.82, collageRaw) *
          (0.14 + state.motionPulse * 0.5 + state.expansionBurst * 0.18);
        let collageTone = redTone;
        if (collageStrength > 0.015) {
          const cellX = Math.floor(x / 42);
          const cellY = Math.floor(y / 37);
          const shiftX =
            (noiseAt(cellX, cellY, 122) - 0.5) *
            (2.5 + state.motionPulse * 8 + state.fistAmount * 2);
          const shiftY =
            (noiseAt(cellX, cellY, 123) - 0.5) *
            (1.8 + state.motionPulse * 5 + state.fistAmount * 1.5);
          const collageX = Math.max(
            0,
            Math.min(width - 1, Math.round(x + shiftX - motionDragX * 0.35))
          );
          const collageY = Math.max(
            0,
            Math.min(height - 1, Math.round(y + shiftY - motionDragY * 0.35))
          );
          collageTone =
            collageTone * (1 - collageStrength) +
            (lumaMap[collageY * width + collageX] / 255) * collageStrength;
        }

        const watercolorPresence =
          nearPerson *
          (0.2 + state.openAmount * 0.15 + state.paintSmear * 0.14 + state.motionPulse * 0.05);
        const washPatch =
          softNoise(x - motionDragX, y - motionDragY, 24, 130) * 0.62 +
          softNoise(x, y, 64, 131) * 0.38;
        const washEdge = smoothstep(0.08, 0.88, personAlpha + washPatch * 0.12);
        let washR;
        let washG;
        let washB;
        if (collageTone > 0.68) {
          washR = 238;
          washG = 166;
          washB = 150;
        } else if (collageTone > 0.42) {
          washR = 197;
          washG = 82;
          washB = 78;
        } else {
          washR = 104;
          washG = 123;
          washB = 139;
        }
        let washAlpha = watercolorPresence * washEdge * (0.34 + washPatch * 0.36);
        washAlpha *= 1.08;
        if (personAlpha < 0.05) washAlpha *= 0.18;
        redR += (washR - redR) * washAlpha;
        redG += (washG - redG) * washAlpha;
        redB += (washB - redB) * washAlpha;

        const accentPatch =
          nearPerson *
          smoothstep(
            0.72,
            0.91,
            softNoise(x + y * 0.18, y - x * 0.09, 38, 140)
          ) *
          (0.12 + state.yellowHighlight * 0.08 + state.motionPulse * 0.12);
        if (accentPatch > 0.01) {
          const accentChoice = noiseAt(Math.floor(x / 49), Math.floor(y / 43), 141);
          const accent =
            accentChoice < 0.32
              ? [121, 22, 29]
              : accentChoice < 0.62
                ? [193, 52, 92]
                : accentChoice < 0.9
                  ? [37, 134, 157]
                  : [206, 165, 61];
          redR += (accent[0] - redR) * accentPatch;
          redG += (accent[1] - redG) * accentPatch;
          redB += (accent[2] - redB) * accentPatch;
        }

        const contourAngleForRed = Math.atan2(gradientY, gradientX) + Math.PI / 2;
        const contourCos = Math.cos(contourAngleForRed);
        const contourSin = Math.sin(contourAngleForRed);
        const sketchCoord =
          (x - motionDragX) * contourCos +
          (y - motionDragY) * contourSin +
          (noiseAt(Math.floor(x / 11), Math.floor(y / 9), 150) - 0.5) *
            (4.5 + state.motionPulse * 5);
        const repeatOne = Math.abs(Math.sin((sketchCoord - 2.2) * 0.82));
        const repeatTwo = Math.abs(Math.sin((sketchCoord + 0.35) * 0.82));
        const repeatThree = Math.abs(Math.sin((sketchCoord + 3.1) * 0.82));
        const repeatLine =
          smoothstep(0.07, 0.015, repeatOne) * 0.75 +
          smoothstep(0.06, 0.014, repeatTwo) +
          smoothstep(0.05, 0.012, repeatThree) * 0.48;
        const eyeZone =
          isFace &&
          Math.abs(normalizedFaceY + 0.28) < 0.18 &&
          Math.abs(normalizedFaceX) < 0.95;
        const noseZone =
          isFace &&
          Math.abs(normalizedFaceY - 0.08) < 0.25 &&
          Math.abs(normalizedFaceX) < 0.34;
        const mouthZone =
          isFace &&
          Math.abs(normalizedFaceY - 0.44) < 0.15 &&
          Math.abs(normalizedFaceX) < 0.72;
        const featureDensity = eyeZone || noseZone || mouthZone ? 0.62 : 0;
        const cheekForeheadClothes =
          (isFace &&
            (Math.abs(normalizedFaceY + 0.55) < 0.22 ||
              (normalizedFaceY > -0.02 && Math.abs(normalizedFaceX) > 0.36))) ||
          (nearPerson > 0.22 && y > faceCenterY + faceRadiusY * 0.55);
        const freeArc =
          Math.abs(
            Math.sin(
              x * 0.033 +
                y * 0.019 +
                noiseAt(Math.floor(x / 28), Math.floor(y / 24), 151) * 5.2
            )
          ) < 0.035 + state.brushCurvature * 0.012;
        const crossArc =
          Math.abs(
            Math.sin(
              x * -0.018 +
                y * 0.045 +
                noiseAt(Math.floor(x / 31), Math.floor(y / 23), 152) * 4.3
            )
          ) < 0.025 + state.motionPulse * 0.018;
        const breakMask =
          smoothstep(0.12, 0.5, softNoise(x, y, 7, 153));
        const lineBase =
          (contourStrength * (0.42 + repeatLine * 0.9) +
            featureDensity +
            handDetail * 0.48 +
            (cheekForeheadClothes && (freeArc || crossArc) ? 0.34 : 0)) *
          nearPerson *
          breakMask;
        const edgeOverrun =
          smoothstep(0.01, 0.15, personAlpha) *
          smoothstep(0.55, 0.16, personAlpha) *
          repeatLine *
          (0.16 + state.motionPulse * 0.24);
        const lineAlpha = Math.min(
          0.88,
          lineBase * (0.4 + state.strokeContrast * 0.5 + state.motionPulse * 0.22) + edgeOverrun
        );
        const lineWarmth = noiseAt(Math.floor(x / 19), Math.floor(y / 17), 154);
        const lineR = lineWarmth > 0.84 ? 78 : 18;
        const lineG = lineWarmth > 0.84 ? 28 : 17;
        const lineB = lineWarmth > 0.84 ? 30 : 18;
        redR += (lineR - redR) * lineAlpha;
        redG += (lineG - redG) * lineAlpha;
        redB += (lineB - redB) * lineAlpha;

        const faceProtection =
          isFace && normalizedFaceY > -0.42 && normalizedFaceY < 0.62 ? 0.46 : 1;
        const hairLike = isFace && normalizedFaceY < -0.46;
        const clothingLike = nearPerson > 0.2 && y > faceCenterY + faceRadiusY * 0.75;
        const deepShadow = Math.max(0, (0.5 - collageTone) / 0.5);
        const dryBreak =
          smoothstep(0.2, 0.82, softNoise(x, y, 6, 160)) *
          (Math.abs(Math.sin(x * 0.42 + y * 0.17 + softNoise(x, y, 19, 161) * 4)) >
          0.18
            ? 1
            : 0.34);
        const dryBrush =
          nearPerson *
          dryBreak *
          (deepShadow * (0.36 + state.fistAmount * 0.34 + state.strokeContrast * 0.2) +
            (hairLike || clothingLike ? 0.22 : 0)) *
          faceProtection;
        if (dryBrush > 0.01) {
          const paperHold = 0.08 + softNoise(x, y, 9, 162) * 0.09;
          const blackR = 8 + stableFiber * 0.08 + paperHold * 22;
          const blackG = 8 + stableFiber * 0.06 + paperHold * 18;
          const blackB = 9 + stableFiber * 0.04 + paperHold * 16;
          redR += (blackR - redR) * Math.min(0.86, dryBrush);
          redG += (blackG - redG) * Math.min(0.86, dryBrush);
          redB += (blackB - redB) * Math.min(0.86, dryBrush);
        }

        const tearLine =
          collageStrength > 0.03 &&
          Math.abs(collageRaw - 0.69) < 0.035 + state.motionPulse * 0.02;
        if (tearLine) {
          const tearAlpha = 0.28 + softNoise(x, y, 5, 170) * 0.24;
          redR += (220 - redR) * tearAlpha;
          redG += (210 - redG) * tearAlpha;
          redB += (194 - redB) * tearAlpha;
        }

        const bgLineSeed =
          featheredPerson < 0.04
            ? softNoise(x, y, 82, 180)
            : 0;
        if (bgLineSeed > 0.87) {
          const bgLine =
            Math.abs(
              Math.sin(
                x * 0.021 +
                  y * 0.036 +
                  noiseAt(Math.floor(x / 35), Math.floor(y / 31), 181) * 6
              )
            ) < 0.022;
          if (bgLine) {
            const bgChoice = noiseAt(Math.floor(x / 73), Math.floor(y / 67), 182);
            const bgColor =
              bgChoice < 0.45 ? [31, 29, 27] : bgChoice < 0.73 ? [166, 68, 67] : [53, 132, 147];
            const bgAlpha = 0.12 + softNoise(x, y, 8, 183) * 0.16;
            redR += (bgColor[0] - redR) * bgAlpha;
            redG += (bgColor[1] - redG) * bgAlpha;
            redB += (bgColor[2] - redB) * bgAlpha;
          }
        }

        red[i] = clampByte(redR);
        red[i + 1] = clampByte(redG);
        red[i + 2] = clampByte(redB);
        red[i + 3] = 255;

        // Original blue/yellow post-impressionist field: image contours steer
        // foreground strokes while a gesture-controlled vortex steers the background.
        const detailScale = isFace ? 0.46 : handDetail > 0 ? 0.52 + (1 - handDetail) * 0.14 : 1;
        const swirlDx = x - swirlX;
        const swirlDy = y - swirlY;
        const swirlRadius = Math.sqrt(swirlDx * swirlDx + swirlDy * swirlDy);
        const scaledSwirlRadius =
          swirlRadius / (0.68 + state.vortexRadius * 0.72);
        const moonDx = x - moonCenterX;
        const moonDy = y - moonCenterY;
        const moonDistance = Math.sqrt(moonDx * moonDx + moonDy * moonDy);
        const moonHaloUnit = moonDistance / Math.max(1, moonGlowRadius);
        const moonFieldInfluence =
          featheredPerson < 0.2
            ? smoothstep(1, 0.18, moonHaloUnit) *
              (0.16 + state.flowStrength * 0.16 + state.expansionBurst * 0.05)
            : 0;
        const lifePulse =
          Math.sin(
            x * 0.018 +
              y * 0.013 +
              frameNumber * 0.018 +
              noiseAt(Math.floor(x / 18), Math.floor(y / 18), 2) * 4
          ) *
            0.5 +
          0.5;
        const swirlAngle =
          Math.atan2(swirlDy, swirlDx) +
          Math.PI / 2 +
          Math.sin(
            scaledSwirlRadius * (0.044 + state.brushCurvature * 0.026) -
              slowTime
          ) *
            (0.1 + state.flowStrength * 0.24 + state.expansionBurst * 0.05);

        const contourAngle = Math.atan2(gradientY, gradientX) + Math.PI / 2;
        let fieldCos =
          Math.cos(swirlAngle) * (1 - featheredPerson) +
          Math.cos(contourAngle) * featheredPerson;
        let fieldSin =
          Math.sin(swirlAngle) * (1 - featheredPerson) +
          Math.sin(contourAngle) * featheredPerson;
        const radialAngle =
          Math.atan2(swirlDy, swirlDx) +
          (state.contractionBurst > state.expansionBurst ? Math.PI : 0);
        const burstInfluence =
          (0.16 + (1 - featheredPerson) * 0.84) *
          Math.max(state.expansionBurst, state.contractionBurst) *
          0.34;
        fieldCos =
          fieldCos * (1 - burstInfluence) +
          Math.cos(radialAngle) * burstInfluence;
        fieldSin =
          fieldSin * (1 - burstInfluence) +
          Math.sin(radialAngle) * burstInfluence;
        const motionInfluence = featheredPerson * state.motionPulse * 0.5;
        fieldCos =
          fieldCos * (1 - motionInfluence) +
          Math.cos(state.motionAngle) * motionInfluence;
        fieldSin =
          fieldSin * (1 - motionInfluence) +
          Math.sin(state.motionAngle) * motionInfluence;
        if (moonFieldInfluence > 0) {
          const moonTangentAngle =
            Math.atan2(moonDy, moonDx) +
            Math.PI / 2 +
            Math.sin(moonDistance * 0.035 - slowTime * 0.18) *
              (0.08 + state.brushCurvature * 0.06);
          fieldCos =
            fieldCos * (1 - moonFieldInfluence) +
            Math.cos(moonTangentAngle) * moonFieldInfluence;
          fieldSin =
            fieldSin * (1 - moonFieldInfluence) +
            Math.sin(moonTangentAngle) * moonFieldInfluence;
        }
        const fieldAngle = Math.atan2(fieldSin, fieldCos) + state.paintAngle * 0.12;
        const strokeDirectionX = Math.cos(fieldAngle);
        const strokeDirectionY = Math.sin(fieldAngle);
        const strokeLength =
          (2.6 + state.brushLength * 10.8) * detailScale +
          (lifePulse - 0.5) * 0.55 +
          state.motionPulse * 3.2 * detailScale;
        const sampleDistance = strokeLength * (0.35 + state.paintSmear * 0.25);
        const motionDrag = state.motionPulse * (2.5 + state.paintSmear * 4);
        const strokeSampleX = Math.max(
          0,
          Math.min(
            width - 1,
            Math.round(
              x -
                strokeDirectionX * sampleDistance -
                Math.cos(state.motionAngle) * motionDrag
            )
          )
        );
        const strokeSampleY = Math.max(
          0,
          Math.min(
            height - 1,
            Math.round(
              y -
                strokeDirectionY * sampleDistance -
                Math.sin(state.motionAngle) * motionDrag
            )
          )
        );
        const sampledStrokeLuma = lumaMap[strokeSampleY * width + strokeSampleX];
        const portraitLuma = luma * 0.7 + sampledStrokeLuma * 0.3;
        const portraitTone = Math.max(
          0,
          Math.min(1, (portraitLuma + (state.paintLight - 0.5) * 24) / 255)
        );
        const blueDarkening = state.blueIntensity * 0.12;
        const mappedTone = Math.max(
          0,
          Math.min(1, portraitTone - blueDarkening * (1 - portraitTone))
        );
        let bluePortraitColor;
        if (mappedTone < 0.18) {
          bluePortraitColor = mixColor(
            palette.shadow0,
            palette.shadow1,
            mappedTone / 0.18
          );
        } else if (mappedTone < 0.42) {
          bluePortraitColor = mixColor(
            palette.shadow1,
            palette.mid0,
            (mappedTone - 0.18) / 0.24
          );
        } else if (mappedTone < 0.7) {
          bluePortraitColor = mixColor(
            palette.mid0,
            palette.mid1,
            (mappedTone - 0.42) / 0.28
          );
        } else {
          bluePortraitColor = mixColor(
            palette.mid1,
            palette.light,
            (mappedTone - 0.7) / 0.3
          );
        }

        const alongStroke =
          x * strokeDirectionX + y * strokeDirectionY;
        const acrossStroke =
          -x * strokeDirectionY + y * strokeDirectionX;
        const fixedWarp =
          (noiseAt(Math.floor(x / 11), Math.floor(y / 9), 59) - 0.5) *
          (3.2 + state.brushCurvature * 4.5);
        const strokeSeed = noiseAt(
          Math.floor((acrossStroke + fixedWarp) / (2.4 + detailScale * 1.8)),
          Math.floor((alongStroke - fixedWarp * 0.6) / Math.max(2.5, strokeLength)),
          0
        );
        const strokePhase =
          Math.sin(
            (alongStroke / strokeLength) * Math.PI * 2 +
              strokeSeed * 5.4 +
              scaledSwirlRadius * (0.007 + state.brushCurvature * 0.008) +
              (lifePulse - 0.5) * 0.28
          ) *
            0.5 +
          0.5;
        const localDensity = Math.max(
          0,
          Math.min(
            1,
            state.brushDensity +
              (1 - mappedTone) * 0.2 +
              contourStrength * 0.12 -
              (isFace ? 0.08 : 0)
          )
        );
        const strokeGap = strokePhase < 0.31 - localDensity * 0.22;
        const strokeBody = Math.max(
          0,
          Math.min(1, (strokePhase - (0.22 - localDensity * 0.08)) / 0.58)
        );
        const ridge =
          Math.pow(
            Math.abs(
              Math.sin(
                (acrossStroke + fixedWarp) *
                  (0.5 - state.impastoStrength * 0.1) +
                  strokeSeed * 4.3
              )
            ),
            8
          ) *
          (reliefMode
            ? 0
            : (6 + state.impastoStrength * 20) *
              (0.45 + mappedTone * 0.55) *
              (isFace ? 0.42 : 1));
        const canvasFiber =
          !useCanvasTexture
            ? 0
            : (state.canvasTexture[pixelIndex] / 255 - 0.5) *
              (isFace || handDetail > 0.25 ? 2.2 : 6.5);

        const backgroundWave =
          Math.sin(
            swirlRadius * (0.08 - state.swirlStrength * 0.018) -
              slowTime * 0.72 +
              Math.atan2(swirlDy, swirlDx) * (3.2 + state.swirlStrength * 2.8)
          ) *
            0.5 +
          0.5;
        const backgroundNoise = noiseAt(
          Math.floor(acrossStroke / 5),
          Math.floor(alongStroke / strokeLength),
          4
        );
        let backgroundColor = mixColor(
          backgroundBase0,
          backgroundBase1,
          backgroundWave * (0.48 + state.flowStrength * 0.12) +
            backgroundNoise * 0.16
        );
        backgroundColor = mixColor(
          backgroundColor,
          backgroundTeal,
          Math.max(0, backgroundWave - 0.76) * 1.08
        );
        if (moonFieldInfluence > 0) {
          const moonReflectTexture =
            0.62 +
            softNoise(x + moonCenterX * 0.11, y - moonCenterY * 0.07, 12, 203) *
              0.38;
          const moonReflect =
            Math.min(
              0.16,
              moonFieldInfluence *
                (0.08 + state.yellowHighlight * 0.045) *
                (0.5 + backgroundWave * 0.34) *
                moonReflectTexture
            );
          backgroundColor = mixColor(backgroundColor, [228, 174, 49], moonReflect);
        }

        let paintedColor = bluePortraitColor;
        const centralContraction =
          state.contractionBurst *
          Math.max(
            0,
            1 - swirlRadius / Math.max(1, Math.min(width, height) * 0.3)
          );
        const warmHighlightThreshold =
          0.88 -
          state.yellowHighlight * 0.13 -
          centralContraction * 0.08;
        const warmPortraitStroke =
          featheredPerson > 0.55 &&
          mappedTone > warmHighlightThreshold &&
          strokePhase > 0.58 &&
          !strokeGap;
        if (warmPortraitStroke) {
          const warmAmount = Math.min(
            1,
            (mappedTone - warmHighlightThreshold) /
              Math.max(0.04, 1 - warmHighlightThreshold) *
              0.7 +
              ridge / 90
          );
          paintedColor = mixColor(
            mappedTone > 0.97 ? palette.warm1 : palette.warm0,
            palette.warm1,
            warmAmount
          );
        }

        const orbCellSize = 78;
        const orbCellX = Math.floor(x / orbCellSize);
        const orbCellY = Math.floor(y / orbCellSize);
        const orbSeed = noiseAt(orbCellX, orbCellY, 12);
        const hasOrb = orbSeed > 0.7 && featheredPerson < 0.08;
        let orbPulse = 0;
        let orbCore = false;
        let orbArc = false;
        if (hasOrb) {
          const orbCenterX =
            (orbCellX + 0.2 + noiseAt(orbCellX + 7, orbCellY, 13) * 0.6) *
            orbCellSize;
          const orbCenterY =
            (orbCellY + 0.2 + noiseAt(orbCellX, orbCellY + 9, 14) * 0.6) *
            orbCellSize;
          const orbDx = x - orbCenterX;
          const orbDy = y - orbCenterY;
          const orbDistance = Math.sqrt(orbDx * orbDx + orbDy * orbDy);
          const orbCoreRadius = 2.2 + orbSeed * 2.8;
          const orbRingRadius = 8 + orbSeed * 9;
          orbPulse = Math.sin(slowTime * 0.42 + orbSeed * 9.7) * 0.5 + 0.5;
          orbCore = orbDistance < orbCoreRadius;
          if (!orbCore && Math.abs(orbDistance - orbRingRadius) < 0.75 + orbPulse * 0.35) {
            const orbPolar = Math.atan2(orbDy, orbDx);
            orbArc = Math.sin(orbPolar * (2.2 + orbSeed * 1.8) + slowTime * 0.12) > 0.1;
          }
        }
        const goldenFlow =
          featheredPerson < 0.08 &&
          backgroundWave > 0.86 &&
          backgroundNoise > 0.82 &&
          strokePhase > 0.74;

        if (orbCore || orbArc || goldenFlow) {
          const goldStrength = orbCore
            ? 0.72
            : orbArc
              ? 0.42 + orbPulse * 0.12
              : 0.22 + state.yellowHighlight * 0.12;
          const orbColor = orbCore
            ? palette.warm1
            : orbArc
              ? palette.warm0
              : [210, 156, 42];
          backgroundColor = mixColor(backgroundColor, orbColor, goldStrength);
        }

        let moonVisibility = 0;
        if (featheredPerson < 0.72 && moonDistance < moonGlowRadius) {
          const moonPolar = Math.atan2(moonDy, moonDx);
          const moonUnit = moonDistance / Math.max(1, moonRadius);
          const moonCutDx = moonDx + moonRadius * 0.54;
          const moonCutDy = moonDy - moonRadius * 0.06;
          const moonCutUnit =
            Math.sqrt(moonCutDx * moonCutDx + moonCutDy * moonCutDy) /
            Math.max(1, moonRadius * 1.12);
          const rightMoonMask = smoothstep(
            -0.34,
            0.28,
            moonDx / Math.max(1, moonRadius)
          );
          const crescentMask =
            smoothstep(1.18, 0.84, moonUnit) *
            (1 - smoothstep(0.98, 0.76, moonCutUnit) * 0.94) *
            rightMoonMask;
          const crescentHalo = Math.max(
            crescentMask,
            smoothstep(1.35, 1.02, moonCutUnit) * 0.18 * rightMoonMask
          );
          const moonCore = smoothstep(0.78, 0.06, moonUnit) * crescentMask;
          const moonMiddle = smoothstep(1.12, 0.45, moonUnit) * (1 - moonCore * 0.2) * crescentMask;
          const moonOuter = smoothstep(1.55, 0.86, moonUnit) * (1 - moonCore * 0.55) * crescentMask;
          const moonHalo = smoothstep(2.8, 1.06, moonUnit) * (1 - moonCore * 0.5) * crescentHalo;
          const moonRingA =
            Math.abs(
              Math.sin(
                moonPolar * (8.5 + state.brushCurvature * 2.8) +
                  moonUnit * (13.5 + state.swirlStrength * 4.4) -
                  slowTime * (0.2 + state.flowStrength * 0.05)
              )
            );
          const moonRingB =
            Math.abs(
              Math.sin(
                moonPolar * (5.2 + state.flowStrength * 1.4) -
                  moonUnit * (18 + state.brushLength * 6) +
                  slowTime * 0.16
              )
            );
          const moonBrushBreak =
            0.72 +
            (softNoise(x + moonDx * 0.24, y + moonDy * 0.18, 7, 31) - 0.5) * 0.42;
          const moonArcA =
            smoothstep(0.5, 0.12, moonRingA) *
            moonBrushBreak *
            (0.38 + state.flowStrength * 0.22 + state.expansionBurst * 0.08);
          const moonArcB =
            smoothstep(0.58, 0.18, moonRingB) *
            moonBrushBreak *
            (0.22 + state.brushCurvature * 0.14);
          const moonTexture =
            0.86 +
            (softNoise(x, y, 5, 32) - 0.5) * 0.24 +
            (canvasFiber || 0) * 0.008;
          const moonStroke = Math.min(1, moonArcA + moonArcB * 0.72) * rightMoonMask;
          const moonStrength =
            Math.min(
              0.96,
              (moonCore * (0.72 + state.yellowHighlight * 0.2) +
                moonMiddle * (0.38 + state.yellowHighlight * 0.14) +
                moonOuter * 0.22 +
                moonHalo * (0.16 + state.yellowHighlight * 0.12) +
                moonStroke * 0.34) *
                moonTexture
            );
          let moonColor = mixColor(
            [179, 104, 25],
            [241, 181, 38],
            Math.min(1, moonOuter + moonStroke * 0.35)
          );
          moonColor = mixColor(
            moonColor,
            [255, 219, 69],
            Math.min(1, moonMiddle * 0.75 + moonStroke * 0.28)
          );
          moonColor = mixColor(
            moonColor,
            [255, 248, 202],
            Math.min(1, moonCore * 0.82 + moonArcB * 0.18)
          );
          backgroundColor = mixColor(backgroundColor, moonColor, moonStrength);
          moonVisibility = Math.max(moonVisibility, moonStrength);
        }

        if (strokeGap) {
          paintedColor = mixColor(paintedColor, [5, 18, 54], 0.3);
          backgroundColor = mixColor(backgroundColor, [1, 6, 24], 0.22);
        } else {
          paintedColor = [
            paintedColor[0] * (0.82 + strokeBody * 0.18),
            paintedColor[1] * (0.8 + strokeBody * 0.2),
            paintedColor[2] * (0.78 + strokeBody * 0.22)
          ];
          backgroundColor = [
            backgroundColor[0] * (0.88 + strokeBody * 0.12),
            backgroundColor[1] * (0.86 + strokeBody * 0.14),
            backgroundColor[2] * (0.84 + strokeBody * 0.16)
          ];
        }

        if (featheredPerson < 0.72 && moonDistance < moonGlowRadius) {
          const moonUnit = moonDistance / Math.max(1, moonRadius);
          const finalMoonCutDx = moonDx + moonRadius * 0.54;
          const finalMoonCutDy = moonDy - moonRadius * 0.06;
          const finalMoonCutUnit =
            Math.sqrt(finalMoonCutDx * finalMoonCutDx + finalMoonCutDy * finalMoonCutDy) /
            Math.max(1, moonRadius * 1.12);
          const finalRightMoonMask = smoothstep(
            -0.34,
            0.28,
            moonDx / Math.max(1, moonRadius)
          );
          const finalCrescentMask =
            smoothstep(1.16, 0.82, moonUnit) *
            (1 - smoothstep(0.98, 0.76, finalMoonCutUnit) * 0.94) *
            finalRightMoonMask;
          const finalCrescentHalo = Math.max(
            finalCrescentMask,
            smoothstep(1.38, 1.02, finalMoonCutUnit) * 0.16 * finalRightMoonMask
          );
          const finalMoonCore = smoothstep(0.82, 0.05, moonUnit) * finalCrescentMask;
          const finalMoonBody =
            smoothstep(1.18, 0.35, moonUnit) * (1 - finalMoonCore * 0.22) * finalCrescentMask;
          const finalMoonHalo =
            smoothstep(2.45, 0.9, moonUnit) * (1 - finalMoonCore * 0.55) * finalCrescentHalo;
          const finalMoonPolar = Math.atan2(moonDy, moonDx);
          const finalMoonRing =
            Math.abs(
              Math.sin(
                finalMoonPolar * (9.2 + state.brushCurvature * 2.6) +
                  moonUnit * (15 + state.swirlStrength * 5) -
                  slowTime * 0.18
              )
            );
          const finalMoonStroke =
            smoothstep(0.54, 0.13, finalMoonRing) *
            (0.62 + (softNoise(x, y, 6, 33) - 0.5) * 0.32) *
            finalRightMoonMask;
          const finalMoonStrength = Math.min(
            0.88,
            finalMoonCore * (0.72 + state.yellowHighlight * 0.16) +
              finalMoonBody * 0.34 +
              finalMoonHalo * (0.12 + state.yellowHighlight * 0.08) +
              finalMoonStroke * 0.26
          );
          let finalMoonColor = mixColor([188, 105, 24], [246, 177, 34], finalMoonBody);
          finalMoonColor = mixColor(
            finalMoonColor,
            [255, 221, 62],
            Math.min(1, finalMoonBody * 0.72 + finalMoonStroke * 0.28)
          );
          finalMoonColor = mixColor(
            finalMoonColor,
            [255, 249, 204],
            Math.min(1, finalMoonCore * 0.86)
          );
          backgroundColor = mixColor(backgroundColor, finalMoonColor, finalMoonStrength);
          moonVisibility = Math.max(moonVisibility, finalMoonStrength);
        }

        const contourInk = contourStrength * (17 + state.impastoStrength * 20);
        paintedColor = [
          paintedColor[0] + canvasFiber * 0.12 + ridge * 0.32 - contourInk * 0.22,
          paintedColor[1] + canvasFiber * 0.34 + ridge * 0.54 - contourInk * 0.38,
          paintedColor[2] + canvasFiber * 0.52 + ridge * 0.36 - contourInk * 0.18
        ];
        backgroundColor = [
          backgroundColor[0] + ridge * 0.06 + canvasFiber * 0.05,
          backgroundColor[1] + ridge * 0.17 + canvasFiber * 0.18,
          backgroundColor[2] + ridge * 0.25 + canvasFiber * 0.28
        ];

        const paintBlend = featheredPerson * (1 - moonVisibility * 0.82);
        blue[i] = clampByte(
          backgroundColor[0] + (paintedColor[0] - backgroundColor[0]) * paintBlend
        );
        blue[i + 1] = clampByte(
          backgroundColor[1] + (paintedColor[1] - backgroundColor[1]) * paintBlend
        );
        blue[i + 2] = clampByte(
          backgroundColor[2] + (paintedColor[2] - backgroundColor[2]) * paintBlend
        );
        blue[i + 3] = 255;

        // Clean editorial vector poster: broad quantized shapes with motion-driven
        // palette shifts and restrained blue/teal contour accents.
        const vectorRadius = state.vectorDynamics > 0.62 ? 2 : 3;
        const vectorLeftX = Math.max(0, x - vectorRadius);
        const vectorRightX = Math.min(width - 1, x + vectorRadius);
        const vectorTopY = Math.max(0, y - vectorRadius);
        const vectorBottomY = Math.min(height - 1, y + vectorRadius);
        const vectorLeft = lumaMap[y * width + vectorLeftX];
        const vectorRight = lumaMap[y * width + vectorRightX];
        const vectorTop = lumaMap[vectorTopY * width + x];
        const vectorBottom = lumaMap[vectorBottomY * width + x];
        const broadLuma =
          luma * 0.46 +
          vectorLeft * 0.135 +
          vectorRight * 0.135 +
          vectorTop * 0.135 +
          vectorBottom * 0.135;
        const vectorLuma = clampByte((broadLuma - 128) * 1.18 + 128);
        const vectorEdge = Math.min(
          1,
          (Math.abs(vectorRight - vectorLeft) + Math.abs(vectorBottom - vectorTop)) /
            150
        );

        const cream = [250, 244, 235];
        const pink = mixColor(
          [235, 145, 165],
          [244, 127, 157],
          state.vectorPalette
        );
        const coral = mixColor(
          [255, 101, 119],
          [247, 88, 139],
          state.vectorPalette
        );
        const teal = mixColor(
          [13, 183, 160],
          [11, 196, 178],
          1 - state.vectorPalette
        );
        const blueAccent = mixColor(
          [35, 91, 222],
          [38, 102, 235],
          state.vectorPalette
        );

        const dynamicShift = (state.vectorDynamics - 0.5) * 18;
        const highlightCut = 205 - dynamicShift;
        const lightCut = 157 - dynamicShift * 0.42;
        const midCut = 108 + dynamicShift * 0.25;
        const shadowCut = 63 + dynamicShift * 0.48;
        let vectorColor;

        if (vectorLuma >= highlightCut) {
          vectorColor = cream;
        } else if (vectorLuma >= lightCut) {
          vectorColor = pink;
        } else if (vectorLuma >= midCut) {
          vectorColor = coral;
        } else if (vectorLuma >= shadowCut) {
          const tealPresence = Math.max(
            0,
            Math.min(1, (state.vectorDynamics - 0.28) * 2.1)
          );
          vectorColor = mixColor(blueAccent, teal, tealPresence);
        } else {
          vectorColor = blueAccent;
        }

        const contourThreshold = 0.54 - state.vectorDynamics * 0.22;
        if (vectorEdge > contourThreshold) {
          const contourMix = Math.min(
            1,
            (vectorEdge - contourThreshold) * (2.2 + state.vectorDynamics * 1.8)
          );
          const contourColor =
            (Math.floor(x / 9) + Math.floor(y / 9)) % 3 === 0 ? teal : blueAccent;
          vectorColor = mixColor(vectorColor, contourColor, contourMix);
        }

        green[i] = clampByte(vectorColor[0]);
        green[i + 1] = clampByte(vectorColor[1]);
        green[i + 2] = clampByte(vectorColor[2]);
        green[i + 3] = 255;
      }
    }

    for (const key of Object.keys(filterContexts)) {
      const filterCtx = filterContexts[key];
      filterCtx.save();
      filterCtx.globalCompositeOperation = "source-over";
      filterCtx.clearRect(0, 0, width, height);
      filterCtx.putImageData(outputs[key], 0, 0);
      if (key === "green") {
        filterCtx.globalCompositeOperation = "destination-in";
        filterCtx.drawImage(maskCanvas, 0, 0);
      }
      if (key === "green") {
        filterCtx.globalCompositeOperation = "destination-over";
        filterCtx.fillStyle = "#faf4eb";
        filterCtx.fillRect(0, 0, width, height);
      }
      filterCtx.restore();
    }
    state.lastFilterCost = performance.now() - startedAt;
    return state.lastFilterCost;
  }

  function affineFromTriangles(source, destination) {
    const [s0, s1, s2] = source;
    const [d0, d1, d2] = destination;
    const determinant =
      s0.x * (s1.y - s2.y) +
      s1.x * (s2.y - s0.y) +
      s2.x * (s0.y - s1.y);
    if (Math.abs(determinant) < 0.0001) return null;

    const a =
      (d0.x * (s1.y - s2.y) + d1.x * (s2.y - s0.y) + d2.x * (s0.y - s1.y)) /
      determinant;
    const c =
      (d0.x * (s2.x - s1.x) + d1.x * (s0.x - s2.x) + d2.x * (s1.x - s0.x)) /
      determinant;
    const e =
      (d0.x * (s1.x * s2.y - s2.x * s1.y) +
        d1.x * (s2.x * s0.y - s0.x * s2.y) +
        d2.x * (s0.x * s1.y - s1.x * s0.y)) /
      determinant;
    const b =
      (d0.y * (s1.y - s2.y) + d1.y * (s2.y - s0.y) + d2.y * (s0.y - s1.y)) /
      determinant;
    const d =
      (d0.y * (s2.x - s1.x) + d1.y * (s0.x - s2.x) + d2.y * (s1.x - s0.x)) /
      determinant;
    const f =
      (d0.y * (s1.x * s2.y - s2.x * s1.y) +
        d1.y * (s2.x * s0.y - s0.x * s2.y) +
        d2.y * (s0.x * s1.y - s1.x * s0.y)) /
      determinant;
    return { a, b, c, d, e, f };
  }

  function drawTexturedTriangle(texture, sourceTriangle, destinationTriangle) {
    const transform = affineFromTriangles(sourceTriangle, destinationTriangle);
    if (!transform) return;

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(destinationTriangle[0].x, destinationTriangle[0].y);
    ctx.lineTo(destinationTriangle[1].x, destinationTriangle[1].y);
    ctx.lineTo(destinationTriangle[2].x, destinationTriangle[2].y);
    ctx.closePath();
    ctx.clip();
    ctx.transform(transform.a, transform.b, transform.c, transform.d, transform.e, transform.f);
    ctx.drawImage(texture, 0, 0);
    ctx.restore();
  }

  function drawQuad(texture, points) {
    const sx = state.filterWidth / state.renderWidth;
    const sy = state.filterHeight / state.renderHeight;
    const sourcePoints = points.map((point) => ({ x: point.x * sx, y: point.y * sy }));
    drawTexturedTriangle(
      texture,
      [sourcePoints[0], sourcePoints[1], sourcePoints[2]],
      [points[0], points[1], points[2]]
    );
    drawTexturedTriangle(
      texture,
      [sourcePoints[0], sourcePoints[2], sourcePoints[3]],
      [points[0], points[2], points[3]]
    );

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(points[0].x, points[0].y);
    for (let i = 1; i < points.length; i += 1) ctx.lineTo(points[i].x, points[i].y);
    ctx.closePath();
    ctx.strokeStyle = "rgba(255,255,255,0.18)";
    ctx.lineWidth = Math.max(1, state.renderWidth / 900);
    ctx.stroke();
    ctx.restore();
  }

  function pointInQuad(points, u, v) {
    const leftX = lerpValue(points[0].x, points[1].x, v);
    const leftY = lerpValue(points[0].y, points[1].y, v);
    const rightX = lerpValue(points[3].x, points[2].x, v);
    const rightY = lerpValue(points[3].y, points[2].y, v);
    return {
      x: lerpValue(leftX, rightX, u),
      y: lerpValue(leftY, rightY, u)
    };
  }

  function drawBlueMoonOverlay(points, time) {
    const center = pointInQuad(points, 0.16, 0.54);
    const topWidth = pointDistance(points[0], points[3]);
    const leftHeight = pointDistance(points[0], points[1]);
    const radius = Math.max(
      17,
      Math.min(topWidth * 0.1178, leftHeight * 0.95) *
        (1 + state.yellowHighlight * 0.08 + state.expansionBurst * 0.064)
    );
    const haloRadius =
      radius * (1.85 + state.flowStrength * 0.2 + state.expansionBurst * 0.14);
    const slow = time * 0.000045;
    const breathe =
      1 +
      Math.sin(time * 0.00055 + state.swirlStrength * 1.7) *
        (0.018 + state.flowStrength * 0.008);
    const cutX = center.x - radius * 0.42;
    const cutY = center.y - radius * 0.04;
    const cutRadius = radius * 1.07;

    const traceCrescent = (scale = 1) => {
      ctx.beginPath();
      ctx.arc(center.x, center.y, radius * scale * breathe, 0, Math.PI * 2);
      ctx.arc(cutX, cutY, cutRadius * scale * breathe, 0, Math.PI * 2);
    };

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(points[0].x, points[0].y);
    for (let i = 1; i < points.length; i += 1) ctx.lineTo(points[i].x, points[i].y);
    ctx.closePath();
    ctx.clip();

    ctx.globalCompositeOperation = "screen";
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    for (let ring = 0; ring < 11; ring += 1) {
      const ringRadius = radius * (1.08 + ring * 0.16) * breathe;
      const arcCount = ring < 3 ? 3 : 4;
      const localAlpha =
        (0.2 - ring * 0.012 + state.yellowHighlight * 0.04) *
        (1 - Math.min(0.42, state.contractionBurst * 0.22));
      for (let arc = 0; arc < arcCount; arc += 1) {
        const seed = ring * 1.91 + arc * 2.37;
        const phase = slow * (0.7 + ring * 0.025) + seed;
        const start =
          phase +
          Math.sin(seed + time * 0.00018) * 0.18 +
          state.swirlStrength * 0.07;
        const length =
          0.5 +
          state.brushCurvature * 0.35 +
          state.flowStrength * 0.16 +
          ring * 0.018;
        ctx.beginPath();
        ctx.arc(
          center.x,
          center.y,
          Math.min(haloRadius, ringRadius * (1 + Math.sin(seed + slow) * 0.018)),
          start,
          start + length
        );
        ctx.lineWidth =
          Math.max(1.1, radius * (0.05 - ring * 0.002)) *
          (1 + state.impastoStrength * 0.18);
        ctx.strokeStyle =
          ring < 3
            ? `rgba(255,246,172,${Math.max(0.04, localAlpha + 0.08)})`
            : ring < 7
              ? `rgba(255,213,67,${Math.max(0.03, localAlpha)})`
              : `rgba(237,160,42,${Math.max(0.02, localAlpha * 0.72)})`;
        ctx.stroke();
      }
    }

    ctx.globalCompositeOperation = "lighter";
    ctx.fillStyle = "rgba(241,178,43,0.13)";
    ctx.beginPath();
    ctx.arc(center.x, center.y, radius * 1.06 * breathe, 0, Math.PI * 2);
    ctx.fill();

    traceCrescent(1.08);
    ctx.fillStyle = "rgba(238,154,31,0.38)";
    ctx.fill("evenodd");
    traceCrescent(0.98);
    ctx.fillStyle = "rgba(255,210,49,0.66)";
    ctx.fill("evenodd");
    traceCrescent(0.64);
    ctx.fillStyle = "rgba(255,248,196,0.78)";
    ctx.fill("evenodd");

    ctx.save();
    traceCrescent(1.14);
    ctx.clip("evenodd");
    for (let ring = 0; ring < 9; ring += 1) {
      const ringRadius = radius * (0.22 + ring * 0.105) * breathe;
      const arcCount = ring < 3 ? 5 : 6;
      for (let arc = 0; arc < arcCount; arc += 1) {
        const seed = ring * 0.83 + arc * 1.47;
        const phase = slow * (0.54 + ring * 0.018) + seed;
        const start =
          phase +
          Math.sin(seed * 1.7 + time * 0.00016) *
            (0.16 + state.brushCurvature * 0.035);
        const end =
          start +
          0.42 +
          state.brushCurvature * 0.22 +
          ring * 0.025 +
          Math.sin(seed + slow) * 0.06;
        ctx.beginPath();
        ctx.arc(
          center.x + Math.sin(seed) * radius * 0.025,
          center.y + Math.cos(seed * 1.3) * radius * 0.02,
          ringRadius * (1 + Math.sin(seed + slow * 1.8) * 0.025),
          start,
          end
        );
        ctx.lineWidth =
          Math.max(1.25, radius * (0.072 - ring * 0.003)) *
          (1 + state.impastoStrength * 0.28);
        ctx.strokeStyle =
          ring < 2
            ? "rgba(255,252,211,0.9)"
            : ring < 5
              ? "rgba(255,220,63,0.76)"
              : "rgba(224,126,27,0.58)";
        ctx.stroke();
      }
    }

    for (let core = 0; core < 5; core += 1) {
      const seed = core * 1.29;
      ctx.beginPath();
      ctx.arc(
        center.x + radius * 0.16,
        center.y + radius * 0.06,
        radius * (0.17 + core * 0.06),
        slow * 0.62 + seed,
        slow * 0.62 + seed + 0.72 + state.brushCurvature * 0.18
      );
      ctx.lineWidth = Math.max(1.3, radius * (0.075 - core * 0.006));
      ctx.strokeStyle =
        core < 2 ? "rgba(255,238,104,0.8)" : "rgba(217,104,22,0.62)";
      ctx.stroke();
    }
    ctx.restore();

    ctx.globalCompositeOperation = "screen";
    for (let edge = 0; edge < 10; edge += 1) {
      const seed = edge * 0.91;
      const start = slow * 0.42 + seed + Math.sin(seed + time * 0.00013) * 0.12;
      ctx.beginPath();
      ctx.arc(
        center.x + Math.sin(seed) * radius * 0.035,
        center.y + Math.cos(seed * 1.2) * radius * 0.03,
        radius * (0.93 + Math.sin(seed) * 0.045) * breathe,
        start,
        start + 0.44 + state.brushCurvature * 0.22
      );
      ctx.lineWidth =
        Math.max(1.2, radius * (0.065 + (edge % 3) * 0.01)) *
        (1 + state.impastoStrength * 0.16);
      ctx.strokeStyle =
        edge % 3 === 0
          ? "rgba(255,250,198,0.72)"
          : edge % 3 === 1
            ? "rgba(255,216,55,0.58)"
            : "rgba(221,132,28,0.45)";
      ctx.stroke();
    }

    ctx.globalCompositeOperation = "source-over";
    ctx.lineCap = "round";
    for (let blend = 0; blend < 14; blend += 1) {
      const seed = blend * 0.73;
      const blendRadius = radius * (0.48 + blend * 0.075);
      const start =
        Math.PI * 0.58 +
        Math.sin(seed + time * 0.00012) * 0.12 -
        state.brushCurvature * 0.035;
      const end = start + 0.54 + state.flowStrength * 0.08;
      ctx.beginPath();
      ctx.arc(
        center.x + radius * 0.02,
        center.y + Math.sin(seed * 1.4) * radius * 0.035,
        blendRadius,
        start,
        end
      );
      ctx.lineWidth = Math.max(1.2, radius * (0.06 + (blend % 3) * 0.012));
      ctx.strokeStyle =
        blend % 3 === 0
          ? "rgba(5,16,56,0.42)"
          : blend % 3 === 1
            ? "rgba(11,39,102,0.36)"
            : "rgba(18,70,132,0.26)";
      ctx.stroke();
    }

    ctx.restore();
  }

  function createQuads(hands) {
    const [left, right] = hands;
    return {
      red: [left[0], left[1], right[1], right[0]],
      blue: [left[1], left[2], right[2], right[1]],
      green: [left[2], left[3], right[3], right[2]]
    };
  }

  function demoHands(time) {
    const width = state.renderWidth;
    const height = state.renderHeight;
    const t = time * 0.001;
    const centerY = height * 0.51;
    const leftX = width * (0.23 + Math.sin(t * 0.73) * 0.025);
    const rightX = width * (0.77 + Math.cos(t * 0.66) * 0.025);
    const wave = Math.sin(t * 1.15) * height * 0.035;
    const spread = height * 0.115;
    const left = [
      { x: leftX - width * 0.018, y: centerY - spread * 1.15 + wave },
      { x: leftX + width * 0.004, y: centerY - spread * 0.4 - wave * 0.35 },
      { x: leftX + width * 0.014, y: centerY + spread * 0.35 + wave * 0.25 },
      { x: leftX - width * 0.008, y: centerY + spread * 1.18 - wave * 0.65 }
    ];
    const right = [
      { x: rightX + width * 0.018, y: centerY - spread * 0.92 - wave * 0.4 },
      { x: rightX - width * 0.006, y: centerY - spread * 0.28 + wave * 0.45 },
      { x: rightX - width * 0.017, y: centerY + spread * 0.48 - wave * 0.3 },
      { x: rightX + width * 0.006, y: centerY + spread * 1.02 + wave * 0.55 }
    ];
    return [left, right];
  }

  function drawDemoSource(time) {
    const width = state.renderWidth;
    const height = state.renderHeight;
    const t = time * 0.001;
    const gradient = ctx.createLinearGradient(0, 0, width, height);
    gradient.addColorStop(0, "#141820");
    gradient.addColorStop(0.48, "#30343a");
    gradient.addColorStop(1, "#101318");
    ctx.fillStyle = gradient;
    ctx.fillRect(0, 0, width, height);

    ctx.save();
    ctx.globalAlpha = 0.18;
    ctx.strokeStyle = "#c8d1d7";
    ctx.lineWidth = 1;
    const gap = Math.max(28, width / 32);
    const offset = (t * 10) % gap;
    for (let x = -gap + offset; x < width + gap; x += gap) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x - height * 0.18, height);
      ctx.stroke();
    }
    ctx.restore();

    const personX = width * (0.5 + Math.sin(t * 0.42) * 0.012);
    const personY = height * 0.49;
    ctx.save();
    ctx.fillStyle = "#b7aa97";
    ctx.beginPath();
    ctx.ellipse(personX, personY - height * 0.19, height * 0.105, height * 0.135, 0, 0, Math.PI * 2);
    ctx.fill();
    const bodyGradient = ctx.createLinearGradient(0, personY - height * 0.05, 0, height);
    bodyGradient.addColorStop(0, "#8d8378");
    bodyGradient.addColorStop(1, "#3f4548");
    ctx.fillStyle = bodyGradient;
    ctx.beginPath();
    ctx.moveTo(personX - width * 0.12, height);
    ctx.quadraticCurveTo(personX - width * 0.13, personY + height * 0.01, personX, personY - height * 0.04);
    ctx.quadraticCurveTo(personX + width * 0.13, personY + height * 0.01, personX + width * 0.12, height);
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    sourceCtx.clearRect(0, 0, state.filterWidth, state.filterHeight);
    sourceCtx.drawImage(stage, 0, 0, state.filterWidth, state.filterHeight);

    maskCtx.save();
    maskCtx.clearRect(0, 0, state.filterWidth, state.filterHeight);
    const mx = personX * state.filterWidth / width;
    const my = personY * state.filterHeight / height;
    const maskGradient = maskCtx.createRadialGradient(
      mx,
      my,
      state.filterHeight * 0.05,
      mx,
      my,
      state.filterHeight * 0.62
    );
    maskGradient.addColorStop(0, "rgba(255,255,255,1)");
    maskGradient.addColorStop(0.72, "rgba(255,255,255,0.98)");
    maskGradient.addColorStop(0.93, "rgba(255,255,255,0.65)");
    maskGradient.addColorStop(1, "rgba(255,255,255,0)");
    maskCtx.fillStyle = maskGradient;
    maskCtx.beginPath();
    maskCtx.ellipse(
      mx,
      my + state.filterHeight * 0.12,
      state.filterWidth * 0.19,
      state.filterHeight * 0.62,
      0,
      0,
      Math.PI * 2
    );
    maskCtx.fill();
    maskCtx.restore();
  }

  function prepareCameraSource() {
    ctx.fillStyle = "#080a0d";
    ctx.fillRect(0, 0, state.renderWidth, state.renderHeight);
    drawMirroredCover(ctx, video, state.renderWidth, state.renderHeight);
    sourceCtx.clearRect(0, 0, state.filterWidth, state.filterHeight);
    drawMirroredCover(sourceCtx, video, state.filterWidth, state.filterHeight);
  }

  function render(time) {
    resizeCanvases();
    let hands = null;

    if (state.mode === "camera" && video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
      prepareCameraSource();
      hands = state.smoothedHands;
    } else if (state.mode === "demo") {
      drawDemoSource(time);
      hands = demoHands(time);
    } else {
      ctx.fillStyle = "#080a0d";
      ctx.fillRect(0, 0, state.renderWidth, state.renderHeight);
      const glow = ctx.createRadialGradient(
        state.renderWidth / 2,
        state.renderHeight / 2,
        0,
        state.renderWidth / 2,
        state.renderHeight / 2,
        Math.max(state.renderWidth, state.renderHeight) * 0.55
      );
      glow.addColorStop(0, "rgba(45,52,61,0.7)");
      glow.addColorStop(1, "rgba(6,8,10,0)");
      ctx.fillStyle = glow;
      ctx.fillRect(0, 0, state.renderWidth, state.renderHeight);
    }

    if (hands?.length === 2) {
      state.activeRenderHands = hands;
      updateGestureStyle(hands);
      if (
        state.filteredFrame < 0 ||
        time - state.lastFilterUpdateAt >= state.filterUpdateInterval
      ) {
        const filterFrame = Math.floor(time / 84);
        const filterCost = updateFilters(filterFrame);
        if (filterCost > 0) {
          state.lastFilterUpdateAt = time;
          if (filterCost > 30) {
            state.filterUpdateInterval = Math.min(175, state.filterUpdateInterval + 12);
          } else {
            state.filterUpdateInterval +=
              (BASE_FILTER_INTERVAL - state.filterUpdateInterval) * 0.045;
          }
        }
      }
      const quads = createQuads(hands);
      drawQuad(filterCanvases.red, quads.red);
      drawQuad(filterCanvases.blue, quads.blue);
      drawBlueMoonOverlay(quads.blue, time);
      drawQuad(filterCanvases.green, quads.green);
    } else {
      state.activeRenderHands = null;
    }

    requestAnimationFrame(render);
  }

  function startDemo() {
    stopCurrentMode();
    state.mode = "demo";
    app.classList.add("is-running");
    setStatus("演示模式：三块滤镜使用自动手势轨迹", "normal", 2200);
  }

  function resetApp() {
    stopCurrentMode();
    state.mode = "idle";
    state.filteredFrame = -1;
    setStatus("已重置");
  }

  startButton.addEventListener("click", startCamera);
  demoButton.addEventListener("click", startDemo);
  resetButton.addEventListener("click", resetApp);
  window.addEventListener("resize", resizeCanvases, { passive: true });
  window.addEventListener("beforeunload", stopStream);

  if (location.protocol === "file:") {
    setStatus("请双击“启动AR.bat”，通过 localhost 打开页面", "error");
  }

  resizeCanvases();
  requestAnimationFrame(render);
})();
