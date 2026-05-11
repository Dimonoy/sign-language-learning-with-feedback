const lessons = JSON.parse(document.getElementById("lesson-data").textContent);
const matchThreshold = JSON.parse(document.getElementById("match-threshold").textContent);

const progressLabel = document.getElementById("progress-label");
const lessonWord = document.getElementById("lesson-word");
const lessonDescription = document.getElementById("lesson-description");
const predictionFeedback = document.getElementById("prediction-feedback");
const previousButton = document.getElementById("previous-btn");
const skipButton = document.getElementById("skip-btn");
const userCamera = document.getElementById("user-camera");
const referenceVideo = document.getElementById("reference-video");
const languageButtons = Array.from(document.querySelectorAll(".lang-btn"));

const LANGUAGE_STORAGE_KEY = "asl-language";
const LANGUAGE_ORDER = ["en", "kr", "japanese"];

let currentIndex = 0;
let unlockedForNext = false;
let socket = null;
let streamIntervalId = null;
let isOnline = false;
let activeLanguage = "en";
let catalog = {};

const canvas = document.createElement("canvas");
const context = canvas.getContext("2d");

function interpolate(template, values) {
  return template.replace(/\{(\w+)\}/g, (_, key) => {
    const value = values[key];
    return value === undefined || value === null ? "" : String(value);
  });
}

function t(key, values = {}) {
  const selected = catalog[activeLanguage] || {};
  const fallback = catalog.en || {};
  const text = selected[key] ?? fallback[key] ?? key;
  if (typeof text !== "string") {
    return key;
  }
  return interpolate(text, values);
}

function resolveLessonContent(lesson) {
  const selected = catalog[activeLanguage] || {};
  const localizedLessons = selected.lessons || {};
  const localized = localizedLessons[String(lesson.id)] || {};
  return {
    word: localized.word || lesson.word,
    description: localized.description || lesson.description,
  };
}

function getValidLanguage(languageCode) {
  if (LANGUAGE_ORDER.includes(languageCode)) {
    return languageCode;
  }
  return "en";
}

function updateLanguageButtons() {
  for (const button of languageButtons) {
    button.classList.toggle("active", button.dataset.lang === activeLanguage);
  }
}

function setLanguage(languageCode) {
  activeLanguage = getValidLanguage(languageCode);
  localStorage.setItem(LANGUAGE_STORAGE_KEY, activeLanguage);
  document.documentElement.lang =
    activeLanguage === "kr" ? "ko" : activeLanguage === "japanese" ? "ja" : "en";
  updateLanguageButtons();
  updateStaticText();
  renderLesson();
}

function updateStaticText() {
  referenceVideo.setAttribute("aria-label", t("reference_video_aria"));
  previousButton.textContent = t("previous");
  updateActionLabel();
}

function getCurrentLesson() {
  return lessons[currentIndex];
}

function updateActionLabel() {
  skipButton.textContent = unlockedForNext ? t("next") : t("skip");
}

function renderLesson() {
  const lesson = getCurrentLesson();
  const localizedLesson = resolveLessonContent(lesson);
  lessonWord.textContent = localizedLesson.word;
  lessonDescription.textContent = localizedLesson.description;
  progressLabel.textContent = t("step_of", {
    current: currentIndex + 1,
    total: lessons.length,
  });
  previousButton.disabled = currentIndex === 0;
  unlockedForNext = false;
  updateActionLabel();
  predictionFeedback.textContent = t("keep_signing");
  sendTargetToSocket();
}

function goToStep(nextIndex) {
  if (nextIndex < 0 || nextIndex >= lessons.length) {
    renderLesson();
    return;
  }
  currentIndex = nextIndex;
  renderLesson();
}

function sendTargetToSocket() {
  if (!socket || socket.readyState !== WebSocket.OPEN) {
    return;
  }
  const lesson = getCurrentLesson();
  socket.send(JSON.stringify({ type: "set_target", target: lesson.word }));
}

function formatPerformance(performance) {
  if (!performance) {
    return "";
  }
  const throughput = Number(performance.throughput_fps);
  const inferenceMs = Number(performance.inference_ms);
  if (!Number.isFinite(throughput) || !Number.isFinite(inferenceMs)) {
    return "";
  }
  return t("performance", {
    throughput: throughput.toFixed(2),
    ms: inferenceMs.toFixed(1),
  });
}

function initSocket() {
  const wsProtocol = window.location.protocol === "https:" ? "wss" : "ws";
  socket = new WebSocket(`${wsProtocol}://${window.location.host}/ws/infer/`);

  socket.addEventListener("open", () => {
    isOnline = true;
    sendTargetToSocket();
  });

  socket.addEventListener("close", () => {
    isOnline = false;
  });

  socket.addEventListener("message", (event) => {
    let payload;
    try {
      payload = JSON.parse(event.data);
    } catch (error) {
      predictionFeedback.textContent = t("malformed_payload");
      return;
    }

    if (payload.type === "error") {
      predictionFeedback.textContent = payload.message;
      return;
    }

    if (payload.type !== "prediction") {
      return;
    }

    const lesson = getCurrentLesson();
    const isMatch =
      payload.top_label === lesson.word &&
      payload.top_confidence >= matchThreshold;

    unlockedForNext = isMatch;
    updateActionLabel();
    const perfText = formatPerformance(payload.performance);
    const localizedLesson = resolveLessonContent(lesson);

    if (isMatch) {
      predictionFeedback.textContent = t("great_detected", {
        label: payload.top_label,
        confidence: (payload.top_confidence * 100).toFixed(1),
      });
      if (perfText) {
        predictionFeedback.textContent += ` ${perfText}`;
      }
      return;
    }

    predictionFeedback.textContent = t("detected_keep_trying", {
      label: payload.top_label,
      confidence: (payload.top_confidence * 100).toFixed(1),
      target: localizedLesson.word,
    });
    if (perfText) {
      predictionFeedback.textContent += ` ${perfText}`;
    }
  });
}

async function startCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 360 },
      audio: false,
    });
    userCamera.srcObject = stream;
  } catch (error) {
    predictionFeedback.textContent = t("camera_access_failed");
    return;
  }

  userCamera.addEventListener("loadedmetadata", () => {
    if (streamIntervalId) {
      clearInterval(streamIntervalId);
    }

    streamIntervalId = window.setInterval(() => {
      if (!socket || socket.readyState !== WebSocket.OPEN) {
        return;
      }

      if (userCamera.videoWidth === 0 || userCamera.videoHeight === 0) {
        return;
      }

      canvas.width = userCamera.videoWidth;
      canvas.height = userCamera.videoHeight;
      context.drawImage(userCamera, 0, 0, canvas.width, canvas.height);
      canvas.toBlob(
        (blob) => {
          if (blob && socket.readyState === WebSocket.OPEN) {
            socket.send(blob);
          }
        },
        "image/jpeg",
        0.75
      );
    }, 250);
  });
}

previousButton.addEventListener("click", () => {
  skipButton.disabled = false;
  goToStep(currentIndex - 1);
});

skipButton.addEventListener("click", () => {
  const isLastLesson = currentIndex + 1 >= lessons.length - 1;
  if (isLastLesson) {
    skipButton.disabled = true;
  }
  goToStep(currentIndex + 1);
});

for (const button of languageButtons) {
  button.addEventListener("click", () => {
    setLanguage(button.dataset.lang || "en");
  });
}

async function loadTranslations() {
  const response = await fetch("/static/learning/i18n.json");
  if (!response.ok) {
    throw new Error(`Failed to load i18n catalog: ${response.status}`);
  }
  const data = await response.json();
  if (!data.en) {
    throw new Error("i18n catalog must contain an English locale.");
  }
  return data;
}

async function bootstrap() {
  try {
    catalog = await loadTranslations();
  } catch (error) {
    predictionFeedback.textContent = "Failed to load localization resources.";
    return;
  }

  const savedLanguage = localStorage.getItem(LANGUAGE_STORAGE_KEY);
  setLanguage(savedLanguage || "en");
  isOnline = false;
  initSocket();
  startCamera();
}

bootstrap();
