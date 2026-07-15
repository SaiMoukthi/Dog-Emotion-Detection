const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const previewWrap = document.getElementById("previewWrap");
const previewImg = document.getElementById("previewImg");
const clearBtn = document.getElementById("clearBtn");
const analyzeBtn = document.getElementById("analyzeBtn");
const loading = document.getElementById("loading");
const errorBox = document.getElementById("errorBox");
const resultSection = document.getElementById("resultSection");
const resultEmoji = document.getElementById("resultEmoji");
const resultMood = document.getElementById("resultMood");
const resultConfidence = document.getElementById("resultConfidence");
const meter = document.getElementById("meter");

const MOOD_ORDER = ["happy", "relaxed", "sad", "angry"];

let selectedFile = null;

function showError(message) {
  errorBox.textContent = message;
  errorBox.classList.remove("hidden");
}

function clearError() {
  errorBox.classList.add("hidden");
  errorBox.textContent = "";
}

function resetResult() {
  resultSection.classList.add("hidden");
  meter.innerHTML = "";
}

function handleFile(file) {
  if (!file) return;
  clearError();
  resetResult();
  selectedFile = file;

  const reader = new FileReader();
  reader.onload = (e) => {
    previewImg.src = e.target.result;
    dropzone.classList.add("hidden");
    previewWrap.classList.remove("hidden");
    analyzeBtn.classList.remove("hidden");
  };
  reader.readAsDataURL(file);
}

dropzone.addEventListener("click", () => fileInput.click());

fileInput.addEventListener("change", (e) => {
  if (e.target.files && e.target.files[0]) {
    handleFile(e.target.files[0]);
  }
});

["dragenter", "dragover"].forEach((evt) => {
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.add("drag-over");
  });
});

["dragleave", "drop"].forEach((evt) => {
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.remove("drag-over");
  });
});

dropzone.addEventListener("drop", (e) => {
  const file = e.dataTransfer.files && e.dataTransfer.files[0];
  if (file) handleFile(file);
});

clearBtn.addEventListener("click", () => {
  selectedFile = null;
  fileInput.value = "";
  previewWrap.classList.add("hidden");
  analyzeBtn.classList.add("hidden");
  dropzone.classList.remove("hidden");
  resetResult();
  clearError();
});

analyzeBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  clearError();
  resetResult();
  loading.classList.remove("hidden");
  analyzeBtn.disabled = true;

  const formData = new FormData();
  formData.append("image", selectedFile);

  try {
    const response = await fetch("/predict", {
      method: "POST",
      body: formData,
    });
    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error || "Something went wrong reading that photo.");
    }

    renderResult(data);
  } catch (err) {
    showError(err.message || "Couldn't reach the server. Is the Flask app running?");
  } finally {
    loading.classList.add("hidden");
    analyzeBtn.disabled = false;
  }
});

function renderResult(data) {
  const { predicted_emotion, confidence, probabilities, emoji } = data;

  resultEmoji.textContent = emoji || "🐶";
  resultMood.textContent = predicted_emotion;
  resultConfidence.textContent = `${Math.round(confidence * 100)}%`;

  meter.innerHTML = "";
  MOOD_ORDER.forEach((mood) => {
    const value = probabilities[mood] !== undefined ? probabilities[mood] : 0;
    const pct = Math.round(value * 100);

    const row = document.createElement("div");
    row.className = "meter-row";
    row.dataset.mood = mood;
    if (mood === predicted_emotion) row.classList.add("is-winner");

    row.innerHTML = `
      <span class="meter-name">${mood}</span>
      <span class="meter-track"><span class="meter-fill"></span></span>
      <span class="meter-value">${pct}%</span>
    `;
    meter.appendChild(row);
  });

  resultSection.classList.remove("hidden");

  // animate bars in after layout
  requestAnimationFrame(() => {
    meter.querySelectorAll(".meter-row").forEach((row) => {
      const mood = row.dataset.mood;
      const value = probabilities[mood] !== undefined ? probabilities[mood] : 0;
      row.querySelector(".meter-fill").style.width = `${value * 100}%`;
    });
  });

  resultSection.scrollIntoView({ behavior: "smooth", block: "nearest" });
}
