const API_BASE = "http://127.0.0.1:8000";
const USE_API = true;

let authCredentials = null;
let climateChart;

const fallback = {
  stacks: [
    { id: "A12", location: "Штабель 1", temp: 62, risk3d: true, probability: 0.82 },
    { id: "B14", location: "Штабель 2", temp: 58, risk3d: true, probability: 0.74 },
    { id: "C07", location: "Штабель 3", temp: 46, risk3d: false, probability: 0.32 },
    { id: "D03", location: "Штабель 4", temp: 39, risk3d: false, probability: 0.28 },
    { id: "E22", location: "Штабель 5", temp: 65, risk3d: true, probability: 0.88 },
    { id: "F11", location: "Штабель 6", temp: 42, risk3d: false, probability: 0.35 },
  ],
  climate: {
    A12: [
      { date: "2025-10-28", temp: 44, humidity: 64, wind: 4 },
      { date: "2025-11-02", temp: 47, humidity: 62, wind: 6 },
      { date: "2025-11-08", temp: 53, humidity: 58, wind: 10 },
      { date: "2025-11-14", temp: 59, humidity: 55, wind: 9 },
      { date: "2025-11-20", temp: 63, humidity: 49, wind: 7 },
      { date: "2025-11-22", temp: 65, humidity: 48, wind: 11 },
    ],
  },
  fires: [
    { id: 1, stack_id: "E22", start_date: "2025-11-23", end_date: "2025-11-25", report_date: "2025-11-24", weight_t: 150.5, grade: "A1", storage_id: "Площадка-4" },
    { id: 2, stack_id: "A12", start_date: "2025-11-20", end_date: "2025-11-22", report_date: "2025-11-21", weight_t: 200.0, grade: "A1", storage_id: "Площадка-1" },
    { id: 3, stack_id: "B14", start_date: "2025-11-15", end_date: "2025-11-17", report_date: "2025-11-16", weight_t: 180.3, grade: "A1", storage_id: "Площадка-2" },
  ],
  uploads: [
    { date: "2025-11-22 13:40", file: "temperature.csv", status: "Загружено", rows: 2410, message: "Проверка завершена" },
    { date: "2025-11-22 13:37", file: "supplies.csv", status: "Загружено", rows: 180, message: "Обновлено 3 показателя" },
    { date: "2025-11-21 18:12", file: "fires.csv", status: "Ошибка", rows: 0, message: "Нет колонки stack_id" },
  ],
};

const state = {
  stacks: [],
  climate: {},
  fires: [],
  uploads: [],
  selectedStack: null,
  airTempThreshold: 50.0,
};

let loginScreen,
  mainApp,
  loginForm,
  loginError,
  navButtons,
  views,
  stackTable,
  searchStack,
  historyTable,
  uploadArea,
  fileInput,
  uploadFeedback,
  chooseFile,
  riskCount,
  safeCount,
  syncTime,
  autoValidate,
  airTempThresholdEl,
  stackDetailsTitle,
  stackDetailsSubtitle,
  stackDetailsContent,
  stackChartContainer,
  stackChartCanvas,
  stackNote,
  firesTable,
  fireStartDate,
  fireEndDate,
  filterFiresBtn;

function getAuthHeaders() {
  if (!authCredentials) return {};
  const credentials = btoa(`${authCredentials.username}:${authCredentials.password}`);
  return { Authorization: `Basic ${credentials}` };
}

async function safeFetch(path, options = {}) {
  if (!USE_API) return null;

  try {
    const headers = {
      ...getAuthHeaders(),
      ...(options.headers || {}),
    };

    const url = `${API_BASE}${path}`;
    const fetchOptions = {
      ...options,
      headers: {
        "Content-Type": "application/json",
        ...headers,
      },
    };

    const res = await fetch(url, fetchOptions);

    if (res.status === 401) {
      console.warn("Unauthorized for", path);
      return null;
    }

    if (!res.ok) {
      const errorText = await res.text().catch(() => "Unknown error");
      throw new Error(`${res.status}: ${errorText}`);
    }

    const contentType = res.headers.get("content-type");
    if (contentType && contentType.includes("application/json")) {
      return await res.json();
    }
    return await res.text();
  } catch (e) {
    console.error(`API error ${path}:`, e);
    return null;
  }
}

function showLogin() {
  if (loginScreen) loginScreen.style.display = "grid";
  if (mainApp) mainApp.style.display = "none";
  authCredentials = null;
}

function showApp() {
  if (loginScreen) loginScreen.style.display = "none";
  if (mainApp) mainApp.style.display = "block";
  window.scrollTo(0, 0);
}

document.addEventListener("DOMContentLoaded", () => {
  loginScreen = document.getElementById("login-screen");
  mainApp = document.getElementById("main-app");
  loginForm = document.getElementById("login-form");
  loginError = document.getElementById("login-error");
  navButtons = document.querySelectorAll(".nav button");
  views = document.querySelectorAll(".view");
  stackTable = document.querySelector("#stack-table tbody");
  searchStack = document.getElementById("search-stack");
  historyTable = document.querySelector("#history-table tbody");
  uploadArea = document.getElementById("upload-area");
  fileInput = document.getElementById("file-input");
  uploadFeedback = document.getElementById("upload-feedback");
  chooseFile = document.getElementById("choose-file");
  riskCount = document.getElementById("risk-count");
  safeCount = document.getElementById("safe-count");
  syncTime = document.getElementById("sync-time");
  autoValidate = document.getElementById("auto-validate");
  airTempThresholdEl = document.getElementById("air-temp-threshold");
  stackDetailsTitle = document.getElementById("stack-details-title");
  stackDetailsSubtitle = document.getElementById("stack-details-subtitle");
  stackDetailsContent = document.getElementById("stack-details-content");
  stackChartContainer = document.getElementById("stack-chart-container");
  stackChartCanvas = document.getElementById("stack-climate-chart");
  stackNote = document.getElementById("stack-note");
  firesTable = document.querySelector("#fires-table tbody");
  fireStartDate = document.getElementById("fire-start-date");
  fireEndDate = document.getElementById("fire-end-date");
  filterFiresBtn = document.getElementById("filter-fires");

  if (loginForm) {
    loginForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const usernameInput = document.getElementById("login-username");
      const passwordInput = document.getElementById("login-password");
      const username = usernameInput.value.trim();
      const password = passwordInput.value.trim();

      if (!username || !password) {
        loginError.textContent = "Введите логин и пароль.";
        loginError.style.display = "block";
        return;
      }

      loginError.textContent = "Проверяем доступ...";
      loginError.style.color = "#7bdcb5";
      loginError.style.display = "block";

      authCredentials = { username, password };

      const test = await safeFetch("/stacks");
      if (test !== null && Array.isArray(test)) {
        localStorage.setItem("auth", JSON.stringify(authCredentials));
        showApp();
        loginError.style.display = "none";
        const userNameEl = document.getElementById("user-name");
        if (userNameEl) userNameEl.textContent = username;
        await init();
      } else {
        authCredentials = null;
        loginError.textContent = "Неверный логин или пароль. Проверьте консоль для деталей.";
        loginError.style.color = "#f25f5c";
        loginError.style.display = "block";
      }
    });
  }

  fetch(`${API_BASE}/health`).catch(() => {
    if (loginError) {
      loginError.textContent = `Нет соединения с ${API_BASE}. Проверьте, запущен ли backend.`;
      loginError.style.display = "block";
    }
  });

  if (localStorage.getItem("auth")) {
    try {
      authCredentials = JSON.parse(localStorage.getItem("auth"));
      safeFetch("/stacks").then((result) => {
        if (result !== null && Array.isArray(result)) {
          showApp();
          init();
        } else {
          showLogin();
        }
      });
    } catch {
      showLogin();
    }
  } else {
    showLogin();
  }
});

function formatDate(date) {
  return date.toISOString().split("T")[0];
}

function formatDateRu(dateStr) {
  if (!dateStr) return "—";
  const date = new Date(dateStr);
  return new Intl.DateTimeFormat("ru-RU", { day: "numeric", month: "short", year: "numeric" }).format(date);
}

function renderStacks(filter = "") {
  if (!stackTable) return;

  const filtered = state.stacks.filter(
    (s) =>
      s.id.toLowerCase().includes(filter.toLowerCase()) ||
      (s.location && s.location.toLowerCase().includes(filter.toLowerCase())),
  );

  filtered.sort((a, b) => a.id.localeCompare(b.id));

  stackTable.innerHTML = filtered
    .map((s, index) => {
      const stackNumber = index + 1;
      const riskText = s.risk3d ? "Возможное возгорание в ближайшие 3 дня" : "В ближайшие 3 дня возгораний нет";
      const tempText = typeof s.temp === "number" ? `${s.temp}°C` : "—";
      return `
      <tr class="stack-row" data-stack-id="${s.id}" style="cursor: pointer;">
        <td><strong>Штабель ${stackNumber}</strong><br><span style="color: #7b8a9a; font-size: 12px;">${s.id}</span></td>
        <td>${s.location || "—"}</td>
        <td>${tempText}</td>
        <td>${riskText}</td>
        <td><span class="chip ${s.risk3d ? "risk" : "ok"}">${s.risk3d ? "Риск" : "OK"}</span></td>
      </tr>
    `;
    })
    .join("");

  document.querySelectorAll(".stack-row").forEach((row) => {
    row.addEventListener("click", () => selectStack(row.dataset.stackId));
  });
}

function selectStack(stackId) {
  const stack = state.stacks.find((s) => s.id === stackId);
  if (!stack) return;

  state.selectedStack = stack;

  const sortedStacks = [...state.stacks].sort((a, b) => a.id.localeCompare(b.id));
  const stackIndex = sortedStacks.findIndex((s) => s.id === stackId);
  if (stackDetailsTitle) stackDetailsTitle.textContent = `Штабель ${stackIndex + 1} (${stack.id})`;
  if (stackDetailsSubtitle)
    stackDetailsSubtitle.textContent = `${stack.location || "—"} · Температура: ${
      typeof stack.temp === "number" ? `${stack.temp}°C` : "—"
    }`;

  const riskText = stack.risk3d ? "Возможное возгорание в ближайшие 3 дня" : "В ближайшие 3 дня возгораний нет";
  const probability = typeof stack.probability === "number" ? `${(stack.probability * 100).toFixed(0)}%` : "—";
  const tempText = typeof stack.temp === "number" ? `${stack.temp}°C` : "—";

  if (stackDetailsContent) {
    stackDetailsContent.classList.remove("muted");
    stackDetailsContent.innerHTML = `
      <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px;">
        <div class="badge-soft">Площадка: <strong>${stack.location || "—"}</strong></div>
        <div class="badge-soft">Температура: <strong>${tempText}</strong></div>
        <div class="badge-soft">Риск 3 суток: <strong>${riskText}</strong></div>
        <div class="badge-soft">Вероятность: <strong>${probability}</strong></div>
      </div>
    `;
  }

  loadClimate(stackId);
}

function renderFires() {
  if (!firesTable) return;
  firesTable.innerHTML = state.fires
    .map(
      (f) => `
      <tr>
        <td>${formatDateRu(f.start_date)}</td>
        <td>${formatDateRu(f.end_date)}</td>
        <td>${f.stack_id}</td>
        <td>${f.storage_id || "—"}</td>
        <td>${typeof f.weight_t === "number" ? f.weight_t.toFixed(1) : "—"}</td>
        <td>${f.grade || "—"}</td>
      </tr>
    `,
    )
    .join("");
}

function renderCards() {
  const risky = state.stacks.filter((s) => s.risk3d).length;
  const safe = Math.max(state.stacks.length - risky, 0);
  if (riskCount) riskCount.textContent = risky.toString();
  if (safeCount) safeCount.textContent = safe.toString();
  if (syncTime) syncTime.textContent = new Date().toLocaleString("ru-RU");
  if (airTempThresholdEl) airTempThresholdEl.textContent = state.airTempThreshold.toFixed(1);
}

function buildClimateChart(stackId) {
  const data = state.climate[stackId] || [];
  if (!stackChartCanvas || !stackChartContainer) return;

  const labels = data.map((d) => d.date);
  const temps = data.map((d) => d.temp);
  const humidity = data.map((d) => d.humidity);
  const wind = data.map((d) => d.wind);

  if (climateChart) climateChart.destroy();

  if (data.length > 0) {
    stackChartContainer.style.display = "block";
    if (stackNote) stackNote.style.display = "block";

    climateChart = new Chart(stackChartCanvas, {
      type: "line",
      data: {
        labels,
        datasets: [
          { label: "Температура, °C", data: temps, borderColor: "#f4a259", backgroundColor: "rgba(244,162,89,0.2)", tension: 0.3 },
          { label: "Влажность, %", data: humidity, borderColor: "#7bdcb5", backgroundColor: "rgba(123,220,181,0.2)", tension: 0.3, yAxisID: "y1" },
          { label: "Ветер, м/с", data: wind, borderColor: "#4ac0e0", backgroundColor: "rgba(74,192,224,0.2)", tension: 0.3, yAxisID: "y2" },
        ],
      },
      options: {
        plugins: { legend: { labels: { color: "#e6eef2" } } },
        scales: {
          x: { ticks: { color: "#e6eef2" }, grid: { color: "rgba(255,255,255,0.05)" } },
          y: { ticks: { color: "#e6eef2" }, grid: { color: "rgba(255,255,255,0.05)" } },
          y1: { position: "right", ticks: { color: "#7bdcb5" }, grid: { display: false } },
          y2: { position: "right", display: false },
        },
      },
    });

    const last = data[data.length - 1];
    if (stackNote) {
      stackNote.textContent = last
        ? `Последняя точка: ${last.temp}°C, влажность ${last.humidity}%, ветер до ${Math.max(...wind)} м/с`
        : "Нет данных";
    }
  } else {
    stackChartContainer.style.display = "none";
    if (stackNote) stackNote.style.display = "none";
  }
}

function wireEvents() {
  navButtons?.forEach((btn) =>
    btn.addEventListener("click", () => {
      navButtons.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      views.forEach((view) => view.classList.remove("active"));
      document.getElementById(btn.dataset.view).classList.add("active");
    }),
  );

  searchStack?.addEventListener("input", (e) => renderStacks(e.target.value));
  document.getElementById("refresh-history")?.addEventListener("click", renderHistory);
  chooseFile?.addEventListener("click", () => fileInput.click());
  fileInput?.addEventListener("change", (e) => {
    if (e.target.files.length) handleFile(e.target.files[0]);
  });
  uploadArea?.addEventListener("dragover", (e) => {
    e.preventDefault();
    uploadArea.classList.add("dragover");
  });
  uploadArea?.addEventListener("dragleave", () => uploadArea.classList.remove("dragover"));
  uploadArea?.addEventListener("drop", (e) => {
    e.preventDefault();
    uploadArea.classList.remove("dragover");
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  });
  autoValidate?.addEventListener("change", () => {
    if (uploadFeedback) {
      uploadFeedback.textContent = autoValidate.checked ? "Автопроверка включена" : "Автопроверка выключена";
      uploadFeedback.style.color = "#e6eef2";
    }
  });

  filterFiresBtn?.addEventListener("click", async () => {
    await loadFires();
  });

  if (fireStartDate && fireEndDate) {
    const end = new Date();
    const start = new Date();
    start.setDate(start.getDate() - 30);
    fireStartDate.value = formatDate(start);
    fireEndDate.value = formatDate(end);
  }
}

function handleFile(file) {
  if (!file.name.endsWith(".csv")) {
    if (uploadFeedback) {
      uploadFeedback.textContent = "Нужен файл CSV. Выберите корректный файл.";
      uploadFeedback.style.color = "#f25f5c";
    }
    return;
  }
  if (uploadFeedback) {
    uploadFeedback.textContent = `Загружаем ${file.name}. Подождите...`;
    uploadFeedback.style.color = "#e6eef2";
  }

  const formData = new FormData();
  formData.append("file", file);
  fetch(`${API_BASE}/upload`, {
    method: "POST",
    body: formData,
    headers: getAuthHeaders(),
  })
    .then((res) => res.json())
    .then((record) => {
      state.uploads.unshift({
        date: new Date(record.created_at || Date.now()).toLocaleString("ru-RU"),
        file: record.filename || file.name,
        status: record.status || "Загружено",
        rows: record.rows || 0,
        message: record.message || "Обработано",
      });
      renderHistory();
      if (uploadFeedback) uploadFeedback.textContent = "Файл принят. Обновили историю загрузок.";
      loadFires();
    })
    .catch(() => {
      if (uploadFeedback) uploadFeedback.textContent = "Не удалось загрузить файл. Проверьте backend.";
    });
}

function renderHistory() {
  if (!historyTable) return;
  historyTable.innerHTML = state.uploads
    .map(
      (h) => `
      <tr>
        <td>${h.date}</td>
        <td>${h.file}</td>
        <td>${h.status}</td>
        <td>${h.rows}</td>
        <td>${h.message}</td>
      </tr>
    `,
    )
    .join("");
}

async function loadClimate(stackId) {
  if (state.climate[stackId]) {
    buildClimateChart(stackId);
    return;
  }
  const payload = await safeFetch(`/climate?stack_id=${encodeURIComponent(stackId)}`);
  if (payload && Array.isArray(payload)) {
    state.climate[stackId] = payload.map((p) => ({
      date: p.date ?? p.point_date,
      temp: p.temp,
      humidity: p.humidity,
      wind: p.wind,
    }));
    buildClimateChart(stackId);
  } else {
    state.climate[stackId] = fallback.climate[stackId] || [];
    buildClimateChart(stackId);
  }
}

async function loadFires() {
  const startDate = fireStartDate?.value || null;
  const endDate = fireEndDate?.value || null;

  let url = "/fires?";
  const params = [];
  if (startDate) params.push(`start_date=${startDate}`);
  if (endDate) params.push(`end_date=${endDate}`);
  if (params.length > 0) url += params.join("&");

  const firesApi = await safeFetch(url);
  const data = firesApi ?? fallback.fires;

  const filtered = data.filter((f) => {
    const s = new Date(f.start_date);
    const e = new Date(f.end_date || f.start_date);
    const okStart = startDate ? s >= new Date(startDate) : true;
    const okEnd = endDate ? e <= new Date(endDate) : true;
    return okStart && okEnd;
  });

  state.fires = filtered;
  renderFires();
}

async function loadAllData() {
  const stacksApi = await safeFetch("/stacks");
  state.stacks = stacksApi ?? fallback.stacks;

  const thresholdApi = await safeFetch("/air-temp-threshold");
  if (thresholdApi && thresholdApi.threshold) {
    state.airTempThreshold = thresholdApi.threshold;
  }

  const uploadsApi = await safeFetch("/upload/history");
  state.uploads =
    uploadsApi?.map((u) => ({
      date: new Date(u.created_at || Date.now()).toLocaleString("ru-RU"),
      file: u.filename,
      status: u.status,
      rows: u.rows,
      message: u.message,
    })) ?? fallback.uploads;

  await loadFires();
}

async function init() {
  await loadAllData();
  renderStacks();
  renderFires();
  renderHistory();
  renderCards();
  wireEvents();

  if (state.stacks.length > 0) {
    const firstStack = state.stacks.sort((a, b) => a.id.localeCompare(b.id))[0];
    selectStack(firstStack.id);
  }
}
