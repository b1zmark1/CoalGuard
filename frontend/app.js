const API_BASE = "http://127.0.0.1:8000";
const USE_API = true; // выключи если нужен оффлайн демо

// ---------------------- Fallback demo data ---------------------- //
const fallback = {
  stacks: [
    { id: "A12", location: "Склад-1", temp: 62, risk3d: true, probability: 0.82, status: "risk", grade: "D" },
    { id: "B14", location: "Склад-2", temp: 58, risk3d: true, probability: 0.74, status: "risk", grade: "D" },
    { id: "C07", location: "Склад-3", temp: 46, risk3d: false, probability: 0.32, status: "ok", grade: "C" },
    { id: "D03", location: "Склад-1", temp: 39, risk3d: false, probability: 0.28, status: "ok", grade: "B" },
    { id: "E22", location: "Склад-4", temp: 65, risk3d: true, probability: 0.88, status: "risk", grade: "E" },
    { id: "F11", location: "Склад-2", temp: 42, risk3d: false, probability: 0.35, status: "ok", grade: "A" },
  ],
  forecasts: [
    { date: "2025-11-23", risk: 0.9, stacks: ["E22"], note: "Температура > 60C" },
    { date: "2025-11-24", risk: 0.82, stacks: ["E22"], note: "Факт перегрева ранее" },
    { date: "2025-11-25", risk: 0.72, stacks: ["A12", "B14"], note: "Рост температуры + ветер" },
    { date: "2025-11-27", risk: 0.55, stacks: ["A12"], note: "Стабилизация после охлаждения" },
    { date: "2025-11-29", risk: 0.66, stacks: ["B14"], note: "Перегрев > 55C" },
    { date: "2025-12-02", risk: 0.4, stacks: ["C07"], note: "Умеренный риск" },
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
  metrics: [
    { id: "A12", forecast: "Да", actual: "Да", recall: 0.82, precision: 0.76, f1: 0.79, status: "ok" },
    { id: "B14", forecast: "Да", actual: "Да", recall: 0.78, precision: 0.72, f1: 0.75, status: "ok" },
    { id: "E22", forecast: "Да", actual: "Да", recall: 0.85, precision: 0.8, f1: 0.82, status: "ok" },
    { id: "C07", forecast: "Нет", actual: "Да", recall: 0.62, precision: 0.7, f1: 0.66, status: "warning" },
    { id: "D03", forecast: "Нет", actual: "Нет", recall: 0.9, precision: 0.68, f1: 0.77, status: "ok" },
  ],
  users: [
    { name: "Мария Логинова", email: "m.loginova@coalguard", role: "Оператор", status: "Активен" },
    { name: "Илья Ветров", email: "i.vetrov@coalguard", role: "Инженер", status: "Активен" },
    { name: "София Бек", email: "s.bek@coalguard", role: "DS", status: "Активен" },
    { name: "Андрей Степанов", email: "a.stepanov@coalguard", role: "Админ", status: "Активен" },
  ],
  uploads: [
    { date: "2025-11-22 13:40", file: "temperature.csv", status: "Загружено", rows: 2410, message: "Температура обновлена" },
    { date: "2025-11-22 13:37", file: "supplies.csv", status: "Загружено", rows: 180, message: "Выявлены 3 дубликата" },
    { date: "2025-11-21 18:12", file: "fires.csv", status: "Ошибка", rows: 0, message: "Не хватает столбца stack_id" },
  ],
  f1History: [
    { label: "Неделя 42", f1: 0.71 },
    { label: "Неделя 43", f1: 0.74 },
    { label: "Неделя 44", f1: 0.77 },
    { label: "Неделя 45", f1: 0.78 },
    { label: "Неделя 46", f1: 0.8 },
  ],
};

const state = {
  stacks: [],
  forecasts: [],
  climate: {},
  metrics: [],
  users: [],
  uploads: [],
  f1History: [],
};

// ---------------------- DOM refs ---------------------- //
const navButtons = document.querySelectorAll(".nav button");
const views = document.querySelectorAll(".view");
const tabButtons = document.querySelectorAll(".tabs button");
const tabBodies = document.querySelectorAll(".tab-body");
const calendarGrid = document.getElementById("calendar-grid");
const monthLabel = document.getElementById("month-label");
const stackFilter = document.getElementById("stack-filter");
const stackSelector = document.getElementById("stack-selector");
const stackTable = document.querySelector("#stack-table tbody");
const searchStack = document.getElementById("search-stack");
const metricsTable = document.querySelector("#metrics-table tbody");
const metricsFilter = document.getElementById("metrics-filter");
const historyTable = document.querySelector("#history-table tbody");
const uploadArea = document.getElementById("upload-area");
const fileInput = document.getElementById("file-input");
const uploadFeedback = document.getElementById("upload-feedback");
const chooseFile = document.getElementById("choose-file");
const accuracyRate = document.getElementById("accuracy-rate");
const accuracyTrend = document.getElementById("accuracy-trend");
const riskCount = document.getElementById("risk-count");
const syncTime = document.getElementById("sync-time");
const autoSync = document.getElementById("auto-sync");

let calendarStart = startOfWeek(new Date());
let climateChart;
let accuracyChart;

// ---------------------- Utilities ---------------------- //
function startOfWeek(date) {
  const d = new Date(date);
  const day = d.getDay();
  const diff = (day === 0 ? -6 : 1) - day;
  d.setDate(d.getDate() + diff);
  d.setHours(0, 0, 0, 0);
  return d;
}

function formatDate(date) {
  return date.toISOString().split("T")[0];
}

function formatShort(date) {
  return new Intl.DateTimeFormat("ru-RU", { day: "numeric", month: "short" }).format(date);
}

function interpolateColor(risk) {
  const low = [90, 200, 166];
  const mid = [244, 162, 89];
  const high = [242, 95, 92];
  const mix = risk < 0.5 ? low : mid;
  const mixTo = risk < 0.5 ? mid : high;
  const t = risk < 0.5 ? risk * 2 : (risk - 0.5) * 2;
  const color = mix.map((c, i) => Math.round(c + (mixTo[i] - c) * t));
  return `rgba(${color[0]}, ${color[1]}, ${color[2]}, 0.28)`;
}

async function safeFetch(path) {
  if (!USE_API) return null;
  try {
    const res = await fetch(`${API_BASE}${path}`);
    if (!res.ok) throw new Error(res.statusText);
    return await res.json();
  } catch (e) {
    console.warn(`API error ${path}:`, e);
    return null;
  }
}

// ---------------------- Rendering ---------------------- //
function renderCalendar() {
  calendarGrid.innerHTML = "";
  const selectedStack = stackFilter.value;
  const days = 28;
  const end = new Date(calendarStart);
  end.setDate(end.getDate() + days - 1);
  monthLabel.textContent = `${formatShort(calendarStart)} — ${formatShort(end)}`;

  for (let i = 0; i < days; i++) {
    const date = new Date(calendarStart);
    date.setDate(date.getDate() + i);
    const dateStr = formatDate(date);
    const entry = state.forecasts.find((f) => f.date === dateStr && (selectedStack === "all" || f.stacks.includes(selectedStack)));
    const risk = entry ? entry.risk : 0.08;
    const cell = document.createElement("div");
    cell.className = "calendar-day";
    cell.style.background = interpolateColor(risk);
    cell.innerHTML = `
      <div class="date">${formatShort(date)}</div>
      <div class="risk">Риск: ${(risk * 100).toFixed(0)}%</div>
      <div class="badge">${entry ? entry.stacks.length : 0} штаб.</div>
      <div class="trend">${entry ? entry.note : "Нет сигналов"}</div>
    `;
    calendarGrid.appendChild(cell);
  }
}

function renderStacks(filter = "") {
  const filtered = state.stacks.filter((s) => s.id.toLowerCase().includes(filter.toLowerCase()));
  stackTable.innerHTML = filtered
    .map(
      (s) => `
      <tr>
        <td>${s.id}</td>
        <td>${s.location}</td>
        <td>${s.temp}°C</td>
        <td>${s.risk3d ? `Да (${(s.probability * 100).toFixed(0)}%)` : `Нет (${(s.probability * 100).toFixed(0)}%)`}</td>
        <td><span class="chip ${s.status === "risk" ? "risk" : "ok"}">${s.status === "risk" ? "Риск" : "OK"}</span></td>
      </tr>
    `
    )
    .join("");
}

function renderMetrics() {
  const selected = metricsFilter.value;
  metricsTable.innerHTML = state.metrics
    .filter((m) => selected === "all" || m.id === selected)
    .map(
      (m) => `
      <tr>
        <td>${m.id}</td>
        <td>${m.forecast}</td>
        <td>${m.actual}</td>
        <td>${m.recall.toFixed(2)}</td>
        <td>${m.precision.toFixed(2)}</td>
        <td>${m.f1.toFixed(2)}</td>
        <td><span class="chip ${m.status === "ok" ? "ok" : "risk"}">${m.status === "ok" ? "В норме" : "Внимание"}</span></td>
      </tr>
    `
    )
    .join("");
}

function renderUsers() {
  const body = document.querySelector("#users-table tbody");
  body.innerHTML = state.users
    .map(
      (u) => `
      <tr>
        <td>${u.name}</td>
        <td>${u.email}</td>
        <td>${u.role}</td>
        <td>${u.status}</td>
      </tr>
    `
    )
    .join("");
}

function renderHistory() {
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
    `
    )
    .join("");
}

function renderCards() {
  const acc = (state.f1History[state.f1History.length - 1]?.f1 ?? 0) * 100;
  accuracyRate.textContent = `${acc.toFixed(0)}%`;
  const trendDiff = acc - 70;
  accuracyTrend.textContent = trendDiff >= 0 ? `+${trendDiff.toFixed(1)}% к целевым 70%` : `${trendDiff.toFixed(1)}% до цели`;
  const risky = state.stacks.filter((s) => s.status === "risk").length;
  riskCount.textContent = risky.toString();
  syncTime.textContent = new Date().toLocaleString("ru-RU");
}

// ---------------------- Charts ---------------------- //
function buildClimateChart(stackId) {
  const data = state.climate[stackId] || [];
  const labels = data.map((d) => d.date);
  const temps = data.map((d) => d.temp);
  const humidity = data.map((d) => d.humidity);
  const wind = data.map((d) => d.wind);

  const ctx = document.getElementById("climate-chart");
  if (climateChart) climateChart.destroy();
  climateChart = new Chart(ctx, {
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
  const note = document.getElementById("climate-note");
  note.textContent = last ? `Макс: ${last.temp}°C, влажность ${last.humidity}% — риск растет при ветре > ${Math.max(...wind)} м/с` : "Нет данных";
}

function buildF1Chart() {
  const ctx = document.getElementById("accuracy-chart");
  if (accuracyChart) accuracyChart.destroy();
  accuracyChart = new Chart(ctx, {
    type: "line",
    data: {
      labels: state.f1History.map((a) => a.label),
      datasets: [
        {
          label: "F1",
          data: state.f1History.map((a) => (a.f1 * 100).toFixed(1)),
          borderColor: "#7bdcb5",
          backgroundColor: "rgba(123,220,181,0.2)",
          tension: 0.35,
        },
        {
          label: "Цель 70%",
          data: state.f1History.map(() => 70),
          borderColor: "#f4a259",
          borderDash: [6, 6],
          pointRadius: 0,
        },
      ],
    },
    options: {
      plugins: { legend: { labels: { color: "#e6eef2" } } },
      scales: {
        x: { ticks: { color: "#e6eef2" }, grid: { color: "rgba(255,255,255,0.05)" } },
        y: { ticks: { color: "#e6eef2" }, grid: { color: "rgba(255,255,255,0.05)" }, suggestedMin: 50, suggestedMax: 100 },
      },
    },
  });
}

// ---------------------- Events ---------------------- //
function wireEvents() {
  navButtons.forEach((btn) =>
    btn.addEventListener("click", () => {
      navButtons.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      views.forEach((view) => view.classList.remove("active"));
      document.getElementById(btn.dataset.view).classList.add("active");
    })
  );

  tabButtons.forEach((btn) =>
    btn.addEventListener("click", () => {
      tabButtons.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      tabBodies.forEach((body) => (body.style.display = body.dataset.tabBody === btn.dataset.tab ? "block" : "none"));
    })
  );

  document.getElementById("prev-month").addEventListener("click", () => {
    calendarStart.setDate(calendarStart.getDate() - 7);
    renderCalendar();
  });
  document.getElementById("next-month").addEventListener("click", () => {
    calendarStart.setDate(calendarStart.getDate() + 7);
    renderCalendar();
  });
  stackFilter.addEventListener("change", renderCalendar);
  stackSelector.addEventListener("change", (e) => loadClimate(e.target.value));
  searchStack.addEventListener("input", (e) => renderStacks(e.target.value));
  metricsFilter.addEventListener("change", renderMetrics);
  document.getElementById("refresh-history").addEventListener("click", renderHistory);
  document.getElementById("export-btn").addEventListener("click", () => {
    uploadFeedback.textContent = "Отчет выгружен в CSV (демо).";
    uploadFeedback.style.color = "#e6eef2";
  });
  document.getElementById("recalc-btn").addEventListener("click", () => {
    uploadFeedback.textContent = "Пересчет метрик запущен (демо).";
    uploadFeedback.style.color = "#e6eef2";
  });
  chooseFile.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", (e) => {
    if (e.target.files.length) handleFile(e.target.files[0]);
  });
  uploadArea.addEventListener("dragover", (e) => {
    e.preventDefault();
    uploadArea.classList.add("dragover");
  });
  uploadArea.addEventListener("dragleave", () => uploadArea.classList.remove("dragover"));
  uploadArea.addEventListener("drop", (e) => {
    e.preventDefault();
    uploadArea.classList.remove("dragover");
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  });
  document.getElementById("add-user").addEventListener("click", () => {
    state.users.push({ name: "Новый пользователь", email: "new@coalguard", role: "Оператор", status: "Черновик" });
    renderUsers();
  });
  autoSync.addEventListener("change", () => {
    uploadFeedback.textContent = autoSync.checked ? "Автосинхронизация включена" : "Автосинхронизация выключена";
    uploadFeedback.style.color = "#e6eef2";
  });
}

// ---------------------- Upload handling ---------------------- //
function handleFile(file) {
  if (!file.name.endsWith(".csv")) {
    uploadFeedback.textContent = "Нужен CSV. Файл отклонен.";
    uploadFeedback.style.color = "#f25f5c";
    return;
  }
  uploadFeedback.textContent = `Принято ${file.name}. Проверка формата...`;
  uploadFeedback.style.color = "#e6eef2";

  const formData = new FormData();
  formData.append("file", file);
  fetch(`${API_BASE}/upload`, { method: "POST", body: formData })
    .then((res) => res.json())
    .then((record) => {
      state.uploads.unshift({
        date: new Date(record.created_at || Date.now()).toLocaleString("ru-RU"),
        file: record.filename || file.name,
        status: record.status || "Загружено",
        rows: record.rows || 0,
        message: record.message || "Принято",
      });
      renderHistory();
      uploadFeedback.textContent = "Файл обработан. Прогнозы пересчитаны.";
    })
    .catch(() => {
      uploadFeedback.textContent = "Не удалось отправить файл (демо режим).";
    });
}

// ---------------------- Data loading ---------------------- //
async function loadClimate(stackId) {
  // если уже есть — не дергаем API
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

async function loadAllData() {
  // Stacks
  const stacksApi = await safeFetch("/stacks");
  state.stacks = stacksApi ?? fallback.stacks;

  // Forecast
  const forecastApi = await safeFetch("/forecast");
  state.forecasts = forecastApi ?? fallback.forecasts;

  // Metrics
  const metricsApi = await safeFetch("/metrics");
  state.metrics =
    metricsApi?.map((m) => ({
      id: m.stack_id,
      forecast: m.forecast || "Да",
      actual: m.actual || "Да",
      recall: m.recall,
      precision: m.precision,
      f1: m.f1,
      status: m.status || "ok",
    })) ?? fallback.metrics;

  // Users
  const usersApi = await safeFetch("/users");
  state.users = usersApi ?? fallback.users;

  // Uploads history
  const uploadsApi = await safeFetch("/upload/history");
  state.uploads =
    uploadsApi?.map((u) => ({
      date: new Date(u.created_at || Date.now()).toLocaleString("ru-RU"),
      file: u.filename,
      status: u.status,
      rows: u.rows,
      message: u.message,
    })) ?? fallback.uploads;

  // f1 history (если нет — берем из fallback)
  state.f1History = fallback.f1History;
}

function initSelectors() {
  [stackFilter, stackSelector, metricsFilter].forEach((sel) => {
    sel.innerHTML = "";
    const optAll = document.createElement("option");
    optAll.value = "all";
    optAll.textContent = sel === metricsFilter ? "Все штабели" : "Все штабели";
    if (sel !== stackSelector) sel.appendChild(optAll);
  });
  state.stacks.forEach((s) => {
    const opt1 = new Option(s.id, s.id);
    const opt2 = new Option(s.id, s.id);
    const opt3 = new Option(s.id, s.id);
    stackFilter.appendChild(opt1);
    stackSelector.appendChild(opt2);
    metricsFilter.appendChild(opt3);
  });
}

// ---------------------- Init ---------------------- //
async function init() {
  await loadAllData();
  initSelectors();
  renderCalendar();
  renderStacks();
  renderMetrics();
  renderUsers();
  renderHistory();
  renderCards();
  buildF1Chart();
  if (state.stacks.length) {
    await loadClimate(state.stacks[0].id);
  }
  wireEvents();
}

init();
