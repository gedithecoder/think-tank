import "./style.css";

interface ProblemPreset {
  id: string;
  title_ja: string;
  title_en: string;
  problem: string;
}

interface AgentPreset {
  id?: string;
  name?: string;
  name_ja: string;
  name_en: string;
  role: string;
  engine: string;
  key_slot: string;
}

interface AgentSetPreset {
  id: string;
  name_ja: string;
  name_en: string;
  agents: AgentPreset[];
}

type AgentStatus = "waiting" | "speaking" | "passed" | "skipped" | "error";

interface AgentState extends AgentPreset {
  agent_index: number;
  status: AgentStatus;
}

const STOP_REASONS: Record<string, string> = {
  chair: "Chair concluded",
  time: "Time is up",
  max_turns: "Turn limit reached",
  all_passed: "No one had more to add",
  cancelled: "Cancelled",
  error: "Stopped due to error"
};

const appEl = document.getElementById("app")!;

let problems: ProblemPreset[] = [];
let agentSets: AgentSetPreset[] = [];
let agentsState: AgentState[] = [];
let currentRoomId: string | null = null;
let eventSource: EventSource | null = null;
let isRunning = false;
let timerHandle: number | null = null;
let timeLimitSeconds = 300;
let startedAtMs = 0;

appEl.innerHTML = `
  <div class="page">
    <header class="header">
      <div>
        <h1>Think Tank Room</h1>
      </div>
      <div class="subtitle" id="room-id-label">Ready</div>
    </header>

    <div id="error-banner" class="error-banner" hidden role="alert"></div>

    <form id="room-controls" class="controls">
      <div class="field">
        <label for="problem-select">Problem</label>
        <select id="problem-select" required></select>
      </div>
      <div class="field">
        <label for="agent-set-select">Agent set</label>
        <select id="agent-set-select" required></select>
      </div>
      <div class="field">
        <label for="time-limit-select">Time limit</label>
        <select id="time-limit-select">
          <option value="60">1 min</option>
          <option value="180">3 min</option>
          <option value="300" selected>5 min</option>
        </select>
      </div>
      <div class="checkbox-field">
        <input id="bidding-checkbox" type="checkbox" />
        <label for="bidding-checkbox">Bidding</label>
      </div>
      <div class="button-row">
        <button id="start-btn" class="btn-primary" type="submit">Start room</button>
        <button id="cancel-btn" class="btn-secondary" type="button" disabled>Cancel</button>
      </div>
    </form>

    <div class="timer-track" aria-hidden="true">
      <div id="timer-fill" class="timer-fill"></div>
    </div>
    <div class="timer-meta">
      <span>Time remaining</span>
      <span id="timer-text">05:00</span>
    </div>

    <div class="workspace">
      <aside class="panel" aria-labelledby="agents-heading">
        <h2 id="agents-heading" class="panel-title">Agents</h2>
        <ul id="agent-list" class="agent-list"></ul>
      </aside>

      <section class="panel" aria-labelledby="conversation-heading">
        <h2 id="conversation-heading" class="panel-title">Conversation</h2>
        <div id="transcript" class="transcript" aria-live="polite">
          <p class="empty-note">Select a problem and start the room.</p>
        </div>
        <div id="stop-banner" class="stop-banner" hidden></div>
        <div id="final-answer-box" class="final-answer" hidden>
          <h2>Final answer</h2>
          <p id="final-answer-body" class="final-answer-body"></p>
        </div>
      </section>
    </div>
  </div>
`;

const problemSelect = document.getElementById("problem-select") as HTMLSelectElement;
const agentSetSelect = document.getElementById("agent-set-select") as HTMLSelectElement;
const timeLimitSelect = document.getElementById("time-limit-select") as HTMLSelectElement;
const biddingCheckbox = document.getElementById("bidding-checkbox") as HTMLInputElement;
const roomControls = document.getElementById("room-controls") as HTMLFormElement;
const startBtn = document.getElementById("start-btn") as HTMLButtonElement;
const cancelBtn = document.getElementById("cancel-btn") as HTMLButtonElement;
const errorBanner = document.getElementById("error-banner") as HTMLDivElement;
const roomIdLabel = document.getElementById("room-id-label") as HTMLDivElement;
const timerFill = document.getElementById("timer-fill") as HTMLDivElement;
const timerText = document.getElementById("timer-text") as HTMLSpanElement;
const agentListEl = document.getElementById("agent-list") as HTMLUListElement;
const transcriptEl = document.getElementById("transcript") as HTMLDivElement;
const stopBanner = document.getElementById("stop-banner") as HTMLDivElement;
const finalAnswerBox = document.getElementById("final-answer-box") as HTMLDivElement;
const finalAnswerBody = document.getElementById("final-answer-body") as HTMLParagraphElement;

function showError(msg: string): void {
  errorBanner.textContent = msg;
  errorBanner.hidden = false;
}

function clearError(): void {
  errorBanner.hidden = true;
  errorBanner.textContent = "";
}

function formatSeconds(sec: number): string {
  const clamped = Math.max(0, Math.ceil(sec));
  const m = Math.floor(clamped / 60);
  const s = clamped % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function renderAgents(): void {
  agentListEl.innerHTML = "";
  for (const agent of agentsState) {
    const li = document.createElement("li");
    li.className = "agent-item";

    const top = document.createElement("div");
    top.className = "agent-top";

    const nameEl = document.createElement("span");
    nameEl.className = "agent-name";
    nameEl.textContent = agent.name_en || agent.name || "";

    const badge = document.createElement("span");
    badge.className = "status-badge";
    const dot = document.createElement("span");
    dot.className = `status-dot ${agent.status}`;
    dot.setAttribute("aria-hidden", "true");
    const statusText = document.createElement("span");
    statusText.textContent = agent.status;
    badge.append(dot, statusText);

    top.append(nameEl, badge);

    const meta = document.createElement("div");
    meta.className = "agent-meta";
    meta.textContent = `${agent.role} · ${agent.engine} · ${agent.key_slot}`;

    li.append(top, meta);
    agentListEl.append(li);
  }
}

function appendMessage(nameEn: string, role: string, text: string, isError = false): void {
  const emptyNote = transcriptEl.querySelector(".empty-note");
  if (emptyNote) emptyNote.remove();

  const block = document.createElement("article");
  block.className = isError ? "message-block is-error" : "message-block";

  const header = document.createElement("div");
  header.className = "message-header";
  header.textContent = nameEn;

  const roleSpan = document.createElement("span");
  roleSpan.className = "message-role";
  roleSpan.textContent = role;
  header.append(roleSpan);

  const body = document.createElement("p");
  body.className = "message-body";
  body.textContent = text;

  block.append(header, body);
  transcriptEl.append(block);
}

function updateTimer(): void {
  const elapsed = (Date.now() - startedAtMs) / 1000;
  const remaining = Math.max(0, timeLimitSeconds - elapsed);
  const pct = timeLimitSeconds > 0 ? (remaining / timeLimitSeconds) * 100 : 0;
  timerFill.style.width = `${pct.toFixed(1)}%`;
  timerText.textContent = formatSeconds(remaining);
}

function setRunningState(running: boolean): void {
  isRunning = running;
  startBtn.disabled = running;
  cancelBtn.disabled = !running;
  problemSelect.disabled = running;
  agentSetSelect.disabled = running;
  timeLimitSelect.disabled = running;
  biddingCheckbox.disabled = running;

  if (running) {
    startedAtMs = Date.now();
    updateTimer();
    timerHandle = window.setInterval(updateTimer, 500);
  } else if (timerHandle !== null) {
    window.clearInterval(timerHandle);
    timerHandle = null;
  }
}

function previewSelectedAgentSet(): void {
  const set = agentSets.find((s) => s.id === agentSetSelect.value);
  if (!set) return;
  agentsState = set.agents.map((a, idx) => ({
    ...a,
    agent_index: idx,
    status: "waiting"
  }));
  renderAgents();
}

async function loadPresets(): Promise<void> {
  try {
    const res = await fetch("/api/room/presets");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    problems = data.problems || [];
    agentSets = data.agent_sets || [];

    problemSelect.innerHTML = "";
    for (const p of problems) {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = p.title_en;
      problemSelect.append(opt);
    }

    agentSetSelect.innerHTML = "";
    for (const s of agentSets) {
      const opt = document.createElement("option");
      opt.value = s.id;
      opt.textContent = s.name_en;
      agentSetSelect.append(opt);
    }

    previewSelectedAgentSet();
  } catch (err) {
    showError(`Failed to load presets: ${String(err)}`);
  }
}

function closeEventSource(): void {
  if (eventSource) {
    eventSource.close();
    eventSource = null;
  }
}

async function startRoom(): Promise<void> {
  if (isRunning) return;
  clearError();
  closeEventSource();

  timeLimitSeconds = Number(timeLimitSelect.value) || 300;
  timerFill.style.width = "100%";
  timerText.textContent = formatSeconds(timeLimitSeconds);
  stopBanner.hidden = true;
  finalAnswerBox.hidden = true;
  finalAnswerBody.textContent = "";
  transcriptEl.innerHTML = "";

  const selectedProblem = problems.find((p) => p.id === problemSelect.value);
  if (selectedProblem) {
    appendMessage(
      selectedProblem.title_en,
      "problem",
      selectedProblem.problem
    );
  }

  setRunningState(true);

  try {
    const res = await fetch("/api/room/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        problem_id: problemSelect.value,
        agent_set_id: agentSetSelect.value,
        time_limit_seconds: timeLimitSeconds,
        bidding: biddingCheckbox.checked
      })
    });
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.detail || `HTTP ${res.status}`);
    }
    const { room_id } = (await res.json()) as { room_id: string };
    currentRoomId = room_id;
    roomIdLabel.textContent = `Running (${room_id})`;

    eventSource = new EventSource(`/api/room/${room_id}/events`);

    eventSource.addEventListener("agent_list", (ev) => {
      const data = JSON.parse((ev as MessageEvent).data);
      agentsState = (data.agents || []).map((a: AgentState) => ({
        ...a,
        status: "waiting"
      }));
      renderAgents();
    });

    eventSource.addEventListener("turn_started", (ev) => {
      const data = JSON.parse((ev as MessageEvent).data);
      const target = agentsState.find((a) => a.agent_index === data.agent_index);
      if (target) {
        target.status = "speaking";
        renderAgents();
      }
    });

    eventSource.addEventListener("turn_message", (ev) => {
      const data = JSON.parse((ev as MessageEvent).data);
      const target = agentsState.find((a) => a.agent_index === data.agent_index);
      if (target) {
        target.status = "waiting";
        renderAgents();
      }
      appendMessage(data.name_en || data.name, data.role, data.message);
    });

    eventSource.addEventListener("turn_passed", (ev) => {
      const data = JSON.parse((ev as MessageEvent).data);
      const target = agentsState.find((a) => a.agent_index === data.agent_index);
      if (target) {
        target.status = "passed";
        renderAgents();
      }
    });

    eventSource.addEventListener("turn_skipped", (ev) => {
      const data = JSON.parse((ev as MessageEvent).data);
      const target = agentsState.find((a) => a.agent_index === data.agent_index);
      if (target && target.status !== "error") {
        target.status = "skipped";
        renderAgents();
      }
    });

    eventSource.addEventListener("turn_error", (ev) => {
      const data = JSON.parse((ev as MessageEvent).data);
      const target = agentsState.find((a) => a.agent_index === data.agent_index);
      if (target) {
        target.status = "error";
        renderAgents();
      }
      appendMessage(data.name_en || data.name, data.role, `Error: ${data.error}`, true);
    });

    eventSource.addEventListener("room_stopped", (ev) => {
      const data = JSON.parse((ev as MessageEvent).data);
      const reasonText = STOP_REASONS[data.reason] || data.reason;
      stopBanner.textContent = reasonText;
      stopBanner.hidden = false;

      if (data.reason === "chair" && data.answer) {
        finalAnswerBody.textContent = data.answer;
        finalAnswerBox.hidden = false;
      }

      roomIdLabel.textContent = `Finished (${room_id})`;
      setRunningState(false);
      closeEventSource();
    });

    eventSource.onerror = () => {
      if (isRunning) {
        setRunningState(false);
        closeEventSource();
      }
    };
  } catch (err) {
    setRunningState(false);
    showError(`Could not start room: ${String(err)}`);
  }
}

async function cancelRoom(): Promise<void> {
  if (!isRunning || !currentRoomId) return;
  cancelBtn.disabled = true;
  await fetch(`/api/room/${currentRoomId}/cancel`, { method: "POST" });
}

agentSetSelect.addEventListener("change", previewSelectedAgentSet);
timeLimitSelect.addEventListener("change", () => {
  if (!isRunning) {
    const sec = Number(timeLimitSelect.value) || 300;
    timerText.textContent = formatSeconds(sec);
  }
});

roomControls.addEventListener("submit", (e) => {
  e.preventDefault();
  void startRoom();
});

cancelBtn.addEventListener("click", () => {
  void cancelRoom();
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && isRunning) {
    e.preventDefault();
    void cancelRoom();
  } else if (
    e.key === "Enter" &&
    !isRunning &&
    document.activeElement?.tagName !== "BUTTON"
  ) {
    e.preventDefault();
    void startRoom();
  }
});

void loadPresets();
