const $ = (selector) => document.querySelector(selector);

const toast = (message, error = false) => {
  const element = $("#toast");
  element.textContent = message;
  element.className = error ? "visible error" : "visible";
  window.clearTimeout(toast.timer);
  toast.timer = window.setTimeout(() => { element.className = ""; }, 3200);
};

const api = async (path, options = {}) => {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try { detail = (await response.json()).detail || detail; } catch (_) { /* no JSON */ }
    throw new Error(detail);
  }
  return response;
};

const formatNumber = (number) => new Intl.NumberFormat("en-US").format(number);
const formatPiece = (piece) => piece
  .replaceAll("\n", "↵")
  .replaceAll("\t", "⇥")
  .replaceAll(" ", "␠") || "∅";

const renderBars = (container, items, { label, value, display, color } = {}) => {
  container.classList.remove("empty");
  container.replaceChildren();
  if (!items.length) {
    container.classList.add("empty");
    container.textContent = "No data available.";
    return;
  }
  const maximum = Math.max(...items.map((item) => Number(value(item))), 1e-12);
  items.forEach((item) => {
    const row = document.createElement("div");
    row.className = "bar-row";
    const name = document.createElement("label");
    name.textContent = label(item);
    name.title = label(item);
    const track = document.createElement("div");
    track.className = "bar-track";
    const fill = document.createElement("i");
    fill.style.width = `${Math.max(2, Number(value(item)) / maximum * 100)}%`;
    if (color) fill.style.background = color(item);
    track.append(fill);
    const amount = document.createElement("b");
    amount.textContent = display ? display(item) : String(value(item));
    row.append(name, track, amount);
    container.append(row);
  });
};

const loadHealth = async () => {
  try {
    const response = await api("/api/health");
    const data = await response.json();
    const device = data.cuda_available ? "CUDA" : data.mps_available ? "MPS" : "CPU";
    const status = $("#system-status");
    status.classList.add("online");
    status.lastChild.textContent = ` Online · ${device}`;
  } catch (error) {
    $("#system-status").lastChild.textContent = " Offline";
    toast(error.message, true);
  }
};

$("#tokenizer-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = event.submitter;
  button.disabled = true;
  button.textContent = "Learning merges…";
  try {
    const response = await api("/api/tokenize", {
      method: "POST",
      body: JSON.stringify({
        text: $("#tokenizer-text").value,
        vocab_size: Number($("#vocab-size").value),
        min_frequency: Number($("#min-frequency").value),
      }),
    });
    const data = await response.json();
    const values = [data.bytes, data.tokens, data.compression_ratio, data.merge_count];
    $("#tokenizer-metrics").querySelectorAll("strong").forEach((element, index) => {
      element.textContent = index === 2 ? `${Math.round(values[index] * 100)}%` : formatNumber(values[index]);
    });
    const stream = $("#token-stream");
    stream.classList.remove("empty");
    stream.replaceChildren();
    data.preview.forEach((token) => {
      const element = document.createElement("span");
      element.className = "token";
      element.textContent = formatPiece(token.piece);
      element.title = `ID ${token.id} · ${token.byte_length} byte(s)`;
      stream.append(element);
    });
    renderBars($("#token-frequency"), data.most_common, {
      label: (item) => `${formatPiece(item.piece)} · ${item.id}`,
      value: (item) => item.count,
    });
    toast(`Tokenizer trained with ${data.vocab_size} tokens.`);
    loadHistory();
  } catch (error) {
    toast(error.message, true);
  } finally {
    button.disabled = false;
    button.textContent = "Train and inspect";
  }
});

const architecturePayload = () => ({
  vocab_size: Number($("#arch-vocab").value),
  context_length: Number($("#arch-context").value),
  embedding_dim: Number($("#arch-width").value),
  num_heads: Number($("#arch-heads").value),
  num_layers: Number($("#arch-layers").value),
  dropout: 0.1,
  bias: false,
  batch_size: Number($("#arch-batch").value),
});

const calculateArchitecture = async (showToast = true) => {
  const response = await api("/api/architecture", {
    method: "POST",
    body: JSON.stringify(architecturePayload()),
  });
  const data = await response.json();
  $("#total-parameters").textContent = formatNumber(data.parameters.total);
  $("#estimated-memory").textContent = `${data.memory.estimated_total_mib} MiB`;
  $("#diagram-layers").textContent = `× ${data.config.num_layers} layers`;
  $("#diagram-vocab").textContent = formatNumber(data.config.vocab_size);
  const groups = Object.entries(data.parameters)
    .filter(([name]) => name !== "total")
    .map(([name, count]) => ({ name: name.replaceAll("_", " "), count }));
  renderBars($("#parameter-bars"), groups, {
    label: (item) => item.name,
    value: (item) => item.count,
    display: (item) => item.count === 0 ? "tied" : `${(item.count / 1e6).toFixed(2)}M`,
  });
  if (showToast) toast(`Head dimension: ${data.head_dimension}.`);
  return data;
};

$("#architecture-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = event.submitter;
  button.disabled = true;
  try {
    await calculateArchitecture();
    loadHistory();
  } catch (error) {
    toast(error.message, true);
  } finally {
    button.disabled = false;
  }
});

const loadCheckpoints = async () => {
  const select = $("#checkpoint-select");
  try {
    const response = await api("/api/checkpoints");
    const { items } = await response.json();
    select.replaceChildren();
    if (!items.length) {
      const option = document.createElement("option");
      option.value = "";
      option.textContent = "No checkpoints found";
      select.append(option);
      return;
    }
    items.forEach((checkpoint) => {
      const option = document.createElement("option");
      option.value = checkpoint.name;
      option.textContent = `${checkpoint.name} · ${(checkpoint.size_bytes / 1024 / 1024).toFixed(1)} MiB`;
      select.append(option);
    });
  } catch (error) {
    select.innerHTML = '<option value="">Could not load checkpoints</option>';
    toast(error.message, true);
  }
};

$("#generation-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const checkpoint = $("#checkpoint-select").value;
  if (!checkpoint) {
    toast("Train a checkpoint before starting generation.", true);
    return;
  }
  const button = event.submitter;
  button.disabled = true;
  button.textContent = "Generating…";
  const output = $("#generated-text");
  output.textContent = $("#prompt").value;
  try {
    const response = await api("/api/generate", {
      method: "POST",
      body: JSON.stringify({
        checkpoint,
        prompt: $("#prompt").value,
        max_new_tokens: Number($("#new-tokens").value),
        temperature: Number($("#temperature").value),
        top_k: 50,
        top_p: Number($("#top-p").value),
        seed: 42,
        device: "auto",
      }),
    });
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";
      lines.filter(Boolean).forEach((line) => {
        const message = JSON.parse(line);
        if (message.type === "metadata") {
          renderBars($("#probability-bars"), message.next_token_distribution, {
            label: (item) => `${formatPiece(item.piece)} · ${item.id}`,
            value: (item) => item.probability,
            display: (item) => `${(item.probability * 100).toFixed(1)}%`,
          });
        } else if (message.type === "token") {
          output.textContent = message.text;
          output.scrollTop = output.scrollHeight;
        } else if (message.type === "complete") {
          toast(`Generated ${message.generated_tokens} tokens.`);
        }
      });
      if (done) break;
    }
    loadHistory();
  } catch (error) {
    toast(error.message, true);
  } finally {
    button.disabled = false;
    button.textContent = "Stream generation";
  }
});

const summarizeExperiment = (experiment) => {
  if (experiment.kind === "tokenize") {
    return `${experiment.result.bytes} bytes became ${experiment.result.tokens} tokens at compression ratio ${experiment.result.compression_ratio}.`;
  }
  if (experiment.kind === "architecture") {
    return `${formatNumber(experiment.result.parameters.total)} parameters · ${experiment.result.config.num_layers} layers · ${experiment.result.config.num_heads} heads.`;
  }
  if (experiment.kind === "generate") {
    return experiment.result.text || "Generation completed.";
  }
  return JSON.stringify(experiment.result);
};

const loadHistory = async () => {
  try {
    const response = await api("/api/experiments?limit=12");
    const { items } = await response.json();
    const list = $("#experiment-list");
    list.replaceChildren();
    list.classList.toggle("empty", items.length === 0);
    if (!items.length) {
      list.textContent = "No experiments recorded yet.";
      return;
    }
    items.forEach((experiment) => {
      const card = document.createElement("article");
      card.className = "experiment-card";
      const header = document.createElement("header");
      const kind = document.createElement("b");
      kind.textContent = experiment.kind;
      const date = document.createElement("time");
      date.dateTime = experiment.created_at;
      date.textContent = new Date(experiment.created_at).toLocaleString();
      const summary = document.createElement("p");
      summary.textContent = summarizeExperiment(experiment);
      const duration = document.createElement("small");
      duration.textContent = `${experiment.duration_ms.toFixed(1)} ms · ${experiment.id.slice(0, 8)}`;
      header.append(kind, date);
      card.append(header, summary, duration);
      list.append(card);
    });
  } catch (error) {
    toast(error.message, true);
  }
};

$("#refresh-history").addEventListener("click", loadHistory);

Promise.all([
  loadHealth(),
  loadCheckpoints(),
  calculateArchitecture(false).catch((error) => toast(error.message, true)),
  loadHistory(),
]);
