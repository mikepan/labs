/**
 * trace.js - Client-side live parser and interactive timeline renderer.
 * 
 * Supports:
 * - Dynamic URL parameter resolution (?eval_id=... or ?file=...)
 * - Live parsing of full_trace.json with zero prerendering
 * - Horizontal multi-column layout for chat turns, thinking, tools, and assertions
 */

let currentTraceData = null;
let activeTestKey = null;
let activeSampleIndex = 0;
let currentViewMode = 'simple';

document.addEventListener('DOMContentLoaded', () => {
  const urlParams = new URLSearchParams(window.location.search);
  const evalIdParam = urlParams.get('eval_id') || urlParams.get('id');
  const fileParam = urlParams.get('file');

  // Wire Simple / Full mode toggles
  const modePills = document.querySelectorAll('.filter-pill');
  modePills.forEach(pill => {
    pill.addEventListener('click', () => {
      modePills.forEach(p => p.classList.remove('active'));
      pill.classList.add('active');
      const radio = pill.querySelector('input[type="radio"]');
      if (radio) radio.checked = true;
      currentViewMode = pill.getAttribute('data-mode') || 'simple';
      if (currentTraceData) {
        const testsObj = currentTraceData.tests || {};
        if (activeTestKey && testsObj[activeTestKey]) {
          renderTestStepsTimeline(testsObj[activeTestKey], activeSampleIndex);
        }
      }
    });
  });

  // Resolve and load data
  if (fileParam) {
    loadJsonFromUrl(fileParam);
  } else if (evalIdParam) {
    loadTraceById(evalIdParam);
  } else {
    showError('No Evaluation Specified', 'Select a model run from the dashboard to inspect its trace.');
  }
});

function showLoading() {
  document.getElementById('loading-state').style.display = 'flex';
  document.getElementById('error-state').style.display = 'none';
  document.getElementById('trace-content').style.display = 'none';
}

function showError(title, message) {
  document.getElementById('loading-state').style.display = 'none';
  document.getElementById('error-state').style.display = 'flex';
  document.getElementById('trace-content').style.display = 'none';
  document.getElementById('error-title').textContent = title || 'Trace Not Found';
  document.getElementById('error-message').textContent = message || 'Could not locate evaluation data.';
}

function showContent() {
  document.getElementById('loading-state').style.display = 'none';
  document.getElementById('error-state').style.display = 'none';
  document.getElementById('trace-content').style.display = 'block';
}

function loadJsonFromUrl(url) {
  showLoading();
  fetch(url)
    .then(res => {
      if (!res.ok) throw new Error(`HTTP error ${res.status}`);
      return res.json();
    })
    .then(data => {
      renderTracePage(data);
    })
    .catch(err => {
      showError('Failed to Load File', `Could not fetch JSON from '${url}': ${err.message}`);
    });
}

function loadTraceById(evalId) {
  showLoading();
  fetch(`./results/${encodeURIComponent(evalId)}/full_trace.json`)
    .then(res => {
      if (!res.ok) throw new Error(`Evaluation trace '${evalId}' not found in results directory.`);
      return res.json();
    })
    .then(traceData => {
      renderTracePage(traceData);
    })
    .catch(err => {
      showError('Evaluation Not Found', err.message);
    });
}

/**
 * Main Render Controller: Renders executive summary + timeline
 */
function renderTracePage(traceData, preferredTestKey) {
  currentTraceData = traceData;
  showContent();

  renderExecutiveSummary(traceData);
  renderTestTabsAndTimeline(traceData, preferredTestKey);
}

function renderExecutiveSummary(data) {
  const container = document.getElementById('executive-summary');

  const modelName = data.name || data.model || 'Evaluation Run';
  const company = data.company || '';
  const baseModel = data.base_model || '';
  const llmDisplay = (company && baseModel) ? `${company}/${baseModel}` : (baseModel || company || modelName);
  const harness = data.harness || 'opencode';
  const harnessVer = data.harness_version || '';
  const llmServer = data.llm_server || 'vLLM';
  const isRemote = String(llmServer).toLowerCase() === 'openrouter';
  const specDecoding = data.speculative_decoding || 'off';
  const reasoning = data.reasoning || 'off';
  const kvQuant = data.kv_quant || 'FP16';
  const memGb = data.memory_gb ? `${data.memory_gb} GB` : 'N/A';
  const contextLength = data.context_length;
  const contextDisplay = contextLength ? (contextLength >= 1000 ? `${Math.round(contextLength / 1000)}k` : `${contextLength}`) : '';
  const benchDate = data.benchmark_date || (data.start_time ? data.start_time.split('T')[0] : '');
  const intelligence = (data.intelligence !== undefined && data.intelligence !== null && !isNaN(Number(data.intelligence))) ? `${Number(data.intelligence).toFixed(1)}%` : 'N/A';
  const taskSpeed = (data.task_speed !== undefined && data.task_speed !== null && !isNaN(Number(data.task_speed))) ? `${Number(data.task_speed).toFixed(1)} tasks/hr` : 'N/A';
  const intelDensity = (Number(data.memory_gb) > 0 && data.intelligence_density !== undefined && data.intelligence_density !== null && !isNaN(Number(data.intelligence_density))) ? `${Number(data.intelligence_density).toFixed(1)} tasks/GB` : 'N/A';
  const launchCfg = data.launch_config || '';
  const costUsd = Number(data.cost_usd);
  const costDisplay = (data.cost_usd !== undefined && data.cost_usd !== null && !isNaN(costUsd))
    ? (costUsd >= 0.01 ? `$${costUsd.toFixed(2)}` : `$${costUsd.toFixed(6)}`)
    : '';

  const testsObj = data.tests || {};
  const testsList = Object.values(testsObj);
  const totalTimeSec = Number(data.wall_time_sec) || 0;

  let grandTotalTokensIn = 0;
  let grandTotalTokensOut = 0;
  testsList.forEach(t => {
    let testIn = 0;
    let testOut = 0;
    (t.samples || [t]).forEach(sample => {
      (sample.steps || []).forEach(s => {
        testIn += s.tokens_in || 0;
        testOut += s.tokens_out || 0;
      });
    });
    if (testIn === 0 && t.tokens_in) testIn = t.tokens_in;
    if (testOut === 0 && t.tokens_out) testOut = t.tokens_out;
    grandTotalTokensIn += testIn;
    grandTotalTokensOut += testOut;
  });

  const completionTimeDisplay = totalTimeSec > 0
    ? `${Math.round(totalTimeSec / 60)} min`
    : 'N/A';

  document.title = `${modelName} x ${harness} | Evaluation Trace`;

  container.innerHTML = `
    <div class="summary-title-group">
      <h1>
        <span>${escapeHtml(modelName)}<span class="title-separator">x</span><span class="title-harness">${escapeHtml(harness)}</span></span>
      </h1>
      <div class="summary-meta-badges">
        <span class="badge">LLM: ${escapeHtml(llmDisplay)}</span>
        <span class="badge">Server: ${escapeHtml(llmServer)}</span>
        <span class="badge">Spec Decoding: ${escapeHtml(specDecoding)}</span>
        <span class="badge">Reasoning: ${escapeHtml(reasoning)}</span>
        <span class="badge">KV Cache: ${escapeHtml(kvQuant)}</span>
        ${contextDisplay ? `<span class="badge">Context: ${escapeHtml(contextDisplay)}</span>` : ''}
        <span class="badge">Harness: ${escapeHtml(harness)}${harnessVer ? ' ' + escapeHtml(harnessVer) : ''}</span>
        ${benchDate ? `<span class="badge">Test Date: ${escapeHtml(benchDate)}</span>` : ''}
      </div>
    </div>

    <div class="summary-kpi-grid">
      <div class="kpi-card">
        <span class="kpi-label">Intelligence</span>
        <span class="kpi-value" style="color: #16a34a;">${intelligence}</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-label">Completion Time</span>
        <span class="kpi-value" style="color: #2563eb;">${completionTimeDisplay}</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-label">Task Speed</span>
        <span class="kpi-value" style="color: var(--accent-orange, #f97316);">${taskSpeed}</span>
      </div>
      ${isRemote ? '' : `
      <div class="kpi-card">
        <span class="kpi-label">Intelligence Density</span>
        <span class="kpi-value">${intelDensity}</span>
      </div>`}
      <div class="kpi-card">
        <span class="kpi-label">${isRemote ? 'Run Cost' : 'RAM Requirement'}</span>
        <span class="kpi-value">${isRemote ? (costDisplay || 'N/A') : memGb}</span>
      </div>
      <div class="kpi-card kpi-card-split">
        <span class="kpi-label">Total Tokens</span>
        <div class="kpi-split-rows">
          <div class="kpi-split-row">
            <span class="kpi-split-arrow">↑</span>
            <span class="kpi-split-value">${formatTokensK(grandTotalTokensIn)}</span>
          </div>
          <div class="kpi-split-row">
            <span class="kpi-split-arrow">↓</span>
            <span class="kpi-split-value">${formatTokensK(grandTotalTokensOut)}</span>
          </div>
        </div>
      </div>
    </div>

    ${launchCfg ? `
      <div class="launch-config-box">
        <code>${escapeHtml(launchCfg)}</code>
      </div>
    ` : ''}
  `;
}

function formatScoreNumber(val) {
  if (val === undefined || val === null || isNaN(Number(val))) return '0';
  const num = Number(val);
  return Number.isInteger(num) ? num.toString() : parseFloat(num.toFixed(2)).toString();
}

function renderTestTabsAndTimeline(data, preferredTestKey) {
  const tabsContainer = document.getElementById('test-tabs-container');
  const testsObj = data.tests || {};
  const testKeys = Object.keys(testsObj);

  if (testKeys.length === 0) {
    document.getElementById('timeline-feed').innerHTML = `
      <div class="state-container">
        <p>No test step executions recorded in this trace.</p>
      </div>
    `;
    return;
  }

  activeTestKey = (preferredTestKey && testKeys.includes(preferredTestKey)) ? preferredTestKey : testKeys[0];

  // Render tab buttons
  tabsContainer.innerHTML = testKeys.map(key => {
    const tData = testsObj[key] || {};
    const baseLabel = tData.name || key;

    let earned = tData.earned_score;
    let max = tData.max_score;

    if (earned === undefined && data.test_results && data.test_results[key]) {
      earned = data.test_results[key].earned_score;
    }
    if (max === undefined && data.test_results && data.test_results[key]) {
      max = data.test_results[key].max_score;
    }

    if (earned === undefined && tData.steps) {
      earned = tData.steps.reduce((acc, s) => acc + (s.earned_score || 0), 0);
    }
    if (max === undefined && tData.steps) {
      max = tData.steps.reduce((acc, s) => acc + (s.max_score ?? s.point ?? 1), 0);
    }

    let label = baseLabel;
    if (tData.sample_count > 1) label += ` ×${tData.sample_count}`;
    if (earned !== undefined && max !== undefined) {
      label = `${label} (${formatScoreNumber(earned)}/${formatScoreNumber(max)})`;
    }

    return `
      <button class="test-tab-btn ${key === activeTestKey ? 'active' : ''}" data-key="${key}">
        ${escapeHtml(label)}
      </button>
    `;
  }).join('');

  tabsContainer.querySelectorAll('.test-tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      tabsContainer.querySelectorAll('.test-tab-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      activeTestKey = btn.getAttribute('data-key');
      activeSampleIndex = 0;
      renderTestStepsTimeline(testsObj[activeTestKey], 0);
    });
  });

  renderTestStepsTimeline(testsObj[activeTestKey], 0);
}

function renderCompactions(compactions) {
  if (!Array.isArray(compactions) || compactions.length === 0) return '';

  return `
    <div class="compaction-list">
      ${compactions.map((c, i) => `
        <details class="compaction-card" open>
          <summary class="compaction-summary-line">
            <span class="compaction-label">Compaction ${i + 1}</span>
            ${c.reason ? `<span class="compaction-reason">${escapeHtml(c.reason)}</span>` : ''}
          </summary>
          <pre class="compaction-output">${escapeHtml(c.summary || 'No summary captured')}</pre>
        </details>
      `).join('')}
    </div>
  `;
}

function renderTestStepsTimeline(testData, sampleIndex = 0) {
  const feed = document.getElementById('timeline-feed');
  if (!testData) {
    feed.innerHTML = `<div class="state-container"><p>Select a test suite above.</p></div>`;
    return;
  }

  const samples = Array.isArray(testData.samples) ? testData.samples : null;
  const sample = samples ? samples[Math.min(sampleIndex, samples.length - 1)] : testData;
  activeSampleIndex = samples ? Math.min(sampleIndex, samples.length - 1) : 0;

  const steps = sample.steps || [];
  const sampleNav = samples && samples.length > 1
    ? `<div class="sample-nav">
         <span class="sample-nav-label">Repeat:</span>
         ${samples.map((s, i) => `
           <button class="test-tab-btn sample-btn ${i === activeSampleIndex ? 'active' : ''}" data-sample="${i}">
             #${i + 1} · ${formatScoreNumber(s.earned_score)}/${formatScoreNumber(s.max_score)} · ${Math.round((Number(s.duration_seconds) || 0) / 60)}m
           </button>
         `).join('')}
       </div>`
    : '';

  if (steps.length === 0) {
    feed.innerHTML = sampleNav + `
      <div class="state-container">
        <p>No sequential steps found for this test.</p>
      </div>
    `;
    wireSampleNav(feed, testData);
    return;
  }

  const isolatedNote = sample.isolate_steps
    ? `<div class="isolation-note"><strong>${steps.length} isolated days.</strong> Each step starts with a fresh agent session and a clean workspace; no context or files carry over from the previous day.</div>`
    : '';

  feed.innerHTML = sampleNav + isolatedNote + steps.map((step, idx) => {
    const isPassed = step.evaluation ? step.evaluation.passed : (step.earned_score > 0);
    const usedHint = Boolean(step.used_hint);
    const scoreText = `${step.earned_score ?? 0} / ${step.max_score ?? step.point ?? 1} pts${usedHint && isPassed ? ' (50% Hint)' : ''}`;
    const durSec = step.duration_seconds !== undefined ? `${Math.round(Number(step.duration_seconds))}s` : '';
    const events = getStepEvents(step);
    const hasTools = events.some(e => e.type === 'tool');
    const hasReasoning = events.some(e => e.type === 'reasoning');
    const checks = (step.evaluation && step.evaluation.check_results) || [];

    const contextUsedPct = getStepContextUsedPct(step);
    const contextDisplay = (contextUsedPct !== null && contextUsedPct !== undefined && contextUsedPct > 0)
      ? `<span class="step-tokens">Context Used: ${Math.round(contextUsedPct)}%</span>`
      : '';
    const tokens = getStepTokens(step);
    const tokensInDisplay = `<span class="step-tokens">Tokens In: ${formatTokensK(tokens.in)}</span>`;
    const tokensOutDisplay = `<span class="step-tokens">Tokens Out: ${formatTokensK(tokens.out)}</span>`;
    const isCollapsed = currentViewMode === 'simple';

    const freshBadge = step.fresh_session
      ? `<span class="badge badge-context" title="Session ${escapeHtml(step.session_id || 'unknown')}">🧹 Fresh context</span>`
      : '';
    const contextDivider = step.fresh_session && idx > 0
      ? `<div class="context-divider" role="separator"><span>Context cleared — new session + clean workspace</span></div>`
      : '';

    let badgeHtml = '';
    if (isPassed) {
      if (usedHint) {
        badgeHtml = '<span class="badge badge-hint" style="background:#fef3c7; color:#b45309; border:1px solid #fde68a;">💡 Passed (Hint: 50%)</span>';
      } else {
        badgeHtml = '<span class="badge badge-success">✓ Passed</span>';
      }
    } else {
      badgeHtml = '<span class="badge badge-failed">✗ Failed</span>';
    }

    return `${contextDivider}
      <article class="step-card ${isPassed ? 'passed' : 'failed'} ${isCollapsed ? 'collapsed' : ''}" data-has-tool="${hasTools}" data-has-reasoning="${hasReasoning}" data-passed="${isPassed}">
        <!-- Step Header Bar -->
        <header class="step-header">
          <div class="step-header-left">
            <span class="step-number-tag">Step ${idx + 1}/${steps.length}</span>
            ${freshBadge}
            ${durSec ? `<span class="step-duration"><span class="step-clock-icon">⏱</span> ${durSec}</span>` : ''}
            ${tokensInDisplay}
            ${tokensOutDisplay}
            ${contextDisplay}
          </div>

          <div class="step-header-right">
            ${badgeHtml}
            <svg class="step-chevron" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <polyline points="6 9 12 15 18 9"></polyline>
            </svg>
          </div>
        </header>

        ${renderCompactions(step.compactions)}

        <!-- Step Body (3-Column Layout: Col 1 Icon, Col 2 Content, Col 3 Evaluation Results) -->
        <div class="step-body">
          <div class="step-columns-wrapper">
            <!-- Trace Stream (Col 1 Icons & Col 2 Content) -->
            <div class="step-trace-stream">
              <div class="trace-grid-table">
                <!-- 1. User Prompt Row -->
                <div class="grid-table-row row-user-prompt">
                  <div class="col-type">
                    <span class="type-pill pill-user" title="User Prompt">👤</span>
                  </div>
                  <div class="col-content">
                    <div class="content-text user-prompt-text">${escapeHtml(step.prompt || '')}</div>
                  </div>
                </div>

                <!-- 2. Chronological Events Stream (Thinking, Tools, Agent Responses) -->
                ${renderChronologicalEvents(step, currentViewMode)}
              </div>
            </div>

            <!-- Evaluation Results Sidebar (Col 3) -->
            <aside class="step-eval-column">
              <div class="step-eval-panel ${isPassed ? 'eval-panel-pass' : 'eval-panel-fail'}">
                <div class="eval-panel-header">
                  <div class="eval-panel-title">
                    <span class="eval-status-icon ${isPassed ? 'passed' : 'failed'}">${isPassed ? '✓' : '✗'}</span>
                    <span>Evaluation</span>
                  </div>
                  <span class="eval-score-badge ${isPassed ? 'badge-success' : 'badge-failed'}">
                    ${scoreText}
                  </span>
                </div>

                <div class="eval-panel-body">
                  ${step.evaluation && step.evaluation.aborted ? `
                    <div class="eval-abort-note">${escapeHtml(step.evaluation.aborted)}</div>
                  ` : ''}
                  ${checks.length > 0 ? `
                    <div class="eval-assertions-summary">
                      Procedural Assertions: <strong>${checks.filter(c => c.passed).length}/${checks.length} Passed</strong>
                    </div>
                    <div class="validation-items">
                      ${checks.map(c => `
                        <div class="assertion-item">
                          <span class="assertion-icon ${c.passed ? 'passed' : 'failed'}">${c.passed ? '✓' : '✗'}</span>
                          <span class="assertion-msg">${escapeHtml(c.message || '')}</span>
                        </div>
                      `).join('')}
                    </div>
                  ` : `
                    <div class="eval-empty-note">
                      ${isPassed ? 'All step criteria satisfied' : 'Step did not meet passing criteria'}
                    </div>
                  `}
                </div>
              </div>
            </aside>
          </div>
        </div>
      </article>
    `;
  }).join('');

  wireSampleNav(feed, testData);

  // Wire collapsible step headers
  document.querySelectorAll('.step-header').forEach(header => {
    header.addEventListener('click', () => {
      const card = header.closest('.step-card');
      card.classList.toggle('collapsed');
    });
  });
}

function wireSampleNav(feed, testData) {
  feed.querySelectorAll('.sample-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      renderTestStepsTimeline(testData, Number(btn.getAttribute('data-sample')));
    });
  });
}

function capitalize(str) {
  if (!str) return '';
  return str.charAt(0).toUpperCase() + str.slice(1);
}

/**
 * Extract normalized chronological event list for a step.
 * Uses step.events directly if rich/interspersed, or reconstructs chronological sequence from step.messages if needed.
 */
function getStepEvents(step) {
  const rawEvents = step.events || [];
  const messages = step.messages || [];

  // Check if events is lumped (e.g. single reasoning event followed by tools while messages has multi-turn history)
  const reasoningCount = rawEvents.filter(e => e.type === 'reasoning').length;
  const isLumped = (reasoningCount <= 1 && messages.length >= 2);

  if ((isLumped || rawEvents.length === 0) && messages.length > 0) {
    const toolResults = {};
    messages.forEach(msg => {
      const content = msg.content || [];
      if (Array.isArray(content)) {
        content.forEach(part => {
          if (part && part.type === 'toolResult') {
            const cid = part.toolCallId;
            if (cid) {
              let textOut = '';
              (part.content || []).forEach(c => {
                if (c && c.type === 'text') textOut += c.text || '';
              });
              toolResults[cid] = {
                output: textOut,
                isError: Boolean(part.isError)
              };
            }
          }
        });
      }
    });

    const reconstructed = [];
    messages.forEach(msg => {
      const role = msg.role;
      const content = msg.content;
      if (typeof content === 'string') {
        if (content.trim()) {
          if (role === 'assistant') {
            reconstructed.push({ type: 'response', content: content.trim() });
          } else if (role === 'user') {
            reconstructed.push({ type: 'user', content: content.trim() });
          }
        }
      } else if (Array.isArray(content)) {
        content.forEach(part => {
          if (!part) return;
          if (part.type === 'thinking' && part.thinking && part.thinking.trim()) {
            reconstructed.push({ type: 'reasoning', content: part.thinking.trim() });
          } else if (part.type === 'text' && part.text && part.text.trim()) {
            if (role === 'assistant') {
              reconstructed.push({ type: 'response', content: part.text.trim() });
            } else if (role === 'user') {
              reconstructed.push({ type: 'user', content: part.text.trim() });
            }
          } else if (part.type === 'toolCall') {
            const cid = part.id;
            const res = toolResults[cid] || {};
            const tc = {
              tool: part.name || 'tool',
              call_id: cid,
              input: part.arguments,
              output: res.output || '',
              status: res.isError ? 'error' : 'completed',
              exit_code: res.isError ? 1 : 0
            };
            reconstructed.push({ type: 'tool', data: tc });
          }
        });
      }
    });

    if (reconstructed.length > 0) {
      return reconstructed;
    }
  }

  return rawEvents;
}

/**
 * Renders events in exact chronological sequence across the 2-column layout.
 */
function renderChronologicalEvents(step, viewMode = 'simple') {
  const events = getStepEvents(step);

  if (viewMode === 'simple') {
    const htmlParts = [];
    let currentChips = [];
    let currentResponse = null;
    let isFirstUserSkipped = false;

    const flushSegment = () => {
      if (currentChips.length > 0) {
        htmlParts.push(`
          <div class="grid-table-row row-breadcrumbs">
            <div class="col-type">
              <span class="type-pill pill-tool" title="Execution Flow">⚙️</span>
            </div>
            <div class="col-content">
              <div class="execution-breadcrumb-trail">${currentChips.join('')}</div>
            </div>
          </div>
        `);
        currentChips = [];
      }
      if (currentResponse) {
        htmlParts.push(`
          <div class="grid-table-row row-response">
            <div class="col-type">
              <span class="type-pill pill-response" title="Agent Response">💬</span>
            </div>
            <div class="col-content">
              <div class="response-text">${escapeHtml(currentResponse)}</div>
            </div>
          </div>
        `);
        currentResponse = null;
      }
    };

    events.forEach(ev => {
      if (ev.type === 'user' || ev.type === 'user_prompt') {
        const uContent = (ev.content || '').trim();
        // If this is an exact duplicate of the initial prompt at the start of the step, skip to avoid repeating the header prompt
        if (!isFirstUserSkipped && uContent === (step.prompt || '').trim()) {
          isFirstUserSkipped = true;
          return;
        }

        // Flush previous segment's tools/thinking and response before rendering the user prompt
        flushSegment();

        htmlParts.push(`
          <div class="grid-table-row row-user-prompt row-user-injected">
            <div class="col-type">
              <span class="type-pill pill-user" title="User Message">👤</span>
            </div>
            <div class="col-content">
              <div class="content-text user-prompt-text">${escapeHtml(ev.content || '')}</div>
            </div>
          </div>
        `);
      } else if (ev.type === 'reasoning') {
        currentChips.push('<span class="breadcrumb-chip chip-thinking">Thinking</span>');
      } else if (ev.type === 'tool') {
        const tc = ev.data || {};
        currentChips.push(`<span class="breadcrumb-chip chip-tool">Tool: ${escapeHtml(capitalize(tc.tool || 'tool'))}</span>`);
      } else if (ev.type === 'response') {
        if (ev.content && ev.content.trim()) {
          currentResponse = ev.content;
        }
      }
    });

    flushSegment();

    return htmlParts.join('');
  }

  // Full View Mode: Render each event in exact sequential order
  let isFirstUserSkipped = false;
  return events.map(ev => {
    if (ev.type === 'user' || ev.type === 'user_prompt') {
      // If this is an exact duplicate of the initial prompt at the very beginning, skip to avoid repeating the header prompt
      if (!isFirstUserSkipped && ev.content && ev.content.trim() === (step.prompt || '').trim()) {
        isFirstUserSkipped = true;
        return '';
      }
      return `
        <div class="grid-table-row row-user-prompt row-user-injected">
          <div class="col-type">
            <span class="type-pill pill-user" title="User Message">👤</span>
          </div>
          <div class="col-content">
            <div class="content-text user-prompt-text">${escapeHtml(ev.content || '')}</div>
          </div>
        </div>
      `;
    }

    if (ev.type === 'reasoning') {
      return `
        <div class="grid-table-row row-thinking">
          <div class="col-type">
            <span class="type-pill pill-thinking" title="Model Thinking">🧠</span>
          </div>
          <div class="col-content">
            <div class="stack-block block-thinking is-only">
              <span class="thinking-badge-corner">Thinking</span>
              <div class="reasoning-stream">${escapeHtml(ev.content || '')}</div>
            </div>
          </div>
        </div>
      `;
    }

    if (ev.type === 'tool') {
      const tc = ev.data || {};
      return `
        <div class="grid-table-row row-tool">
          <div class="col-type">
            <span class="type-pill pill-tool" title="Tool Execution">⚙️</span>
          </div>
          <div class="col-content">
            <div class="stack-block block-tool is-only">
              <span class="tool-badge-corner">Tool: ${escapeHtml(tc.tool || 'tool')}</span>
              <pre class="tool-code-preview"><code>${escapeHtml(formatToolInputOutput(tc))}</code></pre>
            </div>
          </div>
        </div>
      `;
    }

    if (ev.type === 'response') {
      return `
        <div class="grid-table-row row-response">
          <div class="col-type">
            <span class="type-pill pill-response" title="Assistant Response">💬</span>
          </div>
          <div class="col-content">
            <div class="response-text">${escapeHtml(ev.content || '')}</div>
          </div>
        </div>
      `;
    }

    return '';
  }).join('');
}

function formatToolInputOutput(tc) {
  let out = '';
  if (tc.input) {
    out += `Input:\n${typeof tc.input === 'string' ? tc.input : JSON.stringify(tc.input, null, 2)}\n`;
  }
  if (tc.output) {
    out += `\nOutput:\n${typeof tc.output === 'string' ? tc.output : JSON.stringify(tc.output, null, 2)}`;
  }
  return out.trim() || 'Executed';
}


function getStepTokens(step) {
  return { in: step.tokens_in || 0, out: step.tokens_out || 0 };
}

function formatTokensK(count) {
  const num = Number(count) || 0;
  if (num <= 0) return '0K';
  const k = Math.round(num / 1000);
  return `${Math.max(1, k).toLocaleString()}K`;
}

function getStepContextUsedPct(step) {
  if (step && step.context_used_pct !== undefined && step.context_used_pct !== null) {
    return Number(step.context_used_pct);
  }
  return null;
}

function escapeHtml(str) {
  if (!str) return '';
  return String(str).replace(/[&<>"']/g, function (m) {
    return {
      '&': '&amp;',
      '<': '&lt;',
      '>': '&gt;',
      '"': '&quot;',
      "'": '&#039;'
    }[m];
  });
}

