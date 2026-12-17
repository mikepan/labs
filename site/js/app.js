// Pixelary Labs Agentic Benchmark App (Vanilla JS + ECharts)

document.addEventListener('DOMContentLoaded', () => {
  const isDev = window.location.hostname === 'localhost' ||
    window.location.hostname === '127.0.0.1' ||
    window.location.hostname === '::1' ||
    window.location.hostname === '0.0.0.0' ||
    window.location.port === '8085' ||
    window.location.search.includes('dev=true');

  const jsonUrl = isDev ? `./results/benchmark-data.json?t=${Date.now()}` : './results/benchmark-data.json';
  const fetchOptions = isDev ? { cache: 'no-store', headers: { 'Pragma': 'no-cache', 'Cache-Control': 'no-cache' } } : {};

  fetch(jsonUrl, fetchOptions)
    .then(response => {
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }
      return response.json();
    })
    .then(data => {
      initDashboard(data);
    })
    .catch(error => {
      handleFetchError(error);
    });
});

/**
 * Extracts and normalizes benchmark evaluation metrics for a single evaluation record.
 */
function extractEvalMetrics(e) {
  if (!e) return {};

  const testsObj = e.test_results || {};
  const tests = Object.values(testsObj);

  const totalTimeSec = Number(e.wall_time_sec) || 0;
  const timeMin = Math.round(totalTimeSec / 60);

  const totalTokensIn = tests.reduce((acc, t) => acc + (Number(t.tokens_in) || 0), 0) || (Number(e.tokens_in) || 0);
  const totalTokensOut = tests.reduce((acc, t) => acc + (Number(t.tokens_out) || 0), 0) || (Number(e.tokens_out) || 0);

  const runMemGb = Number(e.memory_gb || 0);

  return {
    raw: e,
    evalId: e.eval_id || '',
    tests,
    intelligence: e.intelligence ?? 0,
    timeMin,
    totalTimeSec,
    tokensIn: totalTokensIn,
    tokensOut: totalTokensOut,
    runMemGb,
    memoryGb: Math.round(runMemGb),
    modelName: e.name || '',
    company: e.company || '',
    baseModel: e.base_model || e.name || '',
    kvQuant: e.kv_quant || '',
    llmServer: e.llm_server || '',
    speculativeDecoding: e.speculative_decoding || 'off',
    reasoning: e.reasoning || 'off',
    harnessName: e.harness || '',
    taskSpeed: e.task_speed ?? 0,
    intelligenceDensity: e.intelligence_density ?? 0,
    costUsd: e.cost_usd !== undefined && e.cost_usd !== null ? Number(e.cost_usd) : null
  };
}

/**
 * The benchmark suite is the union of every test present in the dataset. A run
 * that lacks any of those tests cannot be compared with one that has them all.
 */
function annotateSuiteCoverage(evaluations) {
  const suite = new Set();
  evaluations.forEach(e => Object.keys(e.test_results || {}).forEach(test => suite.add(test)));
  const suiteTests = Array.from(suite).sort();

  return {
    suiteTests,
    evaluations: evaluations.map(e => {
      const present = Object.keys(e.test_results || {});
      const missing = suiteTests.filter(test => !present.includes(test));
      return {
        ...e,
        _coverage: { completed: present.length, total: suiteTests.length, missing }
      };
    })
  };
}

function renderSuiteNote(suiteTests, completeCount, partialEvaluations) {
  const note = document.getElementById('suite-note');
  if (!note) return;
  if (partialEvaluations.length === 0) {
    note.hidden = true;
    note.innerHTML = '';
    return;
  }

  const items = partialEvaluations.slice(0, 6).map(e => {
    const trace = e.eval_id ? ` <a href="./trace.html?eval_id=${encodeURIComponent(e.eval_id)}">trace</a>` : '';
    return `<span class="suite-note-item"><strong>${escapeHtml(e.name)}</strong> · ${escapeHtml(e.harness)} — missing ${escapeHtml(e._coverage.missing.join(', '))}${trace}</span>`;
  });
  const extra = partialEvaluations.length > items.length
    ? `<span class="suite-note-item">+${partialEvaluations.length - items.length} more</span>`
    : '';

  note.hidden = false;
  const completeLabel = completeCount === 1 ? 'run that covers' : 'runs that cover';
  const partialLabel = partialEvaluations.length === 1 ? 'run is' : 'runs are';
  note.innerHTML = `
    <strong>Ranking ${completeCount} ${completeLabel} the full ${suiteTests.length}-test suite.</strong>
    ${partialEvaluations.length} ${partialLabel} still in progress and not ranked:
    ${items.join('')}${extra}
  `;
}

function initDashboard(data) {
  const annotated = annotateSuiteCoverage(Array.isArray(data.evaluations) ? data.evaluations : []);
  const suiteTests = annotated.suiteTests;
  const completeEvaluations = annotated.evaluations.filter(e => e._coverage.missing.length === 0);
  const partialEvaluations = annotated.evaluations.filter(e => e._coverage.missing.length > 0);
  const evaluations = completeEvaluations;

  renderSuiteNote(suiteTests, completeEvaluations.length, partialEvaluations);

  const models = evaluations.map(e => {
    const m = extractEvalMetrics(e);
    return {
      eval_id: m.evalId,
      name: m.modelName,
      family: m.company,
      base_model: m.baseModel,
      kv_quant: m.kvQuant,
      memory_gb: m.memoryGb,
      intelligence: m.intelligence,
      task_speed: m.taskSpeed,
      intelligence_density: m.intelligenceDensity,
      llm_server: m.llmServer,
      speculative_decoding: m.speculativeDecoding,
      harness_name: m.harnessName,
      reasoning: m.reasoning,
      tokens_in: m.tokensIn,
      tokens_out: m.tokensOut,
      test_results: e.test_results
    };
  });

  let currentScatterView = 'time';
  let currentWeightsMode = 'open';
  let currentScatterAggregate = 'average';
  let currentModelMetric = 'intelligence';

  renderTopScatterChart(evaluations, currentScatterView, currentWeightsMode, currentScatterAggregate);
  renderModelComparisonChart(evaluations, currentModelMetric);
  renderReasoningComparisonChart(evaluations);
  renderHarnessCharts(evaluations);
  renderLeaderboard(models);

  // Bind the three-way metric toggle on the model comparison card.
  const modelMetricToggle = document.getElementById('model-metric-toggle');
  if (modelMetricToggle) {
    modelMetricToggle.addEventListener('click', (e) => {
      const btn = e.target.closest('.toggle-btn');
      if (!btn) return;

      const metric = btn.getAttribute('data-metric');
      if (!metric || metric === currentModelMetric) return;

      currentModelMetric = metric;
      modelMetricToggle.querySelectorAll('.toggle-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      renderModelComparisonChart(evaluations, currentModelMetric);
    });
  }

  // Bind toggle buttons for Top Scatter Chart (Time View vs Size View)
  const viewToggleGroup = document.getElementById('scatter-view-toggle') || document.getElementById('scatter-toggle-group');
  if (viewToggleGroup) {
    viewToggleGroup.addEventListener('click', (e) => {
      const btn = e.target.closest('.toggle-btn');
      if (!btn) return;

      const view = btn.getAttribute('data-view');
      if (!view || view === currentScatterView) return;

      currentScatterView = view;
      viewToggleGroup.querySelectorAll('.toggle-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');

      renderTopScatterChart(evaluations, currentScatterView, currentWeightsMode, currentScatterAggregate);
    });
  }

  // Bind toggle buttons for weight availability (Open, Closed, All)
  const weightsToggleGroup = document.getElementById('scatter-weights-toggle');
  if (weightsToggleGroup) {
    weightsToggleGroup.addEventListener('click', (e) => {
      const btn = e.target.closest('.toggle-btn');
      if (!btn) return;

      const weightsMode = btn.getAttribute('data-weights');
      if (!weightsMode || weightsMode === currentWeightsMode) return;

      currentWeightsMode = weightsMode;
      weightsToggleGroup.querySelectorAll('.toggle-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');

      renderTopScatterChart(evaluations, currentScatterView, currentWeightsMode, currentScatterAggregate);
    });
  }

  // Bind toggle for averaging runs per model + reasoning vs showing all runs
  const aggregateToggleGroup = document.getElementById('scatter-aggregate-toggle');
  if (aggregateToggleGroup) {
    aggregateToggleGroup.addEventListener('click', (e) => {
      const btn = e.target.closest('.toggle-btn');
      if (!btn) return;

      const aggregateMode = btn.getAttribute('data-aggregate');
      if (!aggregateMode || aggregateMode === currentScatterAggregate) return;

      currentScatterAggregate = aggregateMode;
      aggregateToggleGroup.querySelectorAll('.toggle-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');

      renderTopScatterChart(evaluations, currentScatterView, currentWeightsMode, currentScatterAggregate);
    });
  }
}

function handleFetchError(error) {
  console.error('Failed to load benchmark data:', error);

  const errorHtml = `
    <div class="data-error-state">
      <h4 class="data-error-title">Unable to Load Benchmark Dataset</h4>
    </div>
  `;

  ['chart-top-scatter', 'chart-model-metric', 'chart-model-reasoning', 'chart-harness-intelligence', 'chart-harness-usage'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.innerHTML = errorHtml;
  });

  const tbody = document.getElementById('leaderboard-body');
  if (tbody) {
    tbody.innerHTML = `
      <tr class="table-error-row">
        <td colspan="7">
          <div class="data-error-state" style="min-height: auto; padding: 2rem 1rem;">
            <h4 class="data-error-title">Leaderboard Data Unavailable</h4>
          </div>
        </td>
      </tr>
    `;
  }
}

function getOrCreateChart(chartEl) {
  if (!chartEl) return null;
  let chart = echarts.getInstanceByDom(chartEl);
  if (!chart) {
    chart = echarts.init(chartEl);
    if (typeof ResizeObserver !== 'undefined') {
      const ro = new ResizeObserver(() => {
        chart.resize({ animation: { duration: 0 } });
        if (typeof chartEl._relayout === 'function') chartEl._relayout();
      });
      ro.observe(chartEl);
      chartEl._resizeObserver = ro;
    } else {
      window.addEventListener('resize', () => {
        chart.resize({ animation: { duration: 0 } });
        if (typeof chartEl._relayout === 'function') chartEl._relayout();
      });
    }
  }
  return chart;
}

/**
 * Charts switch to their mobile layout when the container is too narrow for
 * side legends and rotated labels.
 */
function isNarrowChart(chartEl, maxWidth = 620) {
  return Boolean(chartEl) && chartEl.clientWidth > 0 && chartEl.clientWidth < maxWidth;
}

function formatChartModelLabel(name) {
  if (!name || typeof name !== 'string') return '';

  // Match the right-most parameter size / architecture boundary e.g. "26B-", "A4B-", "70B-"
  const matches = [...name.matchAll(/(?:\d+|[A-Z]\d+)[Bb]-/g)];
  if (matches.length > 0) {
    const lastMatch = matches[matches.length - 1];
    const splitIdx = lastMatch.index + lastMatch[0].length;
    return name.slice(0, splitIdx) + '\n' + name.slice(splitIdx);
  }

  // Fallback: find any last "B-" or "b-"
  const lastB = Math.max(name.lastIndexOf('B-'), name.lastIndexOf('b-'));
  if (lastB !== -1) {
    return name.slice(0, lastB + 2) + '\n' + name.slice(lastB + 2);
  }

  // Fallback: for long names (> 16 chars), split near the middle hyphen or space
  if (name.length > 16) {
    const mid = Math.floor(name.length / 2);
    let bestIdx = -1;
    let minDiff = Infinity;
    for (let i = 0; i < name.length; i++) {
      if (name[i] === '-' || name[i] === '_' || name[i] === ' ') {
        const diff = Math.abs(i - mid);
        if (diff < minDiff) {
          minDiff = diff;
          bestIdx = i;
        }
      }
    }
    if (bestIdx !== -1) {
      return name.slice(0, bestIdx + 1) + '\n' + name.slice(bestIdx + 1);
    }
  }

  return name;
}

const MODEL_METRICS = {
  intelligence: {
    title: 'Model Intelligence',
    description: 'Average intelligence for each model across all reasoning efforts and harnesses.',
    tooltipLabel: 'Average Intelligence',
    value: row => row.intelligence,
    formatValue: value => `${value.toFixed(1)}%`,
    axisLabel: value => `${value}%`,
    labelText: value => `${value.toFixed(1)}%`,
    gradient: ['#2563eb', '#93c5fd'],
    hoverColor: '#1d4ed8'
  },
  speed: {
    title: 'Model Speed',
    description: 'Completion-weighted speed: failed tasks drag the rate down, so a fast model that fails cannot outrank a slower model that solves.',
    tooltipLabel: 'Average Speed',
    value: row => row.taskSpeed,
    formatValue: value => `${value.toFixed(1)} tasks/hr`,
    axisLabel: value => `${value}`,
    labelText: value => value.toFixed(1),
    gradient: ['#ea580c', '#fb923c'],
    hoverColor: '#c2410c'
  },
  memory: {
    title: 'Model Memory Use',
    description: 'Memory use includes model weights, runtime overhead, and the KV cache reserved by vLLM. We reserve enough KV cache for 4 times the model\'s full context length (4× full context — e.g. 4 × 262,144 = 1,048,576 tokens).',
    tooltipLabel: 'Average Memory Use',
    value: row => row.memoryGb,
    formatValue: value => `${value.toFixed(1)} GB`,
    axisLabel: value => `${value} GB`,
    labelText: value => value.toFixed(1),
    gradient: ['#059669', '#34d399'],
    hoverColor: '#047857'
  }
};

function renderModelComparisonChart(evaluations, metric = 'intelligence') {
  const chartEl = document.getElementById('chart-model-metric');
  const chart = getOrCreateChart(chartEl);
  if (!chart) return;

  const config = MODEL_METRICS[metric];
  const titleEl = document.getElementById('model-metric-title');
  const descEl = document.getElementById('model-metric-desc');
  if (titleEl) titleEl.textContent = config.title;
  if (descEl) descEl.textContent = config.description;

  const groups = new Map();
  evaluations.map(extractEvalMetrics).forEach(m => {
    const name = m.baseModel || m.modelName;
    if (!groups.has(name)) groups.set(name, []);
    groups.get(name).push(m);
  });

  const rows = Array.from(groups, ([name, runs]) => ({
    name,
    intelligence: runs.reduce((sum, m) => sum + m.intelligence, 0) / runs.length,
    taskSpeed: runs.reduce((sum, m) => sum + m.taskSpeed, 0) / runs.length,
    memoryGb: runs.reduce((sum, m) => sum + m.runMemGb, 0) / runs.length,
    runCount: runs.length,
    harnesses: [...new Set(runs.map(m => m.harnessName).filter(Boolean))],
    reasonings: [...new Set(runs.map(m => m.reasoning).filter(Boolean))]
  })).filter(row => metric !== 'memory' || row.memoryGb > 0)
    .sort((a, b) => config.value(b) - config.value(a) || a.name.localeCompare(b.name, undefined, { numeric: true }));

  const isNarrow = isNarrowChart(chartEl, 450);
  const labels = rows.map(row => row.name);
  const values = rows.map(row => Number(config.value(row).toFixed(1)));
  const axisMax = getScatterAxisMax(Math.max(0, ...values));

  const option = {
    backgroundColor: 'transparent',
    tooltip: {
      trigger: 'axis',
      confine: true,
      backgroundColor: 'rgba(255, 255, 255, 0.96)',
      borderColor: '#e2e8f0',
      shadowColor: 'rgba(0, 0, 0, 0.08)',
      shadowBlur: 12,
      textStyle: { color: '#0f172a', fontFamily: 'system-ui, -apple-system, sans-serif' },
      formatter: (params) => {
        const row = rows[params[0].dataIndex];
        return `
          <div class="model-tip">
            <div class="model-tip-name">${escapeHtml(row.name)}</div>
            <div class="model-tip-row">
              <span class="model-tip-key">${config.tooltipLabel}</span>
              <span class="model-tip-leader"></span>
              <span class="model-tip-value">${config.formatValue(config.value(row))}</span>
            </div>
            <div class="model-tip-row">
              <span class="model-tip-key">Runs</span>
              <span class="model-tip-leader"></span>
              <span class="model-tip-value">${row.runCount}</span>
            </div>
            <div class="model-tip-config">
              <span class="model-tip-config-key">Harnesses</span>
              <span class="model-tip-config-value">${escapeHtml(row.harnesses.join(', ') || '—')}</span>
            </div>
            <div class="model-tip-config">
              <span class="model-tip-config-key">Reasoning</span>
              <span class="model-tip-config-value">${escapeHtml(row.reasonings.join(', ') || '—')}</span>
            </div>
          </div>
        `;
      }
    },
    grid: { left: 4, right: 52, top: 10, bottom: 6, containLabel: true },
    xAxis: {
      type: 'value',
      max: axisMax,
      splitNumber: 4,
      axisLine: { show: false },
      axisTick: { show: false },
      splitLine: { lineStyle: { color: '#f1f5f9' } },
      axisLabel: {
        color: '#94a3b8',
        fontFamily: 'system-ui, -apple-system, sans-serif',
        fontSize: isNarrow ? 10 : 11,
        formatter: config.axisLabel
      }
    },
    yAxis: {
      type: 'category',
      data: labels,
      inverse: true,
      axisLine: { show: false },
      axisTick: { show: false },
      axisLabel: {
        color: '#64748b',
        fontFamily: 'system-ui, -apple-system, sans-serif',
        interval: 0,
        fontSize: isNarrow ? 9 : 10,
        lineHeight: isNarrow ? 11 : 12,
        width: isNarrow ? 170 : 190,
        overflow: 'break',
        formatter: (value) => formatChartModelLabel(value)
      }
    },
    series: [{
      name: config.tooltipLabel,
      type: 'bar',
      data: values,
      itemStyle: {
        color: new echarts.graphic.LinearGradient(1, 0, 0, 0, [
          { offset: 0, color: config.gradient[0] },
          { offset: 1, color: config.gradient[1] }
        ]),
        borderRadius: [0, 6, 6, 0]
      },
      barWidth: isNarrow ? 14 : 16,
      label: {
        show: true,
        position: 'right',
        color: '#64748b',
        fontFamily: 'system-ui, -apple-system, sans-serif',
        fontSize: isNarrow ? 9 : 10,
        formatter: (params) => config.labelText(Number(params.value))
      },
      emphasis: { itemStyle: { color: config.hoverColor } }
    }]
  };

  chart.setOption(option, true);
  chartEl._relayout = () => {
    if (isNarrowChart(chartEl, 450) !== isNarrow) {
      renderModelComparisonChart(evaluations, metric);
    }
  };
  chart.off('click');
}

function renderReasoningComparisonChart(evaluations) {
  const chartEl = document.getElementById('chart-model-reasoning');
  const chart = getOrCreateChart(chartEl);
  if (!chart) return;
  const legendEl = document.getElementById('chart-reasoning-legend');

  const grouped = new Map();
  evaluations.map(extractEvalMetrics).forEach(m => {
    const model = m.baseModel || m.modelName;
    if (!grouped.has(model)) grouped.set(model, new Map());
    const levels = grouped.get(model);
    if (!levels.has(m.reasoning)) levels.set(m.reasoning, { total: 0, count: 0 });
    const entry = levels.get(m.reasoning);
    entry.total += m.intelligence;
    entry.count += 1;
  });

  const rows = Array.from(grouped, ([name, levelsMap]) => {
    const levels = Array.from(levelsMap, ([reasoning, stats]) => ({
      reasoning,
      score: stats.total / stats.count
    })).sort((a, b) => a.score - b.score);
    return {
      name,
      levels,
      maxScore: Math.max(...levels.map(level => level.score))
    };
  }).sort((a, b) => b.maxScore - a.maxScore || a.name.localeCompare(b.name, undefined, { numeric: true }));

  const isNarrow = isNarrowChart(chartEl, 450);
  const maxLevels = Math.max(0, ...rows.map(row => row.levels.length));
  const reasoningLabels = [...new Set(rows.flatMap(row => row.levels.map(level => level.reasoning)))]
    .sort((a, b) => {
      const aIndex = REASONING_STYLES.findIndex(style => style.label === getReasoningGroup(a));
      const bIndex = REASONING_STYLES.findIndex(style => style.label === getReasoningGroup(b));
      return aIndex - bIndex || a.localeCompare(b);
    });

  const series = Array.from({ length: maxLevels }, (_, rank) => ({
    name: `Reasoning rank ${rank + 1}`,
    type: 'bar',
    stack: 'reasoning',
    barWidth: isNarrow ? 14 : 16,
    data: rows.map(row => {
      const level = row.levels[rank];
      if (!level) return 0;
      const previousScore = rank === 0 ? 0 : row.levels[rank - 1].score;
      return {
        value: Number((level.score - previousScore).toFixed(1)),
        itemStyle: { color: getReasoningStyle(level.reasoning).color },
        reasoning: level.reasoning,
        score: level.score
      };
    }),
    label: {
      show: true,
      position: 'right',
      color: '#64748b',
      fontFamily: 'system-ui, -apple-system, sans-serif',
      fontSize: isNarrow ? 9 : 10,
      formatter: (params) => {
        const row = rows[params.dataIndex];
        if (row.levels.length - 1 !== rank) return '';
        return `${row.maxScore.toFixed(1)}%`;
      }
    }
  }));

  const option = {
    backgroundColor: 'transparent',
    tooltip: {
      trigger: 'axis',
      confine: true,
      backgroundColor: 'rgba(255, 255, 255, 0.96)',
      borderColor: '#e2e8f0',
      shadowColor: 'rgba(0, 0, 0, 0.08)',
      shadowBlur: 12,
      textStyle: { color: '#0f172a', fontFamily: 'system-ui, -apple-system, sans-serif' },
      formatter: (params) => {
        const row = rows[params[0].dataIndex];
        const levelRows = row.levels.map((level, index) => {
          const previousScore = index === 0 ? 0 : row.levels[index - 1].score;
          const delta = level.score - previousScore;
          const deltaText = index === 0 ? '' : ` (+${delta.toFixed(1)})`;
          return `
            <div class="model-tip-row">
              <span class="model-tip-key">
                <span class="legend-dot" style="display:inline-block; background:${getReasoningStyle(level.reasoning).color}; margin-right:6px;"></span>
                ${escapeHtml(level.reasoning)}
              </span>
              <span class="model-tip-leader"></span>
              <span class="model-tip-value">${level.score.toFixed(1)}%${deltaText}</span>
            </div>
          `;
        }).join('');
        return `
          <div class="model-tip">
            <div class="model-tip-name">${escapeHtml(row.name)}</div>
            ${levelRows}
          </div>
        `;
      }
    },
    grid: { left: 4, right: 52, top: 10, bottom: 34, containLabel: true },
    xAxis: {
      type: 'value',
      name: 'Intelligence',
      min: 0,
      max: 100,
      splitNumber: 4,
      nameLocation: 'middle',
      nameGap: 26,
      nameTextStyle: {
        color: '#94a3b8',
        fontFamily: 'system-ui, -apple-system, sans-serif',
        fontSize: isNarrow ? 11 : 12
      },
      axisLine: { show: false },
      axisTick: { show: false },
      splitLine: { lineStyle: { color: '#f1f5f9' } },
      axisLabel: {
        color: '#94a3b8',
        fontFamily: 'system-ui, -apple-system, sans-serif',
        fontSize: isNarrow ? 10 : 11,
        formatter: '{value}%'
      }
    },
    yAxis: {
      type: 'category',
      data: rows.map(row => row.name),
      inverse: true,
      axisLine: { show: false },
      axisTick: { show: false },
      axisLabel: {
        color: '#64748b',
        fontFamily: 'system-ui, -apple-system, sans-serif',
        interval: 0,
        fontSize: isNarrow ? 9 : 10,
        lineHeight: isNarrow ? 11 : 12,
        width: isNarrow ? 170 : 190,
        overflow: 'break',
        formatter: (value) => formatChartModelLabel(value)
      }
    },
    series
  };

  chart.setOption(option, true);

  if (legendEl) {
    legendEl.innerHTML = reasoningLabels.map(reasoning => `
      <span class="legend-chip">
        <span class="legend-dot" style="background:${getReasoningStyle(reasoning).color};"></span>
        <span>${escapeHtml(reasoning)}</span>
      </span>
    `).join('');
  }

  chartEl._relayout = () => {
    if (isNarrowChart(chartEl, 450) !== isNarrow) {
      renderReasoningComparisonChart(evaluations);
    }
  };
  chart.off('click');
}

/**
 * Renders harness comparison charts:
 * 1. Average intelligence per harness across all models
 * 2. Total wall-clock time and weighted token usage per harness
 */
function renderHarnessCharts(evaluations) {
  const harnessStats = {};

  evaluations.forEach(e => {
    const metrics = extractEvalMetrics(e);
    let rawHarness = (e.harness || '').trim();
    let normHarness = rawHarness;
    const lower = rawHarness.toLowerCase();
    if (lower.includes('freehand')) {
      normHarness = 'freehand';
    } else if (lower.includes('pi') && !lower.includes('opencode')) {
      normHarness = 'pi';
    } else if (lower.includes('opencode')) {
      normHarness = 'opencode cli';
    } else if (!normHarness) {
      normHarness = 'other';
    }

    if (!harnessStats[normHarness]) {
      harnessStats[normHarness] = {
        name: normHarness,
        intelligenceTotal: 0,
        evalCount: 0,
        totalTimeSec: 0,
        weightedTokens: 0
      };
    }

    harnessStats[normHarness].evalCount += 1;
    harnessStats[normHarness].intelligenceTotal += Number(e.intelligence || 0);
    harnessStats[normHarness].totalTimeSec += Number(e.wall_time_sec || 0);
    harnessStats[normHarness].weightedTokens += metrics.tokensOut + metrics.tokensIn * 0.1;
  });

  const harnessList = Object.values(harnessStats)
    .map(h => ({
      ...h,
      intelligence: h.evalCount > 0 ? h.intelligenceTotal / h.evalCount : 0
    }))
    .sort((a, b) => b.intelligence - a.intelligence || a.name.localeCompare(b.name));
  if (harnessList.length === 0) return;

  const isNarrow = isNarrowChart(document.getElementById('chart-harness-intelligence'), 450);

  // Distinct branded colors for harnesses
  const harnessColors = {
    'pi': '#f97316',          // Warm vibrant orange
    'opencode cli': '#0284c7', // Modern electric cyan / blue
    'freehand': '#7c3aed'     // Violet
  };

  function getColor(harnessName) {
    return harnessColors[harnessName] || stringToColor(harnessName);
  }

  // 1. Average Intelligence by Harness Bar Chart
  const intelligenceChartEl = document.getElementById('chart-harness-intelligence');
  const intelligenceChart = getOrCreateChart(intelligenceChartEl);
  if (intelligenceChart) {
    const intelligenceOption = {
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        confine: true,
        backgroundColor: 'rgba(255, 255, 255, 0.96)',
        borderColor: '#e2e8f0',
        shadowBlur: 12,
        shadowColor: 'rgba(0, 0, 0, 0.08)',
        textStyle: { color: '#0f172a', fontFamily: 'system-ui, -apple-system, sans-serif' },
        formatter: (params) => {
          const harness = harnessList[params[0].dataIndex];
          return `
            <div class="model-tip">
              <div class="model-tip-name">${escapeHtml(harness.name)}</div>
              <div class="model-tip-row">
                <span class="model-tip-key">Average Intelligence</span>
                <span class="model-tip-leader"></span>
                <span class="model-tip-value">${harness.intelligence.toFixed(1)}%</span>
              </div>
              <div class="model-tip-row">
                <span class="model-tip-key">Runs</span>
                <span class="model-tip-leader"></span>
                <span class="model-tip-value">${harness.evalCount}</span>
              </div>
            </div>
          `;
        }
      },
      grid: { left: 4, right: 4, top: 10, bottom: 6, containLabel: true },
      xAxis: {
        type: 'category',
        data: harnessList.map(h => h.name),
        axisLine: { lineStyle: { color: '#cbd5e1' } },
        axisTick: { show: false },
        axisLabel: {
          color: '#64748b',
          fontFamily: 'system-ui, -apple-system, sans-serif',
          interval: 0,
          fontSize: isNarrow ? 9 : 11
        }
      },
      yAxis: {
        type: 'value',
        min: 0,
        max: 100,
        splitNumber: 4,
        axisLine: { show: false },
        axisTick: { show: false },
        splitLine: { lineStyle: { color: '#f1f5f9' } },
        axisLabel: {
          color: '#94a3b8',
          fontFamily: 'system-ui, -apple-system, sans-serif',
          fontSize: isNarrow ? 9 : 10,
          formatter: '{value}%'
        }
      },
      series: [{
        name: 'Average Intelligence',
        type: 'bar',
        barWidth: isNarrow ? 18 : 22,
        data: harnessList.map(h => ({
          value: Number(h.intelligence.toFixed(1)),
          itemStyle: { color: getColor(h.name) }
        })),
        itemStyle: { borderRadius: [6, 6, 0, 0] },
        label: {
          show: true,
          position: 'top',
          color: '#64748b',
          fontFamily: 'system-ui, -apple-system, sans-serif',
          fontSize: isNarrow ? 9 : 10,
          formatter: (params) => `${Number(params.value).toFixed(1)}%`
        }
      }]
    };

    intelligenceChart.setOption(intelligenceOption, true);
  }

  // 2. Total Wall Time and Tokens by Harness Bar Chart
  const usageChartEl = document.getElementById('chart-harness-usage');
  const usageChart = getOrCreateChart(usageChartEl);
  if (usageChart) {
    const usageOption = {
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        confine: true,
        backgroundColor: 'rgba(255, 255, 255, 0.96)',
        borderColor: '#e2e8f0',
        shadowBlur: 12,
        shadowColor: 'rgba(0, 0, 0, 0.08)',
        textStyle: { color: '#0f172a', fontFamily: 'system-ui, -apple-system, sans-serif' },
        formatter: (params) => {
          const harness = harnessList[params[0].dataIndex];
          const hours = (harness.totalTimeSec / 3600).toFixed(1);
          const minutes = Math.round(harness.totalTimeSec / 60).toLocaleString();
          return `
            <div class="model-tip">
              <div class="model-tip-name">${escapeHtml(harness.name)}</div>
              <div class="model-tip-row">
                <span class="model-tip-key">Wall time</span>
                <span class="model-tip-leader"></span>
                <span class="model-tip-value">${hours} hr (${minutes} min)</span>
              </div>
              <div class="model-tip-row">
                <span class="model-tip-key">Weighted tokens</span>
                <span class="model-tip-leader"></span>
                <span class="model-tip-value">${(harness.weightedTokens / 1e6).toFixed(1)}M</span>
              </div>
            </div>
          `;
        }
      },
      legend: {
        show: true,
        top: 0,
        left: 'center',
        icon: 'roundRect',
        itemWidth: 10,
        itemHeight: 10,
        textStyle: {
          color: '#64748b',
          fontFamily: 'system-ui, -apple-system, sans-serif',
          fontSize: 11
        },
        data: ['Wall time (hr)', 'Weighted tokens']
      },
      grid: { left: 4, right: 4, top: 36, bottom: 6, containLabel: true },
      xAxis: {
        type: 'category',
        data: harnessList.map(h => h.name),
        axisLine: { lineStyle: { color: '#cbd5e1' } },
        axisTick: { show: false },
        axisLabel: {
          color: '#64748b',
          fontFamily: 'system-ui, -apple-system, sans-serif',
          interval: 0,
          fontSize: isNarrow ? 9 : 11
        }
      },
      yAxis: [
        {
          type: 'value',
          splitNumber: 4,
          axisLine: { show: false },
          axisTick: { show: false },
          splitLine: { lineStyle: { color: '#f1f5f9' } },
          axisLabel: {
            color: '#94a3b8',
            fontFamily: 'system-ui, -apple-system, sans-serif',
            fontSize: isNarrow ? 9 : 10,
            formatter: '{value}h'
          }
        },
        {
          type: 'value',
          splitNumber: 4,
          axisLine: { show: false },
          axisTick: { show: false },
          splitLine: { show: false },
          axisLabel: {
            color: '#94a3b8',
            fontFamily: 'system-ui, -apple-system, sans-serif',
            fontSize: isNarrow ? 9 : 10,
            formatter: '{value}M'
          }
        }
      ],
      series: [
        {
          name: 'Wall time (hr)',
          type: 'bar',
          barWidth: isNarrow ? 12 : 18,
          data: harnessList.map(h => Number((h.totalTimeSec / 3600).toFixed(2))),
          itemStyle: { color: '#ea580c', borderRadius: [6, 6, 0, 0] },
          label: {
            show: true,
            position: 'top',
            color: '#64748b',
            fontFamily: 'system-ui, -apple-system, sans-serif',
            fontSize: isNarrow ? 8 : 9,
            formatter: (params) => `${Number(params.value).toFixed(1)}h`
          }
        },
        {
          name: 'Weighted tokens',
          type: 'bar',
          yAxisIndex: 1,
          barWidth: isNarrow ? 12 : 18,
          data: harnessList.map(h => Number((h.weightedTokens / 1e6).toFixed(1))),
          itemStyle: { color: '#0284c7', borderRadius: [6, 6, 0, 0] },
          label: {
            show: true,
            position: 'top',
            color: '#64748b',
            fontFamily: 'system-ui, -apple-system, sans-serif',
            fontSize: isNarrow ? 8 : 9,
            formatter: (params) => `${Number(params.value).toFixed(1)}M`
          }
        }
      ]
    };

    usageChart.setOption(usageOption, true);
  }

  const relayoutHarnessCharts = () => {
    if (isNarrowChart(intelligenceChartEl, 450) !== isNarrow) {
      renderHarnessCharts(evaluations);
    }
  };
  if (intelligenceChartEl) intelligenceChartEl._relayout = relayoutHarnessCharts;
  if (usageChartEl) usageChartEl._relayout = relayoutHarnessCharts;
}

/**
 * Converts HSL values to a 6-digit Hex color (#rrggbb).
 */
function hslToHex(h, s, l) {
  l /= 100;
  const a = (s * Math.min(l, 1 - l)) / 100;
  const f = n => {
    const k = (n + h / 30) % 12;
    const color = l - a * Math.max(Math.min(k - 3, 9 - k, 1), -1);
    return Math.round(255 * color).toString(16).padStart(2, '0');
  };
  return `#${f(0)}${f(8)}${f(4)}`;
}

/**
 * Converts a Hex color string (#rrggbb) to rgba(r, g, b, alpha).
 */
function hexToRgba(hex, alpha = 0.35) {
  if (!hex || hex[0] !== '#') return `rgba(100, 116, 139, ${alpha})`;
  const r = parseInt(hex.slice(1, 3), 16) || 0;
  const g = parseInt(hex.slice(3, 5), 16) || 0;
  const b = parseInt(hex.slice(5, 7), 16) || 0;
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

/**
 * Smart deterministic string-to-color hashing algorithm.
 * Uses FNV-1a with Murmur3 fmix32 avalanche finalizer to map any arbitrary dynamic string
 * (base model or harness) to a distinct, vibrant, and visually pleasing HSL/Hex color.
 */
function stringToColor(str) {
  if (!str) return '#64748b';
  const s = String(str).trim().toLowerCase();

  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }

  // Murmur3 32-bit avalanche mixing finalizer
  h ^= h >>> 16;
  h = Math.imul(h, 0x85ebca6b);
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35);
  h ^= h >>> 16;
  h = h >>> 0;

  const hue = h % 360;
  const sat = 70 + ((h >>> 8) % 15); // 70% - 84%
  const light = 46 + ((h >>> 16) % 8); // 46% - 53%

  return hslToHex(hue, sat, light);
}

const DISTINCT_PALETTE = [
  '#2563eb', // Royal Blue
  '#ea580c', // Bright Orange
  '#10b981', // Emerald Green
  '#8b5cf6', // Violet
  '#ec4899', // Pink
  '#06b6d4', // Cyan
  '#f59e0b', // Amber / Gold
  '#e11d48', // Crimson Red
  '#14b8a6', // Teal
  '#6366f1', // Indigo
  '#84cc16', // Lime
  '#d946ef', // Fuchsia
  '#3b82f6', // Sky Blue
  '#f97316', // Tangerine
  '#059669', // Deep Emerald
  '#a855f7'  // Lavender
];

const REASONING_STYLES = [
  { label: 'None', color: '#2563eb' },
  { label: 'Low', color: '#16a34a' },
  { label: 'Medium', color: '#eab308' },
  { label: 'High / xhigh', color: '#f97316' },
  { label: 'Other', color: '#64748b' }
];

function getReasoningGroup(reasoning) {
  const value = String(reasoning || '').trim().toLowerCase();
  if (!value || value === 'off' || value === 'none' || value === 'disabled') return REASONING_STYLES[0].label;
  if (value === 'low') return REASONING_STYLES[1].label;
  if (value === 'medium' || value === 'med' || value === 'on') return REASONING_STYLES[2].label;
  if (value === 'high' || value === 'xhigh' || value === 'max') return REASONING_STYLES[3].label;
  return REASONING_STYLES[4].label;
}

function getReasoningStyle(reasoning) {
  return REASONING_STYLES.find(style => style.label === getReasoningGroup(reasoning)) || REASONING_STYLES[REASONING_STYLES.length - 1];
}

function getDistinctColor(index) {
  if (index < DISTINCT_PALETTE.length) {
    return DISTINCT_PALETTE[index];
  }
  // Golden ratio hue distribution fallback for any additional categories
  const hue = Math.round((index * 137.508) % 360);
  return hslToHex(hue, 75, 48);
}

/**
 * Returns the non-dominated points for a lower-x / higher-y trade-off.
 * A point is dominated when another point is at least as fast/lean and more intelligent.
 */
function getParetoFrontier(points) {
  const sorted = [...points].sort((a, b) => a.x - b.x || b.y - a.y);
  const frontier = [];
  let bestY = -Infinity;

  sorted.forEach(p => {
    if (p.y > bestY) {
      frontier.push(p);
      bestY = p.y;
    }
  });

  return frontier;
}

function getScatterAxisMax(value) {
  if (!Number.isFinite(value) || value <= 0) return 100;
  const step = value <= 50 ? 10 : value <= 200 ? 20 : 50;
  return Math.ceil(value / step) * step;
}

const CLOSED_WEIGHT_PATH = 'M15.26 0 A6.18 6.18 0 0 1 24 8.74 L20.74 12 L24 15.26 A6.18 6.18 0 0 1 15.26 24 L12 20.74 L8.74 24 A6.18 6.18 0 0 1 0 15.26 L3.26 12 L0 8.74 A6.18 6.18 0 0 1 8.74 0 L12 3.26 Z';
const CLOSED_WEIGHT_SYMBOL = `path://${CLOSED_WEIGHT_PATH}`;
const CLOSED_WEIGHT_LEGEND_PATH = 'M15.36 0 A6.11 6.11 0 0 1 24 8.64 L20.64 12 L24 15.36 A6.11 6.11 0 0 1 15.36 24 L12 20.64 L8.64 24 A6.11 6.11 0 0 1 0 15.36 L3.36 12 L0 8.64 A6.11 6.11 0 0 1 8.64 0 L12 3.36 Z';
const CLOSED_WEIGHT_LEGEND_SYMBOL = `path://${CLOSED_WEIGHT_LEGEND_PATH}`;

/**
 * Frontier models are API-hosted runs (OpenRouter) rather than locally served weights.
 */
function isFrontierModel(metric) {
  return String(metric.llmServer || '').toLowerCase() === 'openrouter';
}

/**
 * Collapse runs into one point per model + reasoning effort, averaging across
 * harnesses and repeated runs so the scatter plot stays readable.
 */
function averageMetricsByConfig(metrics) {
  const groups = new Map();
  metrics.forEach(m => {
    const key = `${m.baseModel}\u0000${m.reasoning}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(m);
  });

  return Array.from(groups.values()).map(runs => {
    const avg = (getter) => runs.reduce((sum, m) => sum + (Number(getter(m)) || 0), 0) / runs.length;
    const first = runs[0];
    const costs = runs.map(m => m.costUsd).filter(cost => cost !== null);
    const harnesses = [...new Set(runs.map(m => m.harnessName).filter(Boolean))];

    const runDetails = runs
      .filter(m => m.evalId)
      .map(m => ({
        eval_id: m.evalId,
        harness: m.harnessName,
        benchmark_date: m.raw?.benchmark_date || '',
        intelligence: m.intelligence,
        task_speed: m.taskSpeed
      }));

    const raw = {
      ...first.raw,
      harness: harnesses.join(', '),
      intelligence: avg(m => m.intelligence),
      wall_time_sec: avg(m => m.totalTimeSec),
      memory_gb: avg(m => m.runMemGb),
      task_speed: avg(m => m.taskSpeed),
      intelligence_density: avg(m => m.intelligenceDensity),
      tokens_in: avg(m => m.tokensIn),
      tokens_out: avg(m => m.tokensOut),
      test_results: {},
      cost_usd: costs.length > 0 ? costs.reduce((sum, cost) => sum + cost, 0) / costs.length : null,
      average_runs: runs.length,
      run_details: runDetails,
      // A single run can link straight to its trace; a real average cannot.
      eval_id: runDetails.length === 1 ? runDetails[0].eval_id : ''
    };

    const metric = extractEvalMetrics(raw);
    metric.runCount = runs.length;
    return metric;
  });
}

function renderTopScatterChart(evaluations, viewMode = 'time', weightsMode = 'open', aggregateMode = 'average') {
  const chartEl = document.getElementById('chart-top-scatter');
  const chart = getOrCreateChart(chartEl);
  if (!chart) return;

  const isNarrow = isNarrowChart(chartEl);
  const ACTIVE_OPACITY = 0.8;
  const DIMMED_OPACITY = 0.15;

  // 1. Prepare raw data points. Each plotted point is either a single run or
  // the average of every run for a model + reasoning effort. The axis domain is derived
  // from the plotted points so switching the weight filter never rescales it.
  const allMetrics = evaluations.map(extractEvalMetrics);
  const plottedMetrics = aggregateMode === 'average' ? averageMetricsByConfig(allMetrics) : allMetrics;
  const isTimeView = viewMode === 'time';
  const timeMax = Math.max(0, ...plottedMetrics.map(m => m.timeMin));
  const timeMin = plottedMetrics.length > 0 ? Math.min(...plottedMetrics.map(m => m.timeMin)) : 0;
  const memoryMax = Math.max(0, ...plottedMetrics.filter(m => m.runMemGb > 0).map(m => m.runMemGb));
  const xMax = getScatterAxisMax(memoryMax);
  const timeAxisMin = Math.max(0, Math.floor((timeMin * 0.9) / 10) * 10);
  const timeAxisMax = getScatterAxisMax(timeMax);

  const rawPoints = [];
  plottedMetrics.forEach((m, idx) => {
    const isClosedWeight = isFrontierModel(m);
    const isSelected = weightsMode === 'all' || weightsMode === (isClosedWeight ? 'closed' : 'open');
    if (viewMode === 'size' && isClosedWeight) return;

    const yVal = m.intelligence;
    const xVal = isTimeView ? m.timeMin : m.runMemGb;
    if (xVal !== undefined && yVal !== undefined) {
      rawPoints.push({
        id: idx,
        x: xVal,
        y: yVal,
        name: m.modelName,
        baseModel: m.baseModel,
        isClosedWeight,
        dimmed: !isSelected,
        rawEval: m.raw
      });
    }
  });

  // 2. Group points by base model.
  const groupsMap = new Map();
  const activeGroupKeys = new Set();
  const groupWeights = new Map();
  rawPoints.forEach(p => {
    let groupKey = (p.baseModel || 'Unknown').trim();
    if (groupKey.startsWith('Nvidia-') || /^nvidia-/i.test(groupKey)) {
      groupKey = groupKey.replace(/^nvidia-/i, '');
    }

    if (!p.dimmed) activeGroupKeys.add(groupKey);
    const weights = groupWeights.get(groupKey) || { open: false, closed: false };
    if (p.isClosedWeight) weights.closed = true;
    else weights.open = true;
    groupWeights.set(groupKey, weights);

    if (!groupsMap.has(groupKey)) {
      groupsMap.set(groupKey, []);
    }
    const pointStyle = {};
    if (p.isClosedWeight) pointStyle.borderWidth = 0;
    if (p.dimmed) pointStyle.opacity = DIMMED_OPACITY;

    groupsMap.get(groupKey).push({
      name: p.name,
      value: [p.x, p.y],
      rawEval: p.rawEval,
      symbol: p.isClosedWeight ? CLOSED_WEIGHT_SYMBOL : 'circle',
      symbolSize: p.isClosedWeight ? (isNarrow ? 15.5 : 13.5) : undefined,
      itemStyle: Object.keys(pointStyle).length > 0 ? pointStyle : undefined
    });
  });

  const sortedGroupKeys = Array.from(groupsMap.keys()).sort((a, b) =>
    a.localeCompare(b, undefined, { numeric: true, sensitivity: 'base' })
  );
  const legendGroupKeys = sortedGroupKeys.filter(key => activeGroupKeys.has(key));
  const isClosedOnlyGroup = (name) => {
    const weights = groupWeights.get(name) || { open: false, closed: false };
    return weights.closed && !weights.open;
  };
  const legendDataItems = legendGroupKeys.map(name => ({
    name,
    icon: isClosedOnlyGroup(name) ? CLOSED_WEIGHT_LEGEND_SYMBOL : 'circle'
  }));

  // 3. Build series configuration for each group with distinct colors
  const series = sortedGroupKeys.map((groupName, idx) => {
    const color = getDistinctColor(idx);
    const shadow = hexToRgba(color, 0.35);
    const data = groupsMap.get(groupName);
    const weights = groupWeights.get(groupName) || { open: false, closed: false };
    const isClosedOnly = weights.closed && !weights.open;

    return {
      id: groupName,
      name: groupName,
      type: 'scatter',
      symbol: isClosedOnly ? CLOSED_WEIGHT_SYMBOL : 'circle',
      symbolSize: isClosedOnly ? (isNarrow ? 15.5 : 13.5) : (isNarrow ? 13 : 11),
      data: data,
      itemStyle: {
        color: color,
        opacity: ACTIVE_OPACITY,
        borderWidth: 1,
        borderColor: 'rgba(255, 255, 255, 0.9)',
        shadowColor: shadow,
        shadowBlur: 6
      },
      emphasis: {
        focus: 'none',
        scale: 1.6,
        itemStyle: {
          borderColor: '#ffffff',
          borderWidth: 2,
          shadowBlur: 16,
          shadowColor: color,
          opacity: 1
        }
      },
      blur: {
        itemStyle: {
          opacity: 0.15,
          shadowBlur: 0
        }
      }
    };
  });

  // The frontier uses the plotted (transformed) coordinates; the scale is
  // monotonic, so it does not change which models are non-dominated.
  const paretoSeries = {
    id: 'pareto-frontier',
    name: 'Pareto frontier',
    type: 'line',
    silent: true,
    smooth: true,
    smoothMonotone: 'x',
    symbol: 'none',
    data: getParetoFrontier(rawPoints.filter(p => !p.dimmed)).map(p => [p.x, p.y]),
    lineStyle: { color: '#64748b', width: 1.5, type: 'dashed', opacity: 0.45 },
    z: 1
  };

  const xAxisName = isTimeView ? 'Total Completion Time (min)' : 'Memory with 4x Full Length KV Cache (GB)';
  const isEmpty = rawPoints.length === 0;

  const option = {
    animation: false,
    backgroundColor: 'transparent',
    graphic: isEmpty ? {
      type: 'text',
      left: 'center',
      top: 'middle',
      style: {
        text: weightsMode === 'closed' && viewMode === 'size'
          ? 'Closed-weight models run via API and have no local memory footprint.'
          : 'No benchmark data for this selection.',
        fill: '#94a3b8',
        font: '14px system-ui, -apple-system, sans-serif',
        textAlign: 'center'
      }
    } : undefined,
    tooltip: {
      enterable: true,
      confine: true,
      backgroundColor: 'rgba(255, 255, 255, 0.96)',
      borderColor: '#e2e8f0',
      shadowColor: 'rgba(0, 0, 0, 0.08)',
      shadowBlur: 12,
      textStyle: { color: '#0f172a', fontFamily: 'system-ui, -apple-system, sans-serif' },
      formatter: (params) => formatModelCardTooltip(params.data?.rawEval)
    },
    legend: isNarrow ? {
      show: false,
      data: legendDataItems
    } : {
      type: 'scroll',
      orient: 'vertical',
      data: legendDataItems,
      formatter: (name) => (name.startsWith('Nvidia-') || /^nvidia-/i.test(name) ? name.replace(/^nvidia-/i, '') : name),
      top: 'middle',
      right: 12,
      textStyle: { color: '#64748b', fontFamily: 'system-ui, -apple-system, sans-serif', fontSize: 12 },
      itemWidth: 15,
      itemHeight: 15,
      pageIconColor: '#ea580c',
      pageIconInactiveColor: '#cbd5e1',
      pageTextStyle: { color: '#64748b' }
    },
    grid: isNarrow
      ? { left: 8, right: 16, top: 30, bottom: 58, containLabel: true }
      : { left: '4%', right: 320, bottom: '12%', top: '8%', containLabel: true },
    xAxis: {
      type: 'value',
      name: xAxisName,
      min: isTimeView ? timeAxisMin : 0,
      max: isTimeView ? timeAxisMax : xMax,
      nameLocation: 'middle',
      nameGap: isNarrow ? 30 : 32,
      nameTextStyle: { color: '#94a3b8', fontFamily: 'system-ui, -apple-system, sans-serif', fontSize: isNarrow ? 11 : 12 },
      axisLine: { lineStyle: { color: '#cbd5e1' } },
      splitLine: { lineStyle: { color: '#f1f5f9' } },
      axisLabel: {
        color: '#64748b',
        fontFamily: 'system-ui, -apple-system, sans-serif',
        fontSize: isNarrow ? 11 : 12
      }
    },
    yAxis: {
      type: 'value',
      name: 'Intelligence',
      max: 100,
      min: 20,
      nameTextStyle: { align: 'left', color: '#94a3b8', fontFamily: 'system-ui, -apple-system, sans-serif', fontSize: isNarrow ? 11 : 12 },
      axisLine: { lineStyle: { color: '#cbd5e1' } },
      splitLine: { lineStyle: { color: '#f1f5f9' } },
      axisLabel: {
        color: '#64748b',
        fontFamily: 'system-ui, -apple-system, sans-serif',
        fontSize: isNarrow ? 11 : 12
      }
    },
    series: [...series, paretoSeries]
  };

  chart.setOption(option, true);

  // On narrow screens the vertical legend consumes the plot area, so render
  // a wrapping legend beneath the chart instead.
  const legendEl = document.getElementById('scatter-legend');
  if (legendEl) {
    legendEl.hidden = !isNarrow || isEmpty;
    legendEl.innerHTML = isNarrow ? legendGroupKeys.map(name => {
      const idx = sortedGroupKeys.indexOf(name);
      const color = getDistinctColor(idx);
      const isClosedOnly = isClosedOnlyGroup(name);
      const marker = isClosedOnly
        ? `<svg class="legend-x" viewBox="0 0 24 24" aria-hidden="true" style="color:${color};"><path d="${CLOSED_WEIGHT_LEGEND_PATH}" fill="currentColor"/></svg>`
        : `<span class="legend-dot" style="background:${color};"></span>`;
      return `
        <button type="button" class="legend-chip" data-name="${escapeHtml(name)}">
          ${marker}
          <span>${escapeHtml(name)}</span>
        </button>
      `;
    }).join('') : '';
    legendEl.onclick = (event) => {
      const chip = event.target.closest('.legend-chip');
      if (!chip) return;
      chart.dispatchAction({ type: 'legendToggleSelect', name: chip.dataset.name });
    };
  }

  chartEl._relayout = () => {
    if (isNarrowChart(chartEl) !== isNarrow) {
      renderTopScatterChart(evaluations, viewMode, weightsMode, aggregateMode);
    }
  };

  // Helper to compute exact identity key: model / harness / reasoning / kv_quant
  function getExactConfigKey(rawEval) {
    if (!rawEval) return '';
    const name = String(rawEval.name || rawEval.model || '').trim();
    const harness = String(rawEval.harness || rawEval.harness_name || '').trim();
    const reasoning = String(rawEval.reasoning || '').trim();
    const kv = String(rawEval.kv_quant || '').trim();
    return `${name}:::${harness}:::${reasoning}:::${kv}`;
  }

  // Hover highlighting: only highlight dots matching exact model/harness/reasoning/kv_quant, dim all others
  chart.off('mouseover');
  chart.on('mouseover', function (params) {
    if (!params.data || !params.data.rawEval) return;
    const targetKey = getExactConfigKey(params.data.rawEval);
    if (!targetKey) return;

    // Collect all data points across all series with exact same configuration
    const matchPoints = [];
    series.forEach((s, sIdx) => {
      s.data.forEach((d, dIdx) => {
        if (getExactConfigKey(d.rawEval) === targetKey) {
          matchPoints.push({ seriesIndex: sIdx, dataIndex: dIdx });
        }
      });
    });

    if (matchPoints.length > 0) {
      chart.dispatchAction({
        type: 'highlight',
        batch: matchPoints
      });
    }
  });

  chart.off('mouseout');
  chart.on('mouseout', function () {
    chart.dispatchAction({
      type: 'downplay'
    });
  });

  chart.off('click');
  chart.on('click', function (params) {
    if (params.data && params.data.rawEval && params.data.rawEval.eval_id) {
      window.location.href = `./trace.html?eval_id=${encodeURIComponent(params.data.rawEval.eval_id)}`;
    }
  });

  // Track selected legend items set (null means default: all items active)
  let activeSelectedSet = null;

  const isActiveGroup = (name) => !activeSelectedSet || activeSelectedSet.has(name);

  // Dim unselected groups in place. All series stay rendered, so the axes keep
  // their full data range and dimmed points remain as visual context.
  function applySelectionState() {
    const selected = {};
    const legendData = legendDataItems.map(({ name, icon }) => {
      selected[name] = true;
      return {
        name,
        icon,
        textStyle: { color: isActiveGroup(name) ? '#64748b' : '#cbd5e1' }
      };
    });

    chart.setOption({
      legend: { data: legendData, selected: selected },
      series: series.map(s => ({
        id: s.id,
        silent: !isActiveGroup(s.name),
        itemStyle: { opacity: isActiveGroup(s.name) ? ACTIVE_OPACITY : DIMMED_OPACITY }
      }))
    });

    if (legendEl && isNarrow) {
      legendEl.querySelectorAll('.legend-chip').forEach(chip => {
        chip.classList.toggle('is-inactive', !isActiveGroup(chip.dataset.name));
      });
    }
  }

  chart.off('legendselectchanged');
  chart.on('legendselectchanged', function (params) {
    const clickedName = params.name;

    if (!activeSelectedSet) {
      // Nothing was soloed yet (all were active): solo this clicked item
      activeSelectedSet = new Set([clickedName]);
    } else if (activeSelectedSet.has(clickedName)) {
      // If currently active and clicked again: toggle it off
      activeSelectedSet.delete(clickedName);
      // If none left selected, restore all to active
      if (activeSelectedSet.size === 0) {
        activeSelectedSet = null;
      }
    } else {
      // Add this new item to the active subset (both/all highlighted)
      activeSelectedSet.add(clickedName);
    }

    applySelectionState();
  });
}

function renderLeaderboard(models) {
  const tbody = document.getElementById('leaderboard-body');
  const searchInput = document.getElementById('model-search');
  const showMoreButton = document.getElementById('leaderboard-show-more');
  const headers = document.querySelectorAll('th.sortable-header');
  if (!tbody) return;

  let currentSortKey = 'intelligence';
  let currentSortOrder = 'desc';
  let visibleCount = 10;

  function updateTable(resetLimit = false) {
    if (resetLimit) visibleCount = 10;
    const filterText = searchInput ? searchInput.value.trim().toLowerCase() : '';

    const filtered = models.filter(m =>
      m.name.toLowerCase().includes(filterText) ||
      m.family.toLowerCase().includes(filterText) ||
      (m.base_model && m.base_model.toLowerCase().includes(filterText)) ||
      (m.llm_server && m.llm_server.toLowerCase().includes(filterText)) ||
      (m.speculative_decoding && m.speculative_decoding.toLowerCase().includes(filterText)) ||
      m.harness_name.toLowerCase().includes(filterText) ||
      m.reasoning.toLowerCase().includes(filterText)
    );

    filtered.sort((a, b) => {
      let valA = a[currentSortKey];
      let valB = b[currentSortKey];
      if (typeof valA === 'string') {
        valA = valA.toLowerCase();
        valB = (valB || '').toLowerCase();
        return currentSortOrder === 'asc' ? valA.localeCompare(valB) : valB.localeCompare(valA);
      }
      valA = Number(valA || 0);
      valB = Number(valB || 0);
      return currentSortOrder === 'asc' ? valA - valB : valB - valA;
    });

    headers.forEach(th => {
      const key = th.getAttribute('data-sort');
      const icon = th.querySelector('.sort-icon');
      if (key === currentSortKey) {
        th.classList.add('sort-active');
        if (icon) icon.textContent = currentSortOrder === 'asc' ? ' ▲' : ' ▼';
      } else {
        th.classList.remove('sort-active');
        if (icon) icon.textContent = '';
      }
    });

    if (filtered.length === 0) {
      tbody.innerHTML = `
        <tr>
          <td colspan="7" style="text-align: center; padding: 2.5rem 1rem; color: var(--text-muted);">
            🔍 No models found
          </td>
        </tr>
      `;
      if (showMoreButton) showMoreButton.hidden = true;
      return;
    }

    const cls = (key) => key === currentSortKey ? 'sort-active' : '';

    tbody.innerHTML = filtered.slice(0, visibleCount).map(m => {
      const evalId = m.eval_id || '';
      const traceHref = evalId ? `./trace.html?eval_id=${encodeURIComponent(evalId)}` : './trace.html';
      const memoryDisplay = m.memory_gb > 0 ? `${Math.round(m.memory_gb)} GB` : 'Cloud';
      const densityDisplay = m.memory_gb > 0 ? Number(m.intelligence_density).toFixed(1) : '—';

      return `
        <tr onclick="window.location.href='${traceHref}'" style="cursor: pointer;" title="Click to view detailed execution trace log">
          <td class="model-name ${cls('name')}">
            <a href="${traceHref}" style="color:inherit; text-decoration:none; display:inline-block;" onclick="event.stopPropagation();">
              <strong>${escapeHtml(m.name)}</strong>
            </a>
            <div class="mobile-sub-info">${escapeHtml(m.harness_name)} • ${escapeHtml(m.reasoning)} • ${escapeHtml(m.kv_quant)} • ${memoryDisplay}</div>
          </td>
          <td class="${cls('task_speed')}">${Number(m.task_speed).toFixed(1)}</td>
          <td class="${cls('intelligence_density')}">${densityDisplay}</td>
          <td class="${cls('intelligence')}">${Number(m.intelligence).toFixed(1)}%</td>
          <td class="hide-mobile ${cls('memory_gb')}">${memoryDisplay}</td>
          <td class="hide-mobile ${cls('harness_name')}">${escapeHtml(m.harness_name)}</td>
          <td class="hide-mobile ${cls('reasoning')}"><span style="font-family:var(--font-mono); font-size:0.85rem; font-weight:500;">${escapeHtml(m.reasoning)}</span></td>
        </tr>
      `;
    }).join('');

    if (showMoreButton) showMoreButton.hidden = filtered.length <= visibleCount;
  }

  headers.forEach(th => {
    th.addEventListener('click', () => {
      const key = th.getAttribute('data-sort');
      if (!key) return;
      if (currentSortKey === key) {
        currentSortOrder = currentSortOrder === 'asc' ? 'desc' : 'asc';
      } else {
        currentSortKey = key;
        currentSortOrder = ['name', 'harness_name', 'reasoning'].includes(key) ? 'asc' : 'desc';
      }
      updateTable(true);
    });
  });

  if (searchInput) {
    searchInput.addEventListener('input', () => updateTable(true));
  }

  if (showMoreButton) {
    showMoreButton.addEventListener('click', () => {
      visibleCount += 10;
      updateTable();
    });
  }

  updateTable(true);
}

function escapeHtml(str) {
  if (!str) return '';
  return str.replace(/[&<>"']/g, function (m) {
    return {
      '&': '&amp;',
      '<': '&lt;',
      '>': '&gt;',
      '"': '&quot;',
      "'": '&#039;'
    }[m];
  });
}

function formatTokensK(count) {
  const num = Number(count) || 0;
  if (num <= 0) return '0k';
  const k = Math.round(num / 1000);
  return `${Math.max(1, k).toLocaleString()}k`;
}

function formatCostUsd(value) {
  if (value === undefined || value === null) return '';
  const cost = Number(value);
  if (!Number.isFinite(cost)) return '';
  return cost >= 0.01 ? `$${cost.toFixed(2)}` : `$${cost.toFixed(6)}`;
}

function formatModelCardTooltip(evalRecord) {
  if (!evalRecord) return '';

  const m = extractEvalMetrics(evalRecord);
  const averageRuns = Number(evalRecord.average_runs) || 0;
  const runDetails = Array.isArray(evalRecord.run_details)
    ? evalRecord.run_details.filter(run => run.eval_id)
    : [];
  const contextLength = Number(evalRecord.context_length) || 0;
  const contextDisplay = contextLength >= 1e6
    ? `${(contextLength / 1e6).toFixed(1)}M`
    : contextLength > 0 ? `${Math.round(contextLength / 1000)}k` : 'N/A';
  const tokenSpeed = m.totalTimeSec > 0 ? m.tokensOut / m.totalTimeSec : 0;
  const costDisplay = formatCostUsd(m.costUsd);

  const row = (label, val, valueAttrs = '') => `
    <div class="model-tip-row">
      <span class="model-tip-key">${label}</span>
      <span class="model-tip-leader"></span>
      <span class="model-tip-value"${valueAttrs}>${val}</span>
    </div>
  `;

  const setting = (label, val) => `
    <span class="badge model-tip-setting">
      <span class="model-tip-setting-key">${escapeHtml(label)}</span>${escapeHtml(val)}
    </span>
  `;

  const config = (label, val) => `
    <div class="model-tip-config">
      <span class="model-tip-config-key">${escapeHtml(label)}</span>
      <span class="model-tip-config-value">${escapeHtml(val || '—')}</span>
    </div>
  `;

  return `
    <div class="model-tip">
      <div class="model-tip-name">${escapeHtml(m.modelName)}</div>

      <div class="model-tip-configs">
        ${config('Harness', m.harnessName)}
        ${config('Reasoning effort', m.reasoning)}
      </div>

      <div class="model-tip-settings">
        ${setting('Server', m.llmServer)}
        ${setting('Speculative', m.speculativeDecoding)}
        ${setting('KV Cache', m.kvQuant)}
        ${setting('Context', contextDisplay)}
      </div>

      <div class="model-tip-divider"></div>

      ${row('Intelligence', `${Number(m.intelligence).toFixed(1)}%`)}
      ${row('Task Speed', `${Number(m.taskSpeed).toFixed(1)} tasks/hr`)}
      ${row('Token Speed', `${tokenSpeed.toFixed(1)} tok/s`, ' title="Total output tokens per second over total wall-clock duration"')}
      ${row('Completion Time', `${m.timeMin} min`)}
      ${averageRuns > 1 ? row('Runs', `${averageRuns} (averaged)`) : ''}
      ${m.llmServer === 'OpenRouter'
      ? row('Run Cost', costDisplay || 'N/A')
      : row('Memory Use', m.memoryGb > 0 ? `${m.memoryGb} GB` : 'Cloud (N/A)')}
      ${row('Tokens In / Out', `${formatTokensK(m.tokensIn)} / ${formatTokensK(m.tokensOut)}`)}
      ${runDetails.length > 1 ? `
        <div class="model-tip-divider"></div>
        <div class="model-tip-runs-label">Runs · click to open a trace</div>
        ${runDetails.map((run, index) => `
          <a class="model-tip-run" href="./trace.html?eval_id=${encodeURIComponent(run.eval_id)}">
            <span class="model-tip-run-label">${escapeHtml([run.harness, run.benchmark_date].filter(Boolean).join(' · ') || `Run ${index + 1}`)}</span>
            <span class="model-tip-run-value">${Number(run.intelligence).toFixed(1)}% · ${Number(run.task_speed).toFixed(1)} tasks/hr</span>
          </a>
        `).join('')}
      ` : ''}
    </div>
  `;
}
