const state = {
  selectedFile: null,
  jobs: [],
  history: [],
};

const els = {
  uploadBox: document.getElementById('uploadBox'),
  fileInput: document.getElementById('fileInput'),
  fileStatus: document.getElementById('fileStatus'),
  gauge: document.getElementById('atsGauge'),
  gaugeValue: document.getElementById('atsValue'),
  predictedRole: document.getElementById('predictedRole'),
  matchedSkills: document.getElementById('matchedSkills'),
  missingSkills: document.getElementById('missingSkills'),
  matchList: document.getElementById('matchList'),
  historyList: document.getElementById('historyList'),
  reportSummary: document.getElementById('reportSummary'),
  scoreBreakdown: document.getElementById('scoreBreakdown'),
  reportOverview: document.getElementById('reportOverview'),
  reportStrengths: document.getElementById('reportStrengths'),
  reportRecommendations: document.getElementById('reportRecommendations'),
  bestMatchDetails: document.getElementById('bestMatchDetails'),
};

function isSupportedResumeFile(file) {
  if (!file) return false;
  return /\.(pdf|png|jpe?g|tiff?|bmp)$/i.test(file.name);
}

function setStatus(message, tone = 'neutral') {
  els.fileStatus.textContent = message;
  els.fileStatus.dataset.tone = tone;
}

function renderGauge(score) {
  const safeScore = Math.max(0, Math.min(100, Number(score) || 0));
  const degrees = (safeScore / 100) * 360;
  els.gauge.style.setProperty('--score-deg', `${degrees}deg`);
  els.gaugeValue.textContent = `${safeScore}`;
}

function renderSkills(container, items, type) {
  container.innerHTML = '';

  if (!items || items.length === 0) {
    container.innerHTML = '<span class="empty-state">No skills found.</span>';
    return;
  }

  const fragment = document.createDocumentFragment();
  items.forEach((item) => {
    const tag = document.createElement('span');
    tag.className = `skill-tag ${type}`;
    tag.textContent = item;
    fragment.appendChild(tag);
  });

  container.appendChild(fragment);
}

function renderMatches(matches) {
  els.matchList.innerHTML = '';

  if (!matches || matches.length === 0) {
    els.matchList.innerHTML = '<div class="empty-state">No job matches available yet.</div>';
    return;
  }

  const sortedMatches = [...matches].sort((a, b) => (Number(b.match_score) || 0) - (Number(a.match_score) || 0));
  const fragment = document.createDocumentFragment();

  sortedMatches.forEach((job) => {
    const item = document.createElement('div');
    item.className = 'match-item';

    const score = Math.max(0, Math.min(100, Number(job.match_score) || 0));
    const head = document.createElement('div');
    head.className = 'match-head';
    const title = document.createElement('span');
    title.textContent = job.job_title || 'Unknown Role';
    const scoreBadge = document.createElement('span');
    scoreBadge.className = 'badge neutral';
    scoreBadge.textContent = `${score}%`;
    head.append(title, scoreBadge);

    const progress = document.createElement('div');
    progress.className = 'progress';
    const progressBar = document.createElement('div');
    progressBar.className = 'progress-bar';
    progressBar.style.width = `${score}%`;
    progress.appendChild(progressBar);

    const category = document.createElement('p');
    category.className = 'match-category';
    category.textContent = job.category || 'Role match';
    const description = document.createElement('p');
    description.className = 'match-description';
    description.textContent = job.description || '';
    const skills = document.createElement('p');
    skills.className = 'match-skills';
    skills.textContent = `Skills found: ${(job.matched_skills || []).join(', ') || 'None identified'}`;
    const gaps = document.createElement('p');
    gaps.className = 'match-skills match-gaps';
    gaps.textContent = `Skills to address: ${(job.missing_skills || []).join(', ') || 'None identified'}`;

    item.append(head, progress, category, description, skills, gaps);

    fragment.appendChild(item);
  });

  els.matchList.appendChild(fragment);
}

function renderHistory(historyItems) {
  els.historyList.innerHTML = '';

  if (!historyItems || historyItems.length === 0) {
    els.historyList.innerHTML = '<div class="empty-state">No evaluation history yet.</div>';
    return;
  }

  const fragment = document.createDocumentFragment();
  historyItems.slice(0, 5).forEach((item) => {
    const row = document.createElement('div');
    row.className = 'history-item';
    row.innerHTML = `
      <div class="history-meta">
        <strong>${item.predicted_role || 'Unknown role'}</strong>
        <small>${item.filename || 'resume.pdf'}</small>
      </div>
      <span class="badge neutral">${item.ats_score || 0}% ATS</span>
    `;
    fragment.appendChild(row);
  });

  els.historyList.appendChild(fragment);
}

function renderList(list, items, emptyMessage) {
  list.replaceChildren();
  const entries = Array.isArray(items) ? items : [];
  if (!entries.length) {
    const empty = document.createElement('li');
    empty.textContent = emptyMessage;
    list.appendChild(empty);
    return;
  }

  entries.forEach((item) => {
    const entry = document.createElement('li');
    entry.textContent = item;
    list.appendChild(entry);
  });
}

function renderReport(report = null) {
  els.scoreBreakdown.replaceChildren();
  els.reportOverview.textContent = '';
  els.bestMatchDetails.replaceChildren();
  if (!report || !report.score_breakdown) {
    els.reportSummary.textContent = 'Upload a resume to see a detailed analysis.';
    els.reportStrengths.replaceChildren();
    els.reportRecommendations.replaceChildren();
    return;
  }

  els.reportSummary.textContent = report.summary || 'No detailed report is available.';

  const breakdown = report.score_breakdown || {};
  [
    ['Overall score', breakdown.overall_score, '%'],
    ['Required-skill coverage', breakdown.skill_coverage, '%'],
    ['Job-description similarity', breakdown.job_similarity, '%'],
  ].forEach(([label, value, suffix]) => {
    const metric = document.createElement('div');
    metric.className = 'score-metric';
    const metricLabel = document.createElement('span');
    metricLabel.textContent = label;
    const metricValue = document.createElement('strong');
    metricValue.textContent = `${Number(value) || 0}${suffix}`;
    metric.append(metricLabel, metricValue);
    els.scoreBreakdown.appendChild(metric);
  });

  const sections = report.detected_sections || [];
  els.reportOverview.textContent =
    `Document length: ${Number(report.resume_word_count) || 0} words. ` +
    `Sections detected: ${sections.length ? sections.join(', ') : 'None detected'}. ` +
    (breakdown.formula || '');
  renderList(els.reportStrengths, report.strengths, 'No specific strengths detected.');
  renderList(els.reportRecommendations, report.recommendations, 'No recommendations available.');

  if (report.best_match_description) {
    const title = document.createElement('h3');
    title.textContent = 'Why this role matched';
    const description = document.createElement('p');
    description.textContent = report.best_match_description;
    els.bestMatchDetails.append(title, description);
  }

  if (report.additional_skills?.length) {
    const additional = document.createElement('p');
    additional.className = 'additional-skills';
    additional.textContent = `Other skills identified: ${report.additional_skills.join(', ')}`;
    els.bestMatchDetails.appendChild(additional);
  }
}

function renderDashboard(data) {
  const matchedSkills = data.matched_skills || [];
  const missingSkills = data.missing_skills || [];
  const matches = data.target_job_matches || [];

  renderGauge(data.ats_score || 0);
  els.predictedRole.textContent = data.predicted_career_role || 'Not available';
  els.predictedRole.className = 'badge neutral';
  if (data.predicted_career_role) {
    els.predictedRole.classList.add('success');
  }

  renderSkills(els.matchedSkills, matchedSkills, 'matched');
  renderSkills(els.missingSkills, missingSkills, 'missing');
  renderMatches(matches);
  renderReport(data.report || {});
}

async function loadHistory() {
  try {
    const history = await fetchHistory();
    state.history = history;
    renderHistory(history);
  } catch (error) {
    console.error('History fetch failed:', error);
    renderHistory([]);
  }
}

async function loadJobs() {
  try {
    const jobs = await fetchJobListings();
    state.jobs = jobs;
  } catch (error) {
    console.error('Job listings fetch failed:', error);
  }
}

async function handleUpload(file) {
  if (!file) {
    setStatus('No file selected.', 'warning');
    return;
  }

  if (!isSupportedResumeFile(file)) {
    setStatus('Upload a PDF, PNG, JPG, TIFF, or BMP resume.', 'danger');
    return;
  }

  setStatus('Uploading and analyzing resume...', 'neutral');

  try {
    const result = await uploadResume(file);
    renderDashboard(result);
    setStatus(`Analysis complete for ${file.name}`, 'success');
    await loadHistory();
  } catch (error) {
    setStatus(error.message || 'Upload failed.', 'danger');
  }
}

function bindDropzone() {
  const dropzone = els.uploadBox;

  ['dragenter', 'dragover'].forEach((eventName) => {
    dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropzone.classList.add('dragover');
    });
  });

  ['dragleave', 'drop'].forEach((eventName) => {
    dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropzone.classList.remove('dragover');
    });
  });

  dropzone.addEventListener('drop', (event) => {
    const file = event.dataTransfer?.files?.[0];
    state.selectedFile = file;
    if (file) {
      setStatus(file.name, 'success');
      handleUpload(file);
    }
  });

  els.fileInput.addEventListener('change', (event) => {
    const file = event.target.files?.[0];
    state.selectedFile = file;
    if (file) {
      setStatus(file.name, 'success');
      handleUpload(file);
    }
  });

  dropzone.addEventListener('click', () => {
    els.fileInput.click();
  });
}

async function init() {
  renderGauge(0);
  renderSkills(els.matchedSkills, [], 'matched');
  renderSkills(els.missingSkills, [], 'missing');
  renderMatches([]);
  renderReport();
  renderHistory([]);
  bindDropzone();
  await loadJobs();
  await loadHistory();
}

init();
