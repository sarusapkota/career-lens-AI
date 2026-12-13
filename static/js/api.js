async function fetchJson(url, options = {}) {
  const csrfToken = document.querySelector('meta[name="csrf-token"]')?.content;
  const response = await fetch(url, {
    ...options,
    headers: {
      Accept: 'application/json',
      ...(csrfToken ? { 'X-CSRF-Token': csrfToken } : {}),
      ...options.headers,
    },
  });

  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    const message = data?.message || data?.error || 'Request failed';
    throw new Error(message);
  }

  return data;
}

async function uploadResume(file) {
  const formData = new FormData();
  formData.append('file', file);

  return fetchJson('/api/upload', {
    method: 'POST',
    body: formData,
  });
}

async function fetchJobListings() {
  const data = await fetchJson('/api/jobs');
  return data.jobs || [];
}

async function fetchHistory() {
  const data = await fetchJson('/api/history');
  return data.history || [];
}
