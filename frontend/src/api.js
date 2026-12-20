const MAX_BYTES = 25 * 1024 * 1024;
const ALLOWED_MIME = new Set([
  'image/png',
  'image/jpeg',
  'image/webp',
  'image/bmp',
  'image/tiff',
]);
const ALLOWED_EXT = /\.(png|jpe?g|webp|bmp|tiff?)$/i;

export function validateImageFile(file) {
  if (!file) return 'No file selected.';
  if (file.size > MAX_BYTES) {
    return `File is too large (${(file.size / 1024 / 1024).toFixed(2)} MB). Maximum allowed size is 25 MB.`;
  }
  const okMime = file.type ? ALLOWED_MIME.has(file.type.toLowerCase()) : false;
  const okExt = ALLOWED_EXT.test(file.name || '');
  if (!okMime && !okExt) {
    return 'Unsupported file format. Please choose a PNG, JPG, WEBP, BMP, or TIFF image.';
  }
  return null;
}

export function fileToDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ''));
    reader.onerror = () => reject(new Error('Failed to read image file.'));
    reader.readAsDataURL(file);
  });
}

async function requestJson(url, options = {}) {
  const res = await fetch(url, options);
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    throw new Error(`Unexpected response from server (${res.status}).`);
  }
  if (!res.ok) {
    throw new Error(data?.error || `Request failed (${res.status})`);
  }
  return data;
}

export function getHealth() {
  return requestJson('/api/health');
}

export async function analyzeImages({ file, originalFile = null }) {
  const image_base64 = await fileToDataUrl(file);
  const body = {
    filename: file.name,
    image_base64,
  };
  if (originalFile) {
    body.original_filename = originalFile.name;
    body.original_base64 = await fileToDataUrl(originalFile);
  }
  return requestJson('/api/analyze', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
}

export function listScans({ q = '', classification = '' } = {}) {
  const params = new URLSearchParams();
  if (q) params.set('q', q);
  if (classification) params.set('classification', classification);
  const qs = params.toString();
  return requestJson(`/api/scans${qs ? `?${qs}` : ''}`);
}

export function getScan(id) {
  return requestJson(`/api/scans/${encodeURIComponent(id)}`);
}

export function deleteScan(id) {
  return requestJson(`/api/scans/${encodeURIComponent(id)}`, {
    method: 'DELETE',
  });
}

export function getResearch() {
  return requestJson('/api/research');
}

export function updateConfig(payload) {
  return requestJson('/api/config', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}
