// Pure helpers for the visit form. No DOM. upload.js only draws what these return.

const VIDEO_EXT = /\.(mp4|mov|m4v|webm|mkv|qt)$/i;

/** Place ids in the viewer are a lowercase word: student_lounge, and they must start with a letter. */
export const placeSlug = (title) => {
  const slug = String(title).trim().toLowerCase()
    .normalize('NFKD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '');
  if (!slug) return '';
  return /^[a-z]/.test(slug) ? slug : `p_${slug}`;
};

/** Use an existing place id when the name matches one, otherwise a new slug. */
export const resolvePlace = (title, known = []) => {
  const slug = placeSlug(title);
  const t = String(title).trim().toLowerCase();
  const hit = known.find((p) => (p.title || '').trim().toLowerCase() === t || (slug && p.place === slug));
  return hit ? hit.place : slug;
};

/** A short line under the place name, once there is enough to go on. */
export const placeHint = (title, known = []) => {
  const name = String(title).trim();
  if (name.length < 2) return '';
  const slug = resolvePlace(name, known);
  if (!slug) return '';
  const hit = known.find((p) => p.place === slug);
  return hit ? `This visit joins ${hit.title}.` : 'This starts a new place.';
};

export const placeError = (place, known = []) => {
  const name = String(place).trim();
  if (name.length < 2) return 'Name the place. Two letters is enough.';
  if (!resolvePlace(name, known)) return 'Use a name with letters or numbers.';
  return '';
};

/** '2026-12-01' + '19:08' or '19:08:00' -> '2026-12-01T19:08'. */
export const joinWhen = (date, time) => `${date}T${String(time).slice(0, 5)}`;

export const objectsFrom = (text) => String(text).split(',').map((s) => s.trim()).filter(Boolean);

export const isVideoFile = (file) => {
  const type = String(file?.type || '').toLowerCase();
  if (type.startsWith('video/')) return true;
  return VIDEO_EXT.test(String(file?.name || ''));
};

/** Field errors for one visit. Empty object means it can be added. */
export const visitErrors = ({ fileName = '', place = '', date = '', time = '', visits = [], known = [] } = {}) => {
  const errors = {};
  if (!fileName) errors.video = 'Choose the phone video first.';
  const placeMsg = placeError(place, known);
  if (placeMsg) errors.place = placeMsg;
  if (!date) errors.date = 'Add the date this was filmed.';
  if (!time) errors.time = 'Add the time this was filmed.';
  if (date && time && !errors.time) {
    const when = joinWhen(date, time);
    if (visits.some((v) => v.when === when)) errors.time = 'Another visit already uses this minute. Pick a different time.';
  }
  return errors;
};

const safeName = (name) => String(name || '').replace(/[\\/]/g, '').trim() || 'visit.mp4';

/** '../../captures/walk.mp4', and walk-2.mp4 when that name is already used. */
export const uniqueVideoPath = (name, used) => {
  const clean = safeName(name);
  const take = (n) => {
    used.add(n);
    return `../../captures/${n}`;
  };
  if (!used.has(clean)) return take(clean);
  const dot = clean.lastIndexOf('.');
  const stem = dot > 0 ? clean.slice(0, dot) : clean;
  const ext = dot > 0 ? clean.slice(dot) : '';
  let n = 2;
  while (used.has(`${stem}-${n}${ext}`)) n += 1;
  return take(`${stem}-${n}${ext}`);
};

/** The place file the pipeline reads. Visits are ordered by when they were filmed. */
export const buildManifest = ({ title, known = [], visits }) => {
  const used = new Set();
  const captures = [...visits]
    .sort((a, b) => a.when.localeCompare(b.when) || a.order - b.order)
    .map((v, i) => {
      const objects = (v.objects ?? []).map((s) => String(s).trim()).filter(Boolean);
      const cap = { id: `v${i + 1}`, when: v.when, video: uniqueVideoPath(v.fileName, used) };
      if (objects.length) cap.objects = objects;
      return cap;
    });
  return { place: resolvePlace(title, known), title: String(title).trim(), target_fps: 5, captures };
};

export const formatBytes = (n) => {
  if (!Number.isFinite(n) || n < 0) return '';
  if (n < 1024) return `${Math.round(n)} B`;
  const units = ['KB', 'MB', 'GB', 'TB'];
  let value = n / 1024;
  let i = 0;
  while (value >= 1024 && i < units.length - 1) {
    value /= 1024;
    i += 1;
  }
  const digits = value >= 10 || Number.isInteger(Number(value.toFixed(1))) ? 0 : 1;
  return `${value.toFixed(digits)} ${units[i]}`;
};

/** 65 -> '1:05'. Hours appear only past 60 minutes. */
export const formatClock = (seconds) => {
  if (!Number.isFinite(seconds) || seconds < 0) return '';
  const s = Math.round(seconds);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  const pad = (x) => String(x).padStart(2, '0');
  return h ? `${h}:${pad(m)}:${pad(sec)}` : `${m}:${pad(sec)}`;
};
