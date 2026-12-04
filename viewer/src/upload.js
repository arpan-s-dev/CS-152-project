// The visit form. Pure decisions live in upload-model.js; this file only writes the DOM.
import { dateSpan, formatDate, tickLabels } from './state.js';
import {
  buildManifest, formatBytes, formatClock, isVideoFile, joinWhen, objectsFrom, placeError, placeHint, visitErrors,
} from './upload-model.js';

const $ = (sel) => document.querySelector(sel);
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;

const FIELD = {
  video: { input: '#file', error: '#video-error' },
  place: { input: '#place-name', error: '#place-error' },
  date: { input: '#when-date', error: '#date-error' },
  time: { input: '#when-time', error: '#time-error' },
};

let known = [];
let visits = [];
let nextOrder = 1;
let currentFile = null;
let previewUrl = '';
let poster = '';
let meta = null;
let extraNote = '';
let videoReject = '';
let submitted = false;
const touched = new Set();
let dragDepth = 0;

const pad = (n) => String(n).padStart(2, '0');
const today = () => {
  const d = new Date();
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
};
const nowTime = () => {
  const d = new Date();
  return `${pad(d.getHours())}:${pad(d.getMinutes())}`;
};

const readForm = () => ({
  fileName: currentFile?.name || '',
  place: $('#place-name').value,
  date: $('#when-date').value,
  time: $('#when-time').value,
  visits,
  known,
});

const currentErrors = () => visitErrors(readForm());

const shownErrors = () => {
  const all = currentErrors();
  if (videoReject) all.video = videoReject;
  const shown = {};
  for (const key of Object.keys(all)) {
    if (submitted || touched.has(key)) shown[key] = all[key];
  }
  return shown;
};

const capturePoster = () => {
  const video = $('#preview');
  if (!video.videoWidth) return '';
  const canvas = document.createElement('canvas');
  const scale = Math.min(1, 480 / video.videoWidth);
  canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
  canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
  canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL('image/jpeg', 0.72);
};

const clearVideo = () => {
  const video = $('#preview');
  video.pause();
  video.removeAttribute('src');
  video.load();
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = '';
  currentFile = null;
  poster = '';
  meta = null;
  extraNote = '';
  $('#file').value = '';
};

const loadVideo = (file, note) => {
  const video = $('#preview');
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  currentFile = file;
  poster = '';
  meta = null;
  extraNote = note;
  videoReject = '';
  touched.add('video');
  previewUrl = URL.createObjectURL(file);
  video.src = previewUrl;
  video.hidden = false;
  render();
};

const takeFiles = (files) => {
  const list = [...files];
  const videos = list.filter(isVideoFile);
  if (!videos.length) {
    videoReject = 'That file is not a video. Use the phone recording, as mp4, mov, or webm.';
    touched.add('video');
    render();
    return;
  }
  const extra = list.length > 1
    ? 'Using the first video. Add this visit, then bring the next walk.'
    : '';
  loadVideo(videos[0], extra);
};

const addVisit = () => {
  const { place, date, time } = readForm();
  const file = currentFile;
  visits = [...visits, {
    order: nextOrder,
    fileName: file.name,
    when: joinWhen(date, time),
    objects: objectsFrom($('#objects').value),
    poster: poster || capturePoster(),
  }];
  nextOrder += 1;
  const n = visits.length;
  clearVideo();
  $('#objects').value = '';
  $('#when-time').value = '';
  submitted = false;
  touched.clear();
  $('#queue-status').textContent = n === 1
    ? `Added ${file.name}. One visit in this place. Set the time for the next walk, or save the place.`
    : `Added ${file.name}. ${n} visits in this place. Set the time for the next walk, or save the place.`;
  render();
  $('#when-time').focus();
};

const removeVisit = (order) => {
  const gone = visits.find((v) => v.order === order);
  visits = visits.filter((v) => v.order !== order);
  $('#queue-status').textContent = gone ? `Removed ${gone.fileName}.` : '';
  render();
};

const savePlace = () => {
  const msg = placeError($('#place-name').value, known);
  if (msg || !visits.length) {
    if (msg) touched.add('place');
    else $('#queue-status').textContent = 'Add a visit before saving the place.';
    render();
    if (msg) $('#form-errors').focus();
    return;
  }
  const manifest = buildManifest({ title: $('#place-name').value, known, visits });
  const blob = new Blob([`${JSON.stringify(manifest, null, 2)}\n`], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `${manifest.place}.json`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
  $('#save-note').textContent =
    `Saved ${manifest.place}.json. Move it to places/${manifest.place}/manifest.json, and copy each video into captures/ using the name in that file. Then build it: bash scripts/build.sh places/${manifest.place}/manifest.json`;
};

const renderErrors = () => {
  const shown = shownErrors();
  for (const [key, { input, error }] of Object.entries(FIELD)) {
    const el = $(error);
    const field = $(input);
    el.hidden = !shown[key];
    el.textContent = shown[key] || '';
    if (shown[key]) field.setAttribute('aria-invalid', 'true');
    else field.removeAttribute('aria-invalid');
    const described = [];
    const help = { place: 'place-help', date: 'date-help', time: 'time-help' }[key];
    if (help) described.push(help);
    if (key === 'place' && $('#place-hint').textContent) described.push('place-hint');
    if (shown[key]) described.push(el.id);
    if (described.length) field.setAttribute('aria-describedby', described.join(' '));
    else field.removeAttribute('aria-describedby');
  }
  const summary = $('#form-errors');
  const list = $('#error-list');
  list.replaceChildren();
  const keys = Object.keys(shown);
  summary.hidden = !submitted || keys.length === 0;
  for (const key of keys) {
    const li = document.createElement('li');
    const a = document.createElement('a');
    a.href = key === 'video' && currentFile ? '#replace-video' : FIELD[key].input;
    a.textContent = shown[key];
    li.append(a);
    list.append(li);
  }
};

const renderQueue = () => {
  const sorted = [...visits].sort((a, b) => a.when.localeCompare(b.when) || a.order - b.order);
  const labels = tickLabels(sorted.map((v) => v.when));
  const list = $('#queue-list');
  list.replaceChildren();
  $('#queue-empty').hidden = sorted.length > 0;
  const note = $('#queue-note');
  if (!sorted.length) {
    note.textContent = '';
  } else {
    const word = sorted.length === 1 ? 'visit' : 'visits';
    note.textContent = `${sorted.length} ${word}, ${dateSpan(sorted[0].when, sorted[sorted.length - 1].when)}`;
  }
  sorted.forEach((v, i) => {
    const li = document.createElement('li');
    li.className = 'q-card';
    const still = document.createElement(v.poster ? 'img' : 'div');
    still.className = 'q-still';
    if (v.poster) {
      still.src = v.poster;
      still.alt = '';
    }
    const when = document.createElement('p');
    when.className = 'q-when';
    when.textContent = labels[i];
    const file = document.createElement('p');
    file.className = 'mono dim small q-file';
    file.textContent = v.fileName;
    file.title = v.fileName;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'text-btn';
    btn.textContent = 'Remove';
    btn.setAttribute('aria-label', `Remove ${v.fileName}`);
    btn.addEventListener('click', () => removeVisit(v.order));
    li.append(still, when, file, btn);
    list.append(li);
  });

  const ready = visits.length > 0 && !placeError($('#place-name').value, known);
  $('#save-row').hidden = visits.length === 0;
  const details = $('#manifest-details');
  details.hidden = !ready;
  if (ready) {
    const manifest = buildManifest({ title: $('#place-name').value, known, visits });
    $('#manifest-json').textContent = `${JSON.stringify(manifest, null, 2)}\n`;
  }
};

const renderVideo = () => {
  const video = $('#preview');
  const has = Boolean(currentFile);
  $('#stage').classList.toggle('empty', !has);
  $('#stage').classList.toggle('ready', Boolean(meta?.width));
  $('#stage').classList.toggle('portrait', Boolean(meta && meta.height > meta.width));
  $('#drop-empty').hidden = has;
  $('#replace-video').hidden = !has;
  $('#play-toggle').hidden = !meta?.width;
  video.hidden = !has;
  const when = $('#when-date').value
    ? formatDate($('#when-time').value ? joinWhen($('#when-date').value, $('#when-time').value) : $('#when-date').value)
    : '';
  $('#meta-when').textContent = has ? when : '';
  const bits = [];
  if (Number.isFinite(meta?.duration)) bits.push(formatClock(meta.duration));
  if (meta?.width) bits.push(`${meta.width}×${meta.height}`);
  if (currentFile) bits.push(formatBytes(currentFile.size));
  let line = bits.join(', ');
  if (extraNote) line = line ? `${line}. ${extraNote}` : extraNote;
  $('#meta-file').textContent = line;
  $('#file-meta').hidden = !has && !line;
  if (has) {
    $('#play-toggle').textContent = video.paused ? 'Play' : 'Pause';
  }
};

const render = () => {
  $('#place-hint').textContent = placeHint($('#place-name').value, known);
  renderErrors();
  renderVideo();
  renderQueue();
};

const bindVideo = () => {
  const video = $('#preview');
  video.addEventListener('error', () => {
    if (!currentFile) return;
    meta = null;
    extraNote = 'This browser could not play that file. You can still add the visit.';
    render();
  });
  video.addEventListener('loadedmetadata', () => {
    if (!video.videoWidth) {
      extraNote = 'This browser could not play that file. You can still add the visit.';
      render();
      return;
    }
    meta = { duration: video.duration, width: video.videoWidth, height: video.videoHeight };
    const t = Number.isFinite(video.duration) ? Math.min(0.4, video.duration * 0.12) : 0;
    if (t > 0.05) {
      const onSeek = () => {
        video.removeEventListener('seeked', onSeek);
        poster = capturePoster();
        if (!reduceMotion) video.play().catch(() => {});
        render();
      };
      video.addEventListener('seeked', onSeek);
      video.currentTime = t;
    } else if (!reduceMotion) {
      video.play().catch(() => {});
    }
    render();
  });
  video.loop = !reduceMotion;
  video.addEventListener('play', renderVideo);
  video.addEventListener('pause', renderVideo);
};

const bindDrag = () => {
  const stage = $('#stage');
  const veil = $('#veil');
  const over = (on) => {
    stage.classList.toggle('over', on);
    veil.hidden = !on;
  };
  document.addEventListener('dragenter', (e) => {
    if (!document.body.classList.contains('uploading')) return;
    e.preventDefault();
    dragDepth += 1;
    over(true);
  });
  document.addEventListener('dragover', (e) => {
    if (document.body.classList.contains('uploading')) e.preventDefault();
  });
  document.addEventListener('dragleave', () => {
    if (!document.body.classList.contains('uploading')) return;
    dragDepth -= 1;
    if (dragDepth <= 0) {
      dragDepth = 0;
      over(false);
    }
  });
  document.addEventListener('drop', (e) => {
    if (!document.body.classList.contains('uploading')) return;
    e.preventDefault();
    dragDepth = 0;
    over(false);
    if (e.dataTransfer?.files?.length) takeFiles(e.dataTransfer.files);
  });
};

export const showUpload = (places) => {
  known = places ?? [];
  document.body.classList.add('uploading');
  document.title = 'Add a visit - Back in Memories';
  $('#upload').hidden = false;
  const list = $('#known-places');
  for (const p of known) {
    const opt = document.createElement('option');
    opt.value = p.title;
    list.append(opt);
  }
  $('#when-date').value = today();
  $('#when-time').value = nowTime();
  bindVideo();
  bindDrag();

  $('#file').addEventListener('change', () => {
    if ($('#file').files?.length) takeFiles($('#file').files);
  });
  $('#stage').addEventListener('click', (e) => {
    if (e.target.closest('label, button, a, input')) return;
    if (!currentFile) {
      $('#file').click();
      return;
    }
    const video = $('#preview');
    if (!meta?.width) return;
    if (video.paused) video.play().catch(() => {});
    else video.pause();
  });
  $('#stage').addEventListener('keydown', (e) => {
    if (currentFile || e.target.closest('label, button, a, input')) return;
    if (e.key !== 'Enter' && e.key !== ' ') return;
    e.preventDefault();
    $('#file').click();
  });
  $('#replace-video').addEventListener('click', () => $('#file').click());
  $('#play-toggle').addEventListener('click', () => {
    const video = $('#preview');
    if (video.paused) video.play().catch(() => {});
    else video.pause();
  });
  for (const [key, { input }] of Object.entries(FIELD)) {
    if (key === 'video') continue;
    $(input).addEventListener('blur', () => { touched.add(key); render(); });
    $(input).addEventListener('input', render);
  }
  $('#visit-form').addEventListener('submit', (e) => {
    e.preventDefault();
    submitted = true;
    videoReject = '';
    const errors = currentErrors();
    render();
    if (Object.keys(errors).length) {
      $('#form-errors').focus();
      return;
    }
    addVisit();
  });
  $('#save-place').addEventListener('click', savePlace);
  render();
};
