// The start screen: every built place as a card. Pure helpers live in state.js; this file only writes the DOM.
import * as S from './state.js';

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

const card = (p) => {
  const { name, detail } = S.splitTitle(p.title);
  const url = `?place=${encodeURIComponent(p.place)}`;
  const ticks = S.visitTicks((p.visits ?? [p.first, p.last]).filter(Boolean)).map((x, i) =>
    `<i style="left:${(100 * x).toFixed(2)}%;background:${S.visitColor(i)}"></i>`).join('');
  const ready = p.splats > 0;
  const quality = ready && p.psnr ? `${p.psnr.toFixed(1)} dB on unseen frames` : 'photo-real version still training';
  const pic = p.thumb
    ? `<img src="${esc(p.thumb)}" alt="" loading="lazy">`
    : '<span class="mono dim">picture after the first build</span>';
  return `<li class="card${ready ? '' : ' building'}">
    <a class="pic" href="${url}" tabindex="-1" aria-hidden="true">${pic}</a>
    <div class="card-body">
      <h2><a href="${url}">${esc(name)}.</a></h2>
      <p class="mono dim small">${esc(detail || `${p.dates} visits`)}</p>
      <div class="when" aria-label="${p.dates} visits">${ticks}</div>
      <p class="mono small facts">${p.dates} ${p.dates === 1 ? 'visit' : 'visits'}, ${esc(S.dateSpan(p.first, p.last))}<br>
        ${p.frames.toLocaleString()} frames placed, ${esc(quality)}</p>
      <div class="actions">${ready
        ? `<a class="btn" href="${url}">Explore</a><a class="btn quiet" href="${url}&amp;demo=1">Play the demo</a>`
        : `<a class="btn quiet" href="${url}">See the quick preview</a><span class="mono small building-note">still building</span>`}
      </div>
    </div>
  </li>`;
};

export const showHome = (places) => {
  document.body.classList.add('home');
  document.title = 'Back in Memories';
  $home().hidden = false;
  const list = [...places].sort(S.placeOrder);
  document.querySelector('#cards').innerHTML = list.map(card).join('');
  if (!list.length) {
    document.querySelector('.start-foot').textContent =
      'No places yet. Add a visit, save the place file, and build it with python -m memories build places/<name>/manifest.json.';
  }
};

const $home = () => document.querySelector('#start');
