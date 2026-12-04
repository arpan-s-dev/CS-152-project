// The imperative shell of the viewer: loads data, owns three.js / Spark objects, and on every change draws what the
// pure functions in state.js say. UI changes go through state.update (a reducer), never ad-hoc mutation.
import * as THREE from 'three';
import { SparkControls, SparkRenderer, SplatMesh } from '@sparkjsdev/spark';
import * as S from './state.js';
import { showHome } from './home.js';
import { showUpload } from './upload.js';

const $ = (sel) => document.querySelector(sel);
const params = new URLSearchParams(location.search);
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const pretty = (thing) => thing.replaceAll('_', ' ');
const setLoading = (text) => { $('#loading').textContent = text; $('#loading').hidden = !text; };

async function loadJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}

async function main() {
  if (params.has('upload')) {
    let known = [];
    try { known = await loadJSON('/api/places'); } catch { /* the form still works with no built places */ }
    setLoading('');
    showUpload(known);
    return;
  }
  const places = await loadJSON('/api/places');
  const place = params.get('place');
  if (!place || !places.length) { setLoading(''); showHome(places); return; }
  const base = `/data/${place}/`;
  const scene = await loadJSON(`${base}scene.json`);
  // optional: the stretches of the filmed walk the splat renders well (memories/tools/good_walk.py)
  const goodWalk = await loadJSON(`${base}walk.json`).catch(() => null);
  const n = scene.dates.length;
  const room = scene.room_scale || 1;

  // ---- masthead ---------------------------------------------------------------------------------------------------
  const { name, detail } = S.splitTitle(scene.title);
  $('#title').textContent = `${name}.`;
  document.title = `${name} - Back in Memories`;
  const count = /\bvisits?\b/.test(detail) ? '' : `${n} ${n === 1 ? 'visit' : 'visits'}, `;   // titles may already say "(2 visits)"
  $('#subtitle').textContent = `${detail ? `${detail}. ` : ''}${count}${S.dateSpan(scene.dates[0].date, scene.dates[n - 1].date)}.`;

  // ---- three.js + Spark ---------------------------------------------------------------------------------------
  const canvas = $('#c');
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
  renderer.setSize(window.innerWidth, window.innerHeight);
  const world = new THREE.Scene();
  world.background = new THREE.Color(0x020306);
  const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.01, 100);
  world.add(new SparkRenderer({ renderer }));
  const controls = new SparkControls({ canvas });
  controls.fpsMovement.moveSpeed = 0.4 * room;       // walk at a calm pace for this room (Spark's default: 1 unit/s)
  controls.pointerControls.scrollSpeed *= room;
  controls.pointerControls.slideSpeed *= room;

  // The screen shows what the phone filmed: its lens (field of view), and a start spot that sees most of the visit.
  const lensOf = (d, i = 0) => [S.frameFov(d, i, scene.camera?.fov_y), d.aspect ?? scene.camera?.aspect ?? 0.5625];
  let lens = lensOf(scene.dates[0], scene.dates[0].start_cam ?? Math.max(0, S.bestView(scene.dates[0].cameras ?? [], room)));
  const lensFov = () => S.viewFov(lens[0], lens[1], window.innerWidth / window.innerHeight);
  const fitLens = () => {
    camera.fov = lensFov();
    camera.aspect = window.innerHeight > 0 ? window.innerWidth / window.innerHeight : 16 / 9;   // hidden 0x0 window
    camera.updateProjectionMatrix();
  };
  const viewFrom = (cam) => {                         // cam = [x, y, z, fx, fy, fz] in viewer space, +Y up
    const pos = new THREE.Vector3().fromArray(cam, 0);
    const look = pos.clone().add(new THREE.Vector3().fromArray(cam, 3));
    return [pos, new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().lookAt(pos, look, new THREE.Vector3(0, 1, 0)))];
  };
  const firstCams = scene.dates[0].cameras ?? [];
  const k0 = scene.dates[0].start_cam ?? S.bestView(firstCams, room);
  if (k0 >= 0) {
    const [p, q] = viewFrom(firstCams[k0]);
    camera.position.copy(p);
    camera.quaternion.copy(q);
  } else if (scene.start_view) {
    new THREE.Matrix4().fromArray(S.cvToThreeMatrix(scene.start_view)).decompose(camera.position, camera.quaternion, new THREE.Vector3());
  }
  fitLens();

  // ---- per visit: photo-real splats, fast point cloud, and the cones where each frame was filmed --------------
  let loaded = 0;
  const total = scene.dates.filter((d) => d.splat).length + scene.dates.filter((d) => d.points).length;
  const tick = () => { loaded += 1; setLoading(loaded < total ? `loading ${loaded} of ${total}…` : ''); render(); };
  setLoading(total ? `loading 0 of ${total}…` : '');

  const lineMat = (color, opacity = 1) => new THREE.LineBasicMaterial({ color, transparent: true, opacity, depthWrite: false });
  const layers = scene.dates.map((d, i) => {
    const layer = { splat: null, points: null, cones: null, path: null };
    if (d.splat) {
      layer.splat = new SplatMesh({ url: base + d.splat, fileType: 'splat', onLoad: tick });
      layer.splat.visible = false;
      world.add(layer.splat);
    }
    if (d.points) {
      fetch(base + d.points).then((r) => r.arrayBuffer()).then((buf) => {
        const k = d.n_points;
        const g = new THREE.BufferGeometry();
        g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(buf, 0, k * 3), 3));
        g.setAttribute('color', new THREE.BufferAttribute(new Uint8Array(buf, k * 12, k * 3), 3, true));
        layer.points = new THREE.Points(g, new THREE.PointsMaterial({
          size: 0.006 * room, vertexColors: true, transparent: true, depthWrite: false }));
        layer.points.visible = false;
        world.add(layer.points);
        tick();
      });
    }
    const cams = d.cameras ?? [];
    if (cams.length) {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(
        cams.flatMap((c, j) => S.frustumLines(c, S.frameFov(d, j), d.aspect ?? 0.5625, 0.045 * room)), 3));
      const rgb = new THREE.Color(S.visitColor(i));
      layer.alpha = new Float32Array(cams.length * 16 * 4).map((_, k) => [rgb.r, rgb.g, rgb.b, 1][k % 4]);
      g.setAttribute('color', new THREE.BufferAttribute(layer.alpha, 4));   // per-vertex alpha: cones fade near the eye
      layer.apex = cams.map((c) => new THREE.Vector3(c[0], c[1], c[2]));
      layer.cones = new THREE.LineSegments(g, new THREE.LineBasicMaterial(
        { vertexColors: true, transparent: true, opacity: 0.85, depthWrite: false }));
      const p = new THREE.BufferGeometry();
      p.setAttribute('position', new THREE.Float32BufferAttribute(S.pathSegments(d), 3));
      layer.path = new THREE.LineSegments(p, lineMat(S.visitColor(i), 0.9));
      world.add(layer.cones, layer.path);
    }
    return layer;
  });

  // ---- memory clips: a cyan cone from where they were filmed, with the video on its face ----------------------
  const screenDist = 0.18 * room;                     // small screens read as clips in their cones, not billboards
  const screens = scene.clips.filter((c) => c.video && c.c2w).map((c) => {
    const video = Object.assign(document.createElement('video'),
      { src: base + c.video, muted: true, loop: true, playsInline: true, preload: 'metadata' });
    const tex = new THREE.VideoTexture(video);
    tex.colorSpace = THREE.SRGBColorSpace;
    const pl = S.screenPlacement(c.c2w, c.fov_y ?? scene.camera.fov_y, c.video_aspect ?? scene.camera.aspect, screenDist);
    // depthWrite off + drawn after the splats: a fading screen must never punch a black hole in the scene behind it
    const screen = new THREE.Mesh(new THREE.PlaneGeometry(pl.width, pl.height), new THREE.MeshBasicMaterial(
      { map: tex, transparent: true, side: THREE.DoubleSide, toneMapped: false, depthWrite: false }));
    screen.renderOrder = 10;
    screen.matrixAutoUpdate = false;
    screen.matrix.fromArray(pl.matrix);
    const apex = new THREE.Vector3(c.c2w[3], c.c2w[7], c.c2w[11]);
    const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]) =>
      new THREE.Vector3((a * pl.width) / 2, (b * pl.height) / 2, 0).applyMatrix4(screen.matrix));
    const wire = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(
      [0, 1, 2, 3].flatMap((k) => [apex, corners[k], corners[k], corners[(k + 1) % 4]])), lineMat(0x4fe3ff, 0.9));
    const group = new THREE.Group();
    group.add(screen, wire);
    group.visible = false;
    world.add(group);
    return { clip: c, video, group, screen, wire, apex, alpha: 0, dateIndex: scene.dates.findIndex((d) => d.id === c.capture) };
  });

  // ---- UI state (reducer) ------------------------------------------------------------------------------------
  let seenGuide = false;
  try { seenGuide = localStorage.getItem('bim-guide-seen') === '1'; } catch { /* private window: show the guide */ }
  let state = S.initialState(scene, { guide: !seenGuide && !params.has('noguide') && !params.has('demo') });
  const dispatch = (action) => { state = S.update(state, action); render(); };
  let shownDate = -1;                                 // the visit the HUD shows (render updates it)
  const closeGuide = () => {
    dispatch({ type: 'hideGuide' });
    try { localStorage.setItem('bim-guide-seen', '1'); } catch { /* fine: it shows again next time */ }
  };

  const slider = $('#time');
  slider.max = String(n - 1);
  const isos = scene.dates.map((d) => d.date);
  const labels = S.tickLabels(isos);                  // the visits list has room for the longer labels
  const short = S.timelineLabels(isos);
  $('#ticks').innerHTML = scene.dates.map((d, i) =>
    `<button class="tick" data-i="${i}" title="${esc(S.formatDate(d.date))}" aria-label="${esc(d.id)}, ${esc(S.formatDate(d.date))}" ` +
    `style="left:${n > 1 ? (100 * i) / (n - 1) : 0}%"><span>${esc(short[i])}</span></button>`).join('');
  // Labels of visits close together would overlap: keep the ones that fit, the shown visit's first (imperative shell
  // around the pure fitLabels). A hidden label keeps its tick mark, and its full date shows on hover.
  const fitTicks = (active) => {
    const ticks = [...document.querySelectorAll('.tick')];
    const kept = S.fitLabels(ticks.map((b) => { const r = b.getBoundingClientRect(); return [r.left, r.right]; }),
      S.labelOrder(isos, active));
    ticks.forEach((b, k) => b.classList.toggle('quiet', !kept[k]));
  };
  addEventListener('resize', () => fitTicks(Math.max(0, shownDate)));
  document.fonts?.ready.then(() => fitTicks(Math.max(0, shownDate)));
  $('#visits').innerHTML = scene.dates.map((d, i) => {
    const q = d.quality?.psnr;
    return `<li><button data-i="${i}" style="color:${S.visitColor(i)}"><span class="sw" style="background:${S.visitColor(i)}"></span>` +
      `<span class="lab">${esc(d.id)}  ${esc(labels[i])}</span><span class="bar"><i style="width:${100 * S.qualityBar(q)}%"></i></span>` +
      `<span class="val">${q ? `${q.toFixed(1)} dB` : 'preview'}</span></button></li>`;
  }).join('');

  if (n === 1) {    // one visit: nothing to slide between, so say how to get a timeline instead of offering dead controls
    slider.disabled = true;
    $('#play').hidden = true;
    $('#caption').textContent = 'One visit so far, so the timeline has nothing to slide between yet. Film this place ' +
      'again on another visit and it becomes a second point on the timeline.';
  }
  slider.addEventListener('input', () => dispatch({ type: 'setTime', t: Number(slider.value) }));
  const jump = (e) => {
    const i = e.target.closest('[data-i]')?.dataset.i;
    if (i !== undefined) dispatch({ type: 'setTime', t: Number(i) });
  };
  $('#ticks').addEventListener('click', jump);
  $('#visits').addEventListener('click', jump);
  $('#play').addEventListener('click', () => {
    if (state.playing) return dispatch({ type: 'stop' });
    if (state.t >= n - 1) dispatch({ type: 'setTime', t: 0 });
    dispatch({ type: 'play', now: performance.now() });
  });
  const hasSplats = scene.dates.some((d) => d.splat);
  $('#help').addEventListener('click', () => (state.guide ? closeGuide() : dispatch({ type: 'showGuide' })));
  $('#guide-ok').addEventListener('click', closeGuide);

  // ---- search (Prolog via the backend) -----------------------------------------------------------------------
  $('#changes').addEventListener('click', async () => {
    dispatch({ type: 'results', results: null, message: 'checking the visits…' });
    try {
      const r = await fetch(`/api/changes?place=${encodeURIComponent(place)}`).then((x) => x.json());
      if (r.error) return dispatch({ type: 'results', results: [], message: r.error });
      const items = S.describeChanges(scene, r);
      dispatch({ type: 'results', results: items,
                 message: r.demo ? 'demo data, not the automatic count'
                   : items.length ? 'automatic count, each object once' : 'no difference to report' });
    } catch (err) {
      dispatch({ type: 'results', results: [], message: String(err) });
    }
  });
  $('#search').addEventListener('submit', async (e) => {
    e.preventDefault();
    const q = $('#q').value.trim();
    if (!q) return;
    dispatch({ type: 'results', results: null, message: 'searching…' });
    try {
      const r = await fetch(`/api/ask?place=${encodeURIComponent(place)}&q=${encodeURIComponent(q)}`).then((x) => x.json());
      if (r.error) return dispatch({ type: 'results', results: [], message: r.error });
      const items = S.describeAnswer(scene, r.answer, r.request);
      dispatch({ type: 'results', results: items,
                 message: items.length ? `prolog: ${r.request.query}` : `nothing found (prolog: ${r.request.query})` });
    } catch (err) {
      dispatch({ type: 'results', results: [], message: String(err) });
    }
  });
  $('#results').addEventListener('click', (e) => {
    const li = e.target.closest('li');
    if (!li) return;
    const item = state.results[Number(li.dataset.k)];
    if (item.date >= 0) dispatch({ type: 'setTime', t: item.date });
    const s = screens.find((x) => x.clip.id === item.clip);
    if (s) enterMemory(s);
  });

  // ---- moving the camera: into a memory, or back to where a visit was filmed ---------------------------------
  let flight = null;
  let inside = null;                                  // the clip whose cone we flew into
  const flyTo = (toPos, toQuat, toFov = camera.fov) => {
    if (reduceMotion) {
      camera.position.copy(toPos); camera.quaternion.copy(toQuat); camera.fov = toFov; camera.updateProjectionMatrix();
      return;
    }
    flight = { from: camera.position.clone(), fromQ: camera.quaternion.clone(), fromFov: camera.fov,
               to: toPos, toQ: toQuat, toFov, t0: performance.now() };
  };
  const goToFilmedView = () => {                      // the filmed frame nearest to where you are, with its lens
    const d = scene.dates[S.dateIndexAt(n, state.t)];
    const fwd = camera.getWorldDirection(new THREE.Vector3());
    const i = S.nearestCamera(d.cameras ?? [], camera.position.toArray(), fwd.toArray(), room);
    if (i < 0) return;
    lens = lensOf(d, i);
    flyTo(...viewFrom(d.cameras[i]), lensFov());
  };
  $('#snap').addEventListener('click', goToFilmedView);
  $('#facts').addEventListener('click', (e) => {     // the visit card lists this visit's memories
    const id = e.target.closest('[data-clip]')?.dataset.clip;
    const s = screens.find((x) => x.clip.id === id);
    if (s) enterMemory(s);
  });
  $('#home').addEventListener('click', goToFilmedView);
  window.addEventListener('keydown', (e) => {
    if (e.target.closest?.('input, select, textarea') || e.ctrlKey || e.metaKey || e.altKey) return;
    if (!$('#tl-overlay').hidden) { if (e.key === 'Escape') closeTimelapse(); return; }   // the video has the keys
    const k = e.key.toLowerCase();
    if (k === 'd') return (demo ? stopDemo() : startDemo());
    if (demo) stopDemo();                             // any other key hands control back to you
    if (k === 'f') goToFilmedView();
    else if (k === 'p' && hasSplats) dispatch({ type: 'toggleMode' });
    else if (k === '?' || k === 'h') (state.guide ? closeGuide() : dispatch({ type: 'showGuide' }));
    else if (k === 'escape' && state.guide) closeGuide();
  });
  const enterMemory = (s) => {
    const toPos = new THREE.Vector3(); const toQuat = new THREE.Quaternion();
    new THREE.Matrix4().fromArray(S.cvToThreeMatrix(s.clip.c2w)).decompose(toPos, toQuat, new THREE.Vector3());
    toPos.add(new THREE.Vector3(0, 0, screenDist * 0.6).applyQuaternion(toQuat));   // just behind the filming spot
    flyTo(toPos, toQuat);
    for (const x of screens) x.video.muted = true;
    s.video.muted = false;
    s.video.currentTime = 0;
    s.video.play();
    inside = { s, at: toPos.clone() };
    const end = s.clip.end != null && s.clip.end >= 0 ? `${s.clip.start}–${s.clip.end} s of the walk` : 'its own video';
    $('#clip-title').textContent = s.clip.title;
    $('#clip-meta').textContent = `visit ${s.clip.capture}, ${S.formatDate(s.clip.date)}, ${end}`;
    $('#clip-label').hidden = false;
  };
  const raycaster = new THREE.Raycaster();
  let down = null;
  canvas.addEventListener('pointerdown', (e) => { down = [e.clientX, e.clientY]; });
  canvas.addEventListener('pointerup', (e) => {
    if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return;
    const p = new THREE.Vector2((e.clientX / window.innerWidth) * 2 - 1, -(e.clientY / window.innerHeight) * 2 + 1);
    raycaster.setFromCamera(p, camera);
    const shown = screens.filter((s) => s.group.visible && s.screen.material.opacity > 0.2);
    const hit = raycaster.intersectObjects(shown.map((s) => s.screen))[0];
    if (hit) enterMemory(screens.find((s) => s.screen === hit.object));
  });

  // ---- demo mode: plays the tour from state.demoScript; any click, scroll or key stops it ---------------------
  let demo = null;                                    // { steps, i, t0, playAt }
  const walkCams = goodWalk?.cameras?.length ? goodWalk.cameras    // the well-rendered stretches, when chosen
    : S.walkPath(S.mainWalk(scene.dates[0]), room);                 // else the filmed path: no mis-placed or floor-facing frames
  const walkSmoothing = () => Math.min(10, Math.max(2, Math.round(walkCams.length / 60)));
  // The walk's vertical view, widened in a narrow window so it still spans about 95 degrees across.
  const walkFov = () => {
    const across = 2 * Math.atan(Math.tan((95 / 2) * (Math.PI / 180)) / (window.innerWidth / window.innerHeight));
    return Math.min(105, Math.max(goodWalk?.fov_y ?? S.WALK_FOV, across * (180 / Math.PI)));
  };
  // A good stretch is walked exactly where the phone was and where it looked: that is where the splat is sharp.
  const stretchPose = (st, u) => {
    const cams = goodWalk.cameras.slice(st.seg[0], st.seg[1]);
    return S.pathPose(cams, u, Math.min(4, Math.max(1, Math.round(cams.length / 8))));
  };
  const typeQuestion = (q) => {                       // types the question like a person would, then asks it
    const box = $('#q');
    box.value = '';
    [...q].forEach((ch, i) => setTimeout(() => { if (demo) box.value += ch; }, 45 * i));
    setTimeout(() => { if (demo) $('#search').requestSubmit(); }, 45 * q.length + 300);
  };
  const startDemo = () => {
    dispatch({ type: 'hideGuide' });
    dispatch({ type: 'stop' });
    dispatch({ type: 'results', results: null, message: '' });
    leaveMemory();
    demo = { steps: S.demoScript(scene, goodWalk), i: -1, t0: 0, playAt: null };
    document.body.classList.add('demo-on');
    nextStep();
  };
  const stopDemo = () => {
    if (!demo) return;
    demo = null;
    flight = null;
    document.body.classList.remove('demo-on');
    $('#demo').hidden = true;
    $('#demo-btn').textContent = 'play demo';
  };
  const nextStep = () => {
    demo.i += 1;
    if (demo.i >= demo.steps.length) return stopDemo();
    const st = demo.steps[demo.i];
    demo.t0 = performance.now();
    $('#demo').hidden = false;
    $('#demo-btn').textContent = 'stop demo';
    $('#demo-step').textContent = `demo, step ${demo.i + 1} of ${demo.steps.length}`;
    $('#demo-text').textContent = st.caption;
    const d0 = scene.dates[0];
    lens = lensOf(d0);
    if (st.kind === 'intro') {
      dispatch({ type: 'setTime', t: 0 });
      const k = d0.start_cam ?? S.bestView(firstCams, room);
      if (k >= 0) flyTo(...viewFrom(firstCams[k]), lensFov());
    } else if (st.kind === 'walk' && st.seg) {
      dispatch({ type: 'setTime', t: 0 });
      flyTo(...viewFrom(stretchPose(st, 0)), walkFov());
    } else if (st.kind === 'walk') {
      dispatch({ type: 'setTime', t: 0 });
      if (walkCams.length) flyTo(...viewFrom(S.walkerPose(walkCams, 0, walkSmoothing())), S.WALK_FOV);
    } else if (st.kind === 'overview' && goodWalk?.overview) {
      flyTo(...viewFrom(goodWalk.overview), walkFov());   // the widest sharp view
    } else if (st.kind === 'overview') {
      if (walkCams.length) flyTo(...viewFrom(S.overviewPose(walkCams, room)), 60);
    } else if (st.kind === 'time') {
      dispatch({ type: 'setTime', t: 0 });
      const k = S.sharedView(scene.dates, room);
      if (k >= 0) flyTo(...viewFrom(firstCams[k]), lensFov());
      demo.playAt = performance.now() + 1400;         // land first, then play the time-lapse
    } else if (st.kind === 'clip') {
      const s = screens.find((x) => x.clip.id === st.clip);
      if (s) { dispatch({ type: 'setTime', t: s.dateIndex }); enterMemory(s); }
    } else if (st.kind === 'ask') {
      typeQuestion(st.question);
    } else if (st.kind === 'end') {
      leaveMemory();
      for (const x of screens) x.video.muted = true;
      goToFilmedView();
    }
  };
  const demoTick = (now) => {                         // called every frame while the demo runs
    const st = demo.steps[demo.i];
    const e = now - demo.t0;
    if (st.kind === 'walk' && !flight && walkCams.length) {
      const u = Math.min(1, Math.max(0, (e - 1200) / (st.ms - 1200)));
      const [p, q] = viewFrom(st.seg ? stretchPose(st, u) : S.walkerPose(walkCams, u, walkSmoothing()));
      camera.position.copy(p);
      camera.quaternion.copy(q);
      const fov = st.seg ? walkFov() : S.WALK_FOV;
      if (camera.fov !== fov) { camera.fov = fov; camera.updateProjectionMatrix(); }
    }
    if (demo.playAt && now >= demo.playAt) { demo.playAt = null; dispatch({ type: 'play', now }); }
    if (e >= st.ms) nextStep();
  };
  $('#demo-btn').addEventListener('click', () => (demo ? stopDemo() : startDemo()));
  $('#demo-stop').addEventListener('click', stopDemo);

  // ---- time-lapse video: rendered offline (memories/tools/timelapse.py) when the place has one -------------
  const tlUrl = `${base}timelapse.mp4`;
  fetch(tlUrl, { headers: { Range: 'bytes=0-0' } }).then((r) => { $('#tl-btn').hidden = !r.ok; }).catch(() => {});
  const closeTimelapse = () => { $('#tl-video').pause(); $('#tl-overlay').hidden = true; };
  $('#tl-btn').addEventListener('click', () => {
    stopDemo();
    dispatch({ type: 'stop' });
    const v = $('#tl-video');
    if (!v.src) v.src = tlUrl;
    $('#tl-overlay').hidden = false;
    v.currentTime = 0;
    v.play().catch(() => {});
  });
  $('#tl-close').addEventListener('click', closeTimelapse);
  document.addEventListener('pointerdown', (e) => {   // touching anything else takes over from the demo
    if (demo && !e.target.closest('#demo, #demo-btn')) stopDemo();
  }, true);
  canvas.addEventListener('wheel', () => stopDemo(), { passive: true });

  // ---- drawing state onto the scene and the HUD --------------------------------------------------------------
  function render() {
    const w = S.blendWeights(n, state.t);
    layers.forEach((layer, i) => {
      if (layer.splat) {
        layer.splat.visible = state.mode === 'splat' && w[i] > 0.01;
        layer.splat.opacity = w[i];
      }
      if (layer.points) {
        layer.points.visible = (state.mode === 'points' || !layer.splat) && w[i] > 0.01;
        layer.points.material.opacity = w[i];
      }
    });                                               // cones: drawn in the loop, they depend on where you stand
    for (const s of screens) {
      const wi = w[s.dateIndex] ?? 0;
      s.group.visible = wi > 0.5;
      s.alpha = Math.min(1, (wi - 0.5) * 2);          // screen and wire also depend on where you stand (loop)
      if (s.group.visible && s.video.paused) s.video.play().catch(() => {});
      if (!s.group.visible && !s.video.paused) s.video.pause();
    }
    slider.value = String(state.t);
    const di = S.dateIndexAt(n, state.t);
    $('#play').textContent = state.playing ? 'pause' : 'play time-lapse';
    $('#mode-note').hidden = state.mode === 'splat' || !hasSplats;
    $('#guide').hidden = !state.guide;
    $('#help').setAttribute('aria-expanded', String(state.guide));
    $('#message').textContent = state.message;
    $('#results').innerHTML = (state.results ?? []).map((it, k) =>
      `<li data-k="${k}" class="${it.clip ? 'clip' : ''}">${esc(it.text)}</li>`).join('');
    if (di !== shownDate) { shownDate = di; showVisit(di); }
  }

  function showVisit(i) {                             // HUD text for one visit (changes only when the date does)
    const d = scene.dates[i];
    const prev = i > 0 ? scene.dates[i - 1] : null;
    const diff = prev ? S.diffObjects(prev.objects ?? [], d.objects ?? []) : null;
    const changed = !prev ? 'first visit'
      : [...diff.added.map((o) => `<span class="plus">+ ${esc(pretty(o))}</span>`),
         ...diff.removed.map((o) => `<span class="minus">− ${esc(pretty(o))}</span>`)].join('<br>') || 'nothing tagged';
    const q = d.quality ?? {};
    const rows = [
      ['visit', `${esc(d.id)}, ${esc(S.formatDate(d.date))}`],
      ['lens', S.lensText(d)],
      ['splat', q.psnr ? `${q.psnr.toFixed(1)} dB on unseen frames` : 'fast preview only'],
      ['splats', d.n_splats ? d.n_splats.toLocaleString() : '—'],
      ['changed', changed],
      ['seen', (d.objects ?? []).map(pretty).map(esc).join(', ') || '—'],
      ['memories', screens.filter((x) => x.dateIndex === i).map((x) =>
        `<button class="mem" data-clip="${esc(x.clip.id)}">${esc(x.clip.title)}</button>`).join('') || 'none on this visit'],
    ];
    $('#facts').innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('');
    $('#count-n').textContent = String(d.n_frames ?? (d.cameras?.length ?? 0) * 2);
    $('#date-big').textContent = new Date(d.date.includes('T') ? d.date : `${d.date}T12:00:00`).toLocaleString(undefined,
      { weekday: 'short', month: 'short', day: 'numeric', year: 'numeric', ...(d.date.includes('T') ? { hour: 'numeric', minute: '2-digit' } : {}) });
    $('.tick-mark').style.background = S.visitColor(i);
    for (const b of document.querySelectorAll('.tick')) b.classList.toggle('on', Number(b.dataset.i) === i);
    fitTicks(i);
    for (const b of document.querySelectorAll('#visits button')) b.classList.toggle('on', Number(b.dataset.i) === i);
    if (inside && inside.s.dateIndex !== i) leaveMemory();
  }
  const leaveMemory = () => { inside = null; $('#clip-label').hidden = true; };

  // ---- loop ----------------------------------------------------------------------------------------------------
  const timer = new THREE.Timer();
  timer.connect(document);
  let lastHint = 0;
  renderer.setAnimationLoop(() => {
    timer.update();
    const now = performance.now();
    if (state.playing) dispatch({ type: 'tick', now, n });
    if (demo) demoTick(now);
    if (flight) {
      const k = Math.min(1, (now - flight.t0) / 1200);
      const e = k * k * (3 - 2 * k);
      camera.position.lerpVectors(flight.from, flight.to, e);
      camera.quaternion.slerpQuaternions(flight.fromQ, flight.toQ, e);
      camera.fov = flight.fromFov + (flight.toFov - flight.fromFov) * e;
      camera.updateProjectionMatrix();
      if (k >= 1) flight = null;
    } else {
      controls.update(camera);
      if (inside && camera.position.distanceTo(inside.at) > 0.25 * room) leaveMemory();
    }
    // How well the current visit filmed this viewpoint: 0 = filmed from right here.
    const d = scene.dates[S.dateIndexAt(n, state.t)];
    const fwd = camera.getWorldDirection(new THREE.Vector3());
    const score = S.coverageScore(d.cameras ?? [], camera.position.toArray(), fwd.toArray(), room);
    const w = S.blendWeights(n, state.t);
    const conesShown = demo?.steps[demo.i].kind === 'overview' ? 1 : S.conesOpacity(score);   // the demo shows the map
    layers.forEach((layer, i) => {                    // cones: hidden in a filmed view, drawn when you pull back
      if (!layer.cones) return;
      const a = conesShown * w[i];
      layer.cones.visible = layer.path.visible = a > 0.01;
      if (!layer.cones.visible) return;
      layer.cones.material.opacity = 0.8 * a;
      layer.path.material.opacity = 0.95 * a;
      layer.apex.forEach((p, k) => {                  // and the ones right next to the eye fade out
        const f = S.coneFade(p.distanceTo(camera.position), room);
        for (let v = 0; v < 16; v++) layer.alpha[(k * 16 + v) * 4 + 3] = f;
      });
      layer.cones.geometry.attributes.color.needsUpdate = true;
    });
    for (const s of screens) {                        // clip cones follow the same rule; their videos always show
      if (!s.group.visible) continue;
      const dist = s.apex.distanceTo(camera.position);
      const mine = inside?.s === s;                   // like the cones: hidden at a filmed view, shown when you pull back
      s.screen.material.opacity = s.alpha * (mine ? 1 : conesShown * S.clipScreenOpacity(dist, room, false));
      s.screen.visible = s.screen.material.opacity > 0.01;
      s.wire.material.opacity = 0.9 * s.alpha * conesShown * S.coneFade(dist, room);
    }
    if (now - lastHint > 300) {                       // is this viewpoint covered on the current visit?
      lastHint = now;
      $('#hint').hidden = !(score > 0.6) || !!flight || state.guide || !!demo;
      $('#hint-text').textContent = `This spot was not filmed on ${S.formatDate(d.date)}, so it may look smeared.`;
    }
    renderer.render(world, camera);
  });

  window.addEventListener('resize', () => {
    fitLens();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });
  Object.assign(window, { renderer, world, camera,
                          app: { scene, layers, screens, get state() { return state; }, dispatch, get demo() { return demo; } } });
  render();
  if (params.has('demo')) setTimeout(startDemo, 2500);   // from the start screen's "Play the demo": let splats load
  if (!hasSplats) {                                   // still building: say so, and reload once the splats exist
    $('#notice').hidden = false;
    setInterval(async () => {
      const s = await loadJSON(`${base}scene.json`).catch(() => null);
      if (s?.dates.some((d) => d.splat)) location.reload();
    }, 30000);
  }
}

main().catch((e) => { setLoading(`Could not load this place: ${e.message}`); console.error(e); });
