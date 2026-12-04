// node --test viewer/tests   (pure functions only: no browser, no GPU)
import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as S from '../src/state.js';

const close = (a, b, eps = 1e-9) => assert.ok(Math.abs(a - b) < eps, `${a} != ${b}`);

test('blend weights always sum to 1 and peak at whole dates', () => {
  for (const t of [0, 0.3, 1, 1.5, 2.99, 4, -1, 9]) {
    const w = S.blendWeights(5, t);
    close(w.reduce((a, b) => a + b, 0), 1);
    assert.ok(w.every((x) => x >= 0));
  }
  assert.deepEqual(S.blendWeights(3, 1), [0, 1, 0]);
  assert.deepEqual(S.blendWeights(3, 0.25).map((x) => +x.toFixed(2)), [0.75, 0.25, 0]);
});

test('only the nearest date shows clips', () => {
  const scene = { dates: [{ id: 'a' }, { id: 'b' }], clips: [{ id: 'k1', capture: 'a' }, { id: 'k2', capture: 'b' }] };
  assert.deepEqual(S.clipsAt(scene, 0.4).map((c) => c.id), ['k1']);
  assert.deepEqual(S.clipsAt(scene, 0.6).map((c) => c.id), ['k2']);
});

test('time-lapse rests on each date, glides between, and stops at the end', () => {
  assert.equal(S.timelapseT(0, 4), 0);
  assert.equal(S.timelapseT(1.0, 4), 0);              // still resting
  const mid = S.timelapseT(1.4 + 0.45, 4);
  assert.ok(mid > 0.4 && mid < 0.6);
  assert.equal(S.timelapseT(2.3, 4), 1);
  assert.equal(S.timelapseT(1000, 4), 3);
  let prev = -1;                                      // never goes backwards
  for (let e = 0; e < 12; e += 0.05) { const t = S.timelapseT(e, 4); assert.ok(t >= prev); prev = t; }
});

test('OpenCV pose -> three.js matrix flips y and z axes and keeps the position', () => {
  const c2w = [1, 0, 0, 5, 0, 1, 0, 6, 0, 0, 1, 7, 0, 0, 0, 1];  // identity rotation at (5, 6, 7)
  const m = S.cvToThreeMatrix(c2w);
  assert.deepEqual(m, [1, 0, 0, 0, -0, -1, -0, 0, -0, -0, -1, 0, 5, 6, 7, 1]);
});

test('a clip screen sits `distance` in front of its camera and fills the view', () => {
  const c2w = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];   // OpenCV camera at origin looking down +z
  const p = S.screenPlacement(c2w, 90, 0.5, 2);
  close(p.matrix[14], 2);                                         // in front along +z (OpenCV forward)
  close(p.height, 4);                                             // 2 * 2 * tan(45 deg)
  close(p.width, 2);
});

test('coverage is 0 for a filmed viewpoint and grows with distance and angle', () => {
  const cams = [[0, 0, 0, 0, 0, 1]];
  close(S.coverageScore(cams, [0, 0, 0], [0, 0, 1], 1), 0);
  assert.ok(S.coverageScore(cams, [1, 0, 0], [0, 0, 1], 1) > 0.9);
  close(S.coverageScore(cams, [0, 0, 0], [0, 0, -1], 1), 0.5 * Math.PI);
  assert.equal(S.coverageScore([], [0, 0, 0], [0, 0, 1], 1), Infinity);
});

test('a camera cone has its apex at the camera and opens along the view direction', () => {
  const pts = S.frustumLines([0, 0, 0, 0, 0, -1], 90, 0.5, 1);     // looking down -z, 90 deg tall, portrait
  assert.equal(pts.length, 48);                                    // 8 segments x 2 points x 3 numbers
  assert.deepEqual(pts.slice(0, 3), [0, 0, 0]);                    // first segment starts at the apex
  const corner = pts.slice(3, 6);
  close(corner[2], -1);                                            // image plane 1 unit ahead
  close(Math.abs(corner[1]), 1);                                   // half-height = tan(45 deg)
  close(Math.abs(corner[0]), 0.5);                                 // half-width = half-height x aspect
});

test('cones fade out near the eye', () => {
  assert.equal(S.coneFade(0, 1), 0);
  assert.equal(S.coneFade(0.05, 1), 0);
  close(S.coneFade(0.16, 1), 0.5);
  assert.equal(S.coneFade(2, 1), 1);
});

test('cones hide in a filmed view and appear when you pull back', () => {
  assert.equal(S.conesOpacity(0), 0);
  assert.equal(S.conesOpacity(0.3), 0);
  close(S.conesOpacity(0.6), 0.5);
  assert.equal(S.conesOpacity(Infinity), 1);
});

test('a clip video hides at its own filming spot unless you stepped into it', () => {
  assert.equal(S.clipScreenOpacity(0.1, 1, false), 0);
  assert.equal(S.clipScreenOpacity(0.1, 1, true), 1);
  assert.equal(S.clipScreenOpacity(2, 1, false), 1);
});

test('the start view is the frame that sees most of what the visit filmed', () => {
  // three frames along x all look at +z; a fourth at the side looks away (-x): the middle one sees the most
  const cams = [[-0.2, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 1], [0.2, 0, 0, 0, 0, 1], [1, 0, 0, 1, 0, 0]];
  assert.equal(S.bestView(cams, 1), 1);
  assert.equal(S.bestView([], 1), -1);
  // a mis-placed frame far outside the walk sees "everything" in its narrow cone, but must never be the start
  const withOutlier = [...cams, [0, -3, -3, 0, 0.7, 0.7]];
  assert.equal(S.bestView(withOutlier, 1), 1);
  assert.equal(S.inlierCams(withOutlier, 1).length, 4);
  // a frame looking at the floor is skipped when level ones exist
  const withFloor = [[0, 0, 0, 0, -1, 0.1], ...cams];
  assert.equal(S.bestView(withFloor, 1), 2);
});

test('screen field of view: a landscape screen shows the filmed width plus half, never taller than filmed', () => {
  const filmedW = 2 * Math.atan(0.5625 * Math.tan(Math.PI / 6)) * 180 / Math.PI;   // portrait phone, 60 deg tall
  const v = S.viewFov(60, 0.5625, 16 / 9);
  const w = 2 * Math.atan((16 / 9) * Math.tan((v * Math.PI) / 360)) * 180 / Math.PI;
  close(w, 1.5 * filmedW, 1e-6);
  close(S.viewFov(60, 0.5625, 0.5625), 60);                                         // a phone sees what the phone saw
  assert.equal(S.viewFov(48, 1.33, 0 / 0), 48);                                     // hidden 0x0 window: no NaN
});

test('demo: the glide follows the filmed path smoothly and the overview looks at the middle', () => {
  const cams = Array.from({ length: 11 }, (_, k) => [k / 10, 0, 0, 0, 0, 1]);   // a straight walk along x
  const start = S.pathPose(cams, 0, 0);
  const mid = S.pathPose(cams, 0.5, 2);
  close(start[0], 0);
  close(mid[0], 0.5);
  close(Math.hypot(mid[3], mid[4], mid[5]), 1);
  const floor = [[0, 0, 0, 0, -1, 0.05], [0.05, 0, 0, 0, -1, 0.05]];
  assert.equal(S.walkPath([...floor, ...cams], 1).length, 11);   // the floor-facing frames are left out
  const o = S.overviewPose(cams, 1);                     // just past one end of the walk, looking back across it
  assert.ok(o[1] > 0 && o[1] < 0.2);                     // about eye height (slightly above the filmed path)
  assert.ok(o[0] < 0 || o[0] > 1);                       // just beyond the end of the walk, not off in the distance
  assert.ok(Math.abs(o[0] - 0.5) < 0.8);
  const toMiddle = [0.5 - o[0], -0.05 - o[1], 0 - o[2]];
  const len = Math.hypot(...toMiddle);
  close(toMiddle.reduce((s, x, j) => s + (x / len) * o[3 + j], 0), 1, 1e-9);   // and looks at the middle
});

test('demo: watch time from the spot every visit filmed, and ask a question that has an answer', () => {
  const a = { id: 'v1', cameras: [[0, 0, 0, 0, 0, 1], [5, 0, 0, 0, 0, 1]], objects: ['wok'] };
  const b = { id: 'v2', cameras: [[5, 0, 0, 0, 0, 1]], objects: ['pot'] };
  assert.equal(S.sharedView([a, b], 1), 1);              // only the second spot was filmed on both visits
  const scene = { title: 'Kitchen - sample', dates: [a, b], clips: [{ id: 'k', c2w: [1], video: 'k.mp4', title: 'Wok', tags: ['black_wok'] }] };
  assert.equal(S.demoQuestion(scene), 'what changed between v1 and v2?');
  assert.equal(S.demoQuestion({ ...scene, dates: [a, { ...b, objects: ['wok'] }] }), 'show me the black wok');
  const steps = S.demoScript(scene);
  assert.deepEqual(steps.map((s) => s.kind), ['intro', 'walk', 'overview', 'time', 'clip', 'ask', 'end']);
  assert.ok(steps.every((s) => s.ms > 0 && s.caption));
  assert.match(steps[0].caption, /^Kitchen: 2 visits/);
});

test('the walk looks along the path, lower than the phone, with a wide view of the room', () => {
  const cams = Array.from({ length: 21 }, (_, k) => [k * 0.4, 1.5, 0, 0, -0.4, 0.9]);
  const w = S.walkerPose(cams, 0.5, 2);
  close(w[1], 1.5 - 0.32);
  assert.ok(w[3] > 0.9);                                          // along the walk, not the phone's aim
  assert.ok(w[5] < 0.2);
  assert.ok(w[4] < 0 && w[4] > -0.2);                             // a small glance down
  close(Math.hypot(w[3], w[4], w[5]), 1);
  assert.ok(S.WALK_FOV > 60);
  const loop = Array.from({ length: 40 }, (_, k) => {
    const a = (k / 40) * Math.PI * 2;
    return [4 * Math.cos(a), 1, 4 * Math.sin(a), 0, 0, 1];
  });
  const inside = S.walkerPose(loop, 0, 1);
  assert.ok(Math.hypot(inside[0], inside[2]) < 3.5);   // stepped in off the filmed loop
});

test('a long scan is walked through, and a short visit stays at 15 seconds', () => {
  const lap = Array.from({ length: 800 }, (_, k) => {
    const a = k * 0.15;
    return [4 * Math.cos(a), 0, 4 * Math.sin(a), 0, 0, 1];
  });
  const long = S.demoScript({ title: 'Lounge', dates: [{ cameras: lap }], clips: [], room_scale: 12 });
  const walk = long.find((s) => s.kind === 'walk');
  assert.equal(walk.ms, 180000);
  assert.match(walk.caption, /Walking into the room/);
  const few = Array.from({ length: 12 }, (_, k) => [k * 0.3, 0, 0, 0, 0, 1]);
  const short = S.demoScript({ title: 'Kitchen', dates: [{ cameras: few }], clips: [], room_scale: 8 });
  assert.equal(short.find((s) => s.kind === 'walk').ms, 15000);
});

test('the paths of a visit with several walks are never joined across the room', () => {
  const cams = [[0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 1], [9, 0, 0, 0, 0, 1], [9, 1, 0, 0, 0, 1], [9, 2, 0, 0, 0, 1]];
  const d = { cameras: cams, cam_walk: [0, 0, 1, 1, 1] };
  assert.deepEqual(S.walkGroups(d).map((g) => g.length), [2, 3]);
  assert.equal(S.mainWalk(d).length, 3);
  assert.equal(S.pathSegments(d).length, (1 + 2) * 6);         // three segments, none from (1,0,0) to (9,0,0)
  assert.equal(S.pathSegments({ cameras: cams }).length, 4 * 6);   // one walk: every step is drawn
});

test('a visit filmed with two lenses gives each frame its own field of view', () => {
  const d = { fov_y: 60.2, cam_fov: [60.2, 60.2, 90.1] };
  assert.equal(S.frameFov(d, 2), 90.1);
  assert.equal(S.frameFov({ fov_y: 61 }, 2), 61);
  assert.equal(S.frameFov({}, 0), 60);
  assert.equal(S.lensText(d), '60° and 90° vertical views');
  assert.equal(S.lensText({ cam_fov: [60.48, 60.59, 90.33, 90.38] }), '60° and 90° vertical views');   // two walks per lens
  assert.equal(S.lensText({ fov_y: 61.2 }), '61° vertical view');
});

test('start screen: date spans, card timelines and order', () => {
  assert.match(S.dateSpan('2026-09-05', '2026-10-31'), /Sep 5, 2026 to Oct 31, 2026/);
  assert.match(S.dateSpan('2026-11-18T17:08', '2026-11-18T21:20'), /2026, 5:08.* to 9:20/);
  assert.deepEqual(S.visitTicks(['2026-01-01', '2026-01-03', '2026-01-11']).map((x) => +x.toFixed(2)), [0, 0.2, 1]);
  assert.deepEqual(S.visitTicks(['2026-01-01', '2026-01-01', '2026-01-01']), [0, 0.5, 1]);   // same moment: spread out
  const ps = [{ title: 'B', splats: 0, dates: 9 }, { title: 'A', splats: 2, dates: 2 }, { title: 'C', splats: 5, dates: 5 }];
  assert.deepEqual([...ps].sort(S.placeOrder).map((p) => p.title), ['C', 'A', 'B']);
});

test('the automatic count needs no typed question', () => {
  const scene = { dates: [{ id: 'v1', date: '2026-11-18T17:08' }, { id: 'v3', date: '2026-11-18T21:20' }] };
  const items = S.describeChanges(scene, {
    steps: [{ before: 'v1', after: 'v3', lines: ['2 chairs are missing'] },
            { before: 'v3', after: 'v4', lines: [] }],
  });
  assert.equal(items[0].date, 1);
  assert.match(items[0].text, /Nov 18, 2026, 5:08 PM to 9:20 PM/);
  assert.equal(items[1].text, '2 chairs are missing');
  assert.equal(items.length, 2);
});

test('what changed between visits, and title splitting', () => {
  assert.deepEqual(S.diffObjects(['wok', 'pot'], ['pot', 'cake']), { added: ['cake'], removed: ['wok'] });
  assert.deepEqual(S.splitTitle('Kitchen - SceneDiff sample (5 visits)'), { name: 'Kitchen', detail: 'SceneDiff sample (5 visits)' });
  assert.deepEqual(S.splitTitle('Lounge'), { name: 'Lounge', detail: '' });
  assert.equal(S.qualityBar(35), 1);
  assert.equal(S.qualityBar(undefined), 0);
  assert.notEqual(S.visitColor(1), '#4FE3FF');                     // cyan is reserved for clips
});

test('nearest filmed camera weighs position and viewing direction', () => {
  const cams = [[0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 1], [0.1, 0, 0, 0, 0, -1]];
  assert.equal(S.nearestCamera(cams, [0.9, 0, 0], [0, 0, 1], 1), 1);
  assert.equal(S.nearestCamera(cams, [0.1, 0, 0], [0, 0, -1], 1), 2);           // same spot, facing the other way
  assert.equal(S.nearestCamera([], [0, 0, 0], [0, 0, 1], 1), -1);
});

test('reducer returns new objects and never mutates the old state', () => {
  const scene = { dates: [{ id: 'a', splat: 'x' }, { id: 'b' }] };
  const s0 = Object.freeze(S.initialState(scene));
  assert.equal(s0.mode, 'splat');
  const s1 = S.update(s0, { type: 'setTime', t: 1 });
  assert.notEqual(s1, s0);
  assert.equal(s0.t, 0);
  assert.equal(s1.t, 1);
  assert.equal(S.update(s1, { type: 'nonsense' }), s1);
  assert.equal(S.update(s1, { type: 'toggleMode' }).mode, 'points');
  assert.equal(S.initialState(scene, { guide: true }).guide, true);
  assert.equal(S.update(S.update(s0, { type: 'showGuide' }), { type: 'hideGuide' }).guide, false);
  const playing = S.update(s1, { type: 'play', now: 10_000 });
  assert.equal(playing.playing, true);
  assert.equal(S.update(playing, { type: 'tick', now: 10_000, n: 2 }).t, 1);   // continues from date 1
});

test('visit times: same-day visits show times, other days show dates', () => {
  assert.match(S.formatDate('2026-11-18T17:08'), /2026.*5:08/);
  assert.doesNotMatch(S.formatDate('2026-11-18'), /:/);
  const oneDay = S.tickLabels(['2026-11-18T17:08', '2026-11-18T21:20']);
  assert.ok(oneDay.every((l) => /:/.test(l) && !/2026/.test(l)));            // times only
  const mixed = S.tickLabels(['2026-09-05', '2026-10-01T09:00', '2026-10-01T18:30', '2026-10-02T08:00']);
  assert.doesNotMatch(mixed[0], /:/);
  assert.match(mixed[1], /:/);                                                 // a day with two visits keeps times
  assert.doesNotMatch(mixed[3], /:/);                                          // a lone visit shows only its date
});

test('timeline labels stay short: no year in one year, the date only on a day\'s first visit', () => {
  const lounge = ['2026-11-18T17:08', '2026-11-18T17:19', '2026-11-24T12:48', '2026-12-01T16:22', '2026-12-01T19:08'];
  const t = S.timelineLabels(lounge);
  assert.ok(t.every((l) => !/2026/.test(l)));
  assert.match(t[0], /Nov 18.*5:08/);
  assert.match(t[1], /5:19/);
  assert.doesNotMatch(t[1], /Nov/);                                             // same day: the time is enough
  assert.match(t[2], /Nov 24/);
  assert.doesNotMatch(t[2], /:/);                                               // a lone visit shows only its date
  assert.match(t[3], /Dec 1.*4:22/);
  assert.match(S.timelineLabels(['2025-12-30', '2026-01-02'])[0], /2025/);      // two years keep the year
  assert.ok(S.timelineLabels(['2026-11-18T17:08', '2026-11-18T21:20']).every((l) => /:/.test(l) && !/Nov/.test(l)));
  assert.deepEqual(S.labelOrder(lounge, 4), [4, 0, 2, 3, 1]);                   // shown visit, day starts, the rest
});

test('fitLabels keeps labels in order and drops the ones that would overlap', () => {
  const boxes = [[0, 100], [80, 140], [150, 200], [190, 260]];
  assert.deepEqual(S.fitLabels(boxes, [0, 1, 2, 3]), [true, false, true, false]);
  assert.deepEqual(S.fitLabels(boxes, [1, 0, 2, 3]), [false, true, true, false]);
  let seed = 7;
  const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  for (let run = 0; run < 200; run += 1) {                                      // property: kept labels never touch
    const bs = Array.from({ length: 2 + Math.floor(rand() * 10) }, () => { const l = rand() * 500; return [l, l + 10 + rand() * 120]; });
    const order = bs.map((_, i) => i).sort(() => rand() - 0.5);
    const kept = S.fitLabels(bs, order, 4);
    assert.equal(kept[order[0]], true);                                         // the first one tried always shows
    for (let a = 0; a < bs.length; a += 1) {
      for (let b = a + 1; b < bs.length; b += 1) {
        if (kept[a] && kept[b]) assert.ok(bs[a][1] + 4 <= bs[b][0] || bs[b][1] + 4 <= bs[a][0]);
      }
    }
  }
});

test('Prolog answers become clickable items pointing at dates and clips', () => {
  const scene = { dates: [{ id: 'v1' }, { id: 'v2' }] };
  const items = S.describeAnswer(scene, { kind: 'clips', clips: [{ id: 'k', title: 'Wok', capture: 'v2', date: '2026-09-19' }] });
  assert.equal(items[0].date, 1);
  assert.equal(items[0].clip, 'k');
  const diff = S.describeAnswer(scene, { kind: 'difference', from: { capture: 'v1', date: '2026-09-05' },
    to: { capture: 'v2', date: '2026-09-19' }, added: ['black_wok'], removed: [] });
  assert.equal(diff.length, 2);
  assert.match(diff[1].text, /\+ black wok/);
  assert.deepEqual(S.describeAnswer(scene, { kind: 'unknown' }), []);
});

test('An empty "what changed?" says why instead of finding nothing', () => {
  const none = { kind: 'events', events: [] };
  const timeline = { query: 'timeline' };
  const one = { dates: [{ id: 'v1', date: '2026-11-24T16:23', objects: ['wall_clock', 'curved_sofa'] }] };
  const [head, seen] = S.describeAnswer(one, none, timeline);
  assert.match(head.text, /Only one visit so far \(Nov 24, 2026, 4:23\s?PM\)/);
  assert.equal(head.date, 0);
  assert.equal(seen.text, 'Seen: wall clock, curved sofa');
  const same = { dates: [{ id: 'v1', date: '2026-09-05', objects: ['wok'] }, { id: 'v2', date: '2026-09-19', objects: ['wok'] }] };
  assert.match(S.describeAnswer(same, none, timeline)[0].text, /No changes across the 2 visits/);
  assert.equal(S.describeAnswer({ dates: [{ id: 'v1', date: '2026-09-05' }] }, none, timeline).length, 1);   // nothing tagged
  assert.deepEqual(S.describeAnswer(one, none, { query: 'history', thing: 'sofa' }), []);   // other questions stay empty
  assert.deepEqual(S.describeAnswer(one, none), []);
});
