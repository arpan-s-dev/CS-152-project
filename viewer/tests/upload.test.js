import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as U from '../src/upload-model.js';

const known = [
  { place: 'student_lounge', title: 'Student lounge' },
  { place: 'kitchen', title: 'Kitchen' },
];

test('place names become ids the viewer can open', () => {
  assert.equal(U.placeSlug('Student lounge'), 'student_lounge');
  assert.equal(U.placeSlug('  Café  '), 'cafe');
  assert.equal(U.placeSlug('2nd bedroom'), 'p_2nd_bedroom');
  assert.equal(U.placeSlug('---'), '');
});

test('a known room keeps its id, a new name starts a place', () => {
  assert.equal(U.resolvePlace('Student Lounge', known), 'student_lounge');
  assert.equal(U.resolvePlace('Kitchen', known), 'kitchen');
  assert.equal(U.resolvePlace('Woodshop', known), 'woodshop');
  assert.equal(U.placeHint('Student lounge', known), 'This visit joins Student lounge.');
  assert.equal(U.placeHint('Woodshop', known), 'This starts a new place.');
  assert.equal(U.placeHint('A', known), '');
});

test('a visit needs a video, a place, a date and a time that is not already used', () => {
  const visits = [{ when: '2026-12-01T19:08' }];
  assert.deepEqual(U.visitErrors({ place: 'Kitchen', date: '2026-12-01', time: '18:00', fileName: 'a.mp4', known }), {});
  const missing = U.visitErrors({ place: 'K', date: '', time: '', known });
  assert.equal(missing.video, 'Choose the phone video first.');
  assert.equal(missing.place, 'Name the place. Two letters is enough.');
  assert.ok(missing.date);
  assert.ok(missing.time);
  const clash = U.visitErrors({
    place: 'Kitchen', date: '2026-12-01', time: '19:08:00', fileName: 'b.mp4', visits, known,
  });
  assert.match(clash.time, /already uses this minute/);
});

test('the place file orders visits by time and keeps what is in the room', () => {
  const manifest = U.buildManifest({
    title: 'Student lounge',
    known,
    visits: [
      { order: 2, fileName: 'later.mp4', when: '2026-11-24T12:00', objects: ['wok on the stove', ''] },
      { order: 1, fileName: 'walk.mp4', when: '2026-11-18T17:08', objects: [] },
      { order: 3, fileName: 'walk.mp4', when: '2026-11-18T17:08', objects: ['person at the notice board'] },
    ],
  });
  assert.equal(manifest.place, 'student_lounge');
  assert.equal(manifest.target_fps, 5);
  assert.deepEqual(manifest.captures.map((c) => c.id), ['v1', 'v2', 'v3']);
  assert.equal(manifest.captures[0].video, '../../captures/walk.mp4');
  assert.equal(manifest.captures[1].video, '../../captures/walk-2.mp4');
  assert.equal(manifest.captures[0].objects, undefined);
  assert.deepEqual(manifest.captures[2].objects, ['wok on the stove']);
  assert.equal(manifest.captures[2].when, '2026-11-24T12:00');
});

test('video files are recognised by type or by name', () => {
  assert.equal(U.isVideoFile({ name: 'walk.MOV', type: '' }), true);
  assert.equal(U.isVideoFile({ name: 'clip.mp4', type: 'video/mp4' }), true);
  assert.equal(U.isVideoFile({ name: 'notes.txt', type: 'text/plain' }), false);
  assert.equal(U.isVideoFile({ name: 'photo.jpg', type: 'image/jpeg' }), false);
});

test('sizes and lengths read as clock time and file size', () => {
  assert.equal(U.formatClock(0), '0:00');
  assert.equal(U.formatClock(65), '1:05');
  assert.equal(U.formatClock(3661), '1:01:01');
  assert.equal(U.formatBytes(500), '500 B');
  assert.equal(U.formatBytes(1536), '1.5 KB');
  assert.equal(U.formatBytes(1024 * 1024), '1 MB');
  assert.equal(U.formatBytes(10 * 1024 * 1024), '10 MB');
});
