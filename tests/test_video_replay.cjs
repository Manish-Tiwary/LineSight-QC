const assert = require('node:assert/strict');
const test = require('node:test');
const {createPassageTracker, parseReplayLabels, compareReplay} = require('../web/video-replay.js');

const width = 40;
const background = new Uint8Array(width * 30);
const region = {x: 5, y: 5, width: 30, height: 20};

function part(x, value) {
 const frame = background.slice();
 for (let y = 10; y < 16; y++) frame.fill(value, y * width + x, y * width + x + 7);
 return frame;
}

test('a passage chooses the sharpest interior frame and tolerates one empty sample', () => {
 const tracker = createPassageTracker(background, width, region);
 const sharp = part(13, 210);
 assert.equal(tracker.sample(part(5, 255), .1), null);
 assert.equal(tracker.sample(part(10, 90), .2), null);
 assert.equal(tracker.sample(background, .3), null);
 assert.equal(tracker.sample(sharp, .4), null);
 assert.equal(tracker.sample(background, .5), null);
 const capture = tracker.sample(background, .6);
 assert.equal(capture.index, 1);
 assert.equal(capture.frame.time, .4);
 assert.equal(capture.frame.pixels, sharp);
 assert.equal(tracker.incomplete(), null);
});

test('an edge-only passage is counted without a capture and preserves numbering', () => {
 const tracker = createPassageTracker(background, width, region);
 tracker.sample(part(5, 180), .1);
 assert.equal(tracker.incomplete().index, 1);
 tracker.sample(background, .2);
 assert.deepEqual(tracker.sample(background, .3), {index: 1, start: .1, frame: null});
 tracker.sample(part(13, 160), .4);
 tracker.sample(background, .5);
 assert.equal(tracker.sample(background, .6).index, 2);
});

test('scattered background changes are ignored and two comparable objects are skipped', () => {
 const tracker = createPassageTracker(background, width, region);
 const speckles = background.slice();
 for (let y = 6; y < 24; y += 3) {
  for (let x = 6; x < 34; x += 3) speckles[y * width + x] = 255;
 }
 tracker.sample(speckles, .1);
 assert.equal(tracker.incomplete(), null);
 const other = part(22, 200);
 const twoParts = part(9, 200).map((value, i) => Math.max(value, other[i]));
 tracker.sample(twoParts, .2);
 tracker.sample(background, .3);
 assert.equal(tracker.sample(background, .4).frame, null);
});

test('label windows are sorted and reject overlap, invalid decisions, and duplicate IDs', () => {
 const good = {id: 'a', start: 0, end: 1, expected: 'accept'};
 const bad = {id: 'b', start: 1, end: 2, expected: 'reject'};
 const parse = entries => parseReplayLabels(JSON.stringify(entries), 3);
 assert.deepEqual(parse([bad, good]), [good, bad]);
 assert.throws(() => parse([good, {...bad, start: .8}]), /overlap/);
 assert.throws(() => parse([good, {...bad, id: ' a '}]), /unique/);
 assert.throws(() => parse([{...bad, expected: 'maybe'}]), /decision/);
 assert.throws(() => parse([{...bad, end: 4}]), /within the clip/);
 assert.deepEqual(parse([{...bad, defect: ' Scratch '}]), [{...bad, defect: 'Scratch'}]);
 assert.throws(() => parse([{...good, defect: 'Scratch'}]), /only name a defect/);
});

test('comparison counts decision, missed passage, unusable frame, duplicate, and extra errors', () => {
 const labels = ['accept', 'reject', 'accept', 'reject'].map((expected, i) => ({
  id: String(i + 1), start: i, end: i + 1, expected,
 }));
 const result = compareReplay(labels, [
  {time: .5, inspectionId: 'one', decision: 'reject'},
  {time: .75, inspectionId: 'two', decision: 'accept'},
  {time: 1, inspectionId: 'three', decision: 'accept'},
  {time: 2.5, inspectionId: null},
  {time: 4, inspectionId: 'four', decision: 'reject'},
 ]);
 assert.deepEqual(result.counts, {expected: 4, matched: 2, missed: 2, withoutFrame: 1,
  duplicateCaptures: 1, unexpectedCaptures: 1, falseRejects: 1, missedDefects: 1});
 assert.deepEqual(result.rows.map(row => row.result), ['False reject', 'Missed defect', 'No usable frame', 'Missed passage']);
 assert.equal(result.unexpected[0].inspectionId, 'four');
});
