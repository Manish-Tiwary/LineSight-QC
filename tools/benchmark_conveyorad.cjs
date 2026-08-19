/* Run the station passage tracker on a prepared ConveyorAD subset. */
const {spawnSync} = require('node:child_process');
const {readFileSync, writeFileSync} = require('node:fs');
const path = require('node:path');
const {createPassageTracker, compareReplay} = require('../web/video-replay.js');

const args = process.argv.slice(2);
const diagnostics = args.includes('--diagnostics');
const [subset, output, ffmpeg = 'ffmpeg', ...extra] = args.filter(arg => arg !== '--diagnostics');
if (!subset || !output || extra.length) {
 console.error('Usage: node tools/benchmark_conveyorad.cjs SUBSET REPORT [FFMPEG] [--diagnostics]');
 process.exit(2);
}

const width = 256, height = 160, replayFps = 10;
const pixels = width * height, frameBytes = pixels * 3;
const readJson = name => JSON.parse(readFileSync(name, 'utf8'));
const manifest = readJson(path.join(subset, 'manifest.json'));
const [x, y, zoneWidth, zoneHeight] = manifest.zone;
if (diagnostics && manifest.views.some(entry => entry.split !== 'development')) {
 throw new Error('Use a development-only subset for sampling diagnostics.');
}

function track(entry) {
 const directory = path.join(subset, entry.package);
 const {fps, sourceFrames, repeatedBookendFramesPerSide, fullyVisibleSourceFrames} =
  readJson(path.join(directory, 'provenance.json'));
 const video = spawnSync(ffmpeg, ['-nostdin', '-v', 'error', '-i', path.join(directory, 'clip.mp4'),
  '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1'], {maxBuffer: 64 * 1024 * 1024});
 if (video.error) throw video.error;
 if (video.status !== 0) throw new Error(video.stderr.toString());
 const frames = video.stdout.length / frameBytes;
 if (!Number.isInteger(frames) || frames === 0) throw new Error(`Invalid decoded frame count for ${entry.package}`);

 function grayscale(frame) {
  const offset = frame * frameBytes;
  return Uint8Array.from({length: pixels}, (_, i) => {
   const at = offset + i * 3;
   return Math.round(.299 * video.stdout[at] + .587 * video.stdout[at + 1] + .114 * video.stdout[at + 2]);
  });
 }

 function replay(rate) {
  const tracker = createPassageTracker(grayscale(0), width, {x, y, width: zoneWidth, height: zoneHeight});
  const observations = [], samples = [];
  for (let sample = 1; sample * fps < frames * rate; sample++) {
   const frame = Math.floor(sample * fps / rate);
   const sourceFrame = sourceFrames[Math.max(0, Math.min(sourceFrames.length - 1, frame - repeatedBookendFramesPerSide))];
   const passage = tracker.sample(grayscale(frame), sample / rate,
    diagnostics ? stats => samples.push({...stats, frame, sourceFrame}) : undefined);
   if (passage) observations.push({index: passage.index, time: passage.frame?.time ?? passage.start,
    inspectionId: passage.frame ? `tracker-${passage.index}` : null});
  }
  const incomplete = tracker.incomplete();
  if (incomplete) observations.push({index: incomplete.index, time: incomplete.start, inspectionId: null});
  const {counts, rows, unexpected} = compareReplay(entry.expectedPassages, observations);
  const {expected, matched, missed, withoutFrame, duplicateCaptures, unexpectedCaptures} = counts;
  const result = {counts: {expected, matched, missed, withoutFrame, duplicateCaptures, unexpectedCaptures},
   passages: rows.map(row => ({id: row.id, start: row.start, end: row.end,
    captureTime: row.primary?.time ?? null, secondsFromWindowStart: row.primary ? row.primary.time - row.start : null,
    observations: row.observations.map(({index, time, inspectionId}) => ({index, time, usable: !!inspectionId}))})),
   unexpected: unexpected.map(({index, time, inspectionId}) => ({index, time, usable: !!inspectionId}))};
  if (diagnostics) result.samples = samples;
  return result;
 }

 const result = replay(replayFps);
 if (diagnostics) {
  result.fullyVisibleSourceFrames = fullyVisibleSourceFrames;
  result.sourceRateReplay = {fps, ...replay(fps)};
 }
 return result;
}

const report = {dataset: manifest.dataset, revision: manifest.revision, zone: manifest.zone, replayFps,
 method: 'Offline FFmpeg decoding and station passage tracker. Browser seeking and batch writes require a separate check.',
 views: manifest.views.map(({expectedPassages, ...entry}) => entry.package
  ? {...entry, ...track({...entry, expectedPassages})}
  : entry)};
writeFileSync(output, JSON.stringify(report, null, 2) + '\n');
console.log(`Wrote tracker benchmark to ${output}`);
