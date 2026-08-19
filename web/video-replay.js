/* Fixed-zone passage detection for recorded conveyor video. */
function createPassageTracker(background, width, region) {
 const {x, y, width: zoneWidth, height: zoneHeight} = region;
 const area = zoneWidth * zoneHeight;
 const minimum = Math.max(12, Math.ceil(area * .015));
 const foreground = new Uint8Array(area);
 const queue = new Int32Array(area);
 let passage = null, clearFrames = 0, index = 0;

 function component(pixels) {
  for (let row = 0; row < zoneHeight; row++) {
   for (let col = 0; col < zoneWidth; col++) {
    const at = (y + row) * width + x + col;
    foreground[row * zoneWidth + col] = Math.abs(pixels[at] - background[at]) >= 24;
   }
  }
  let largest = {size: 0}, secondSize = 0;
  for (let start = 0; start < area; start++) {
   if (!foreground[start]) continue;
   foreground[start] = 0;
   queue[0] = start;
   let size = 1, edge = false, sharpness = 0;
   for (let head = 0; head < size; head++) {
    const pixel = queue[head], row = Math.floor(pixel / zoneWidth), col = pixel % zoneWidth;
    const at = (y + row) * width + x + col;
    edge ||= row === 0 || row === zoneHeight-1 || col === 0 || col === zoneWidth-1;
    if (col < zoneWidth-1) sharpness += Math.abs(pixels[at] - pixels[at+1]);
    if (row < zoneHeight-1) sharpness += Math.abs(pixels[at] - pixels[at+width]);
    for (let r = Math.max(0, row-1); r <= Math.min(zoneHeight-1, row+1); r++) {
     for (let c = Math.max(0, col-1); c <= Math.min(zoneWidth-1, col+1); c++) {
      const next = r * zoneWidth + c;
      if (!foreground[next]) continue;
      foreground[next] = 0;
      queue[size++] = next;
     }
    }
   }
   if (size > largest.size) {
    secondSize = largest.size;
    largest = {size, edge, sharpness};
   } else secondSize = Math.max(secondSize, size);
  }
  return {...largest, ambiguous: secondSize >= minimum && secondSize >= largest.size / 2};
 }

 return {
  sample(pixels, time, observe) {
   const {size, edge, sharpness, ambiguous} = component(pixels);
   observe?.({time, size, minimum, edge: !!edge, sharpness: sharpness ?? 0, ambiguous});
   if (size < minimum) {
    if (!passage || ++clearFrames < 2) return null;
    const completed = passage;
    passage = null;
    return completed;
   }
   clearFrames = 0;
   passage ??= {index: ++index, start: time, frame: null};
   if (ambiguous) {
    passage.frame = null;
    passage.ambiguous = true;
   }
   if (!passage.ambiguous && !edge && sharpness > (passage.frame?.sharpness ?? 0)) {
    passage.frame = {pixels, time, sharpness};
   }
   return null;
  },
  incomplete() { return passage; }
 };
}

function parseReplayLabels(text, duration) {
 const labels = JSON.parse(text);
 if (!Array.isArray(labels) || labels.length === 0) throw new Error('Provide an array with at least one expected passage.');
 const ids = new Set();
 const passages = labels.map(entry => {
  const {id, start, end, expected, defect} = entry || {};
  if (typeof id !== 'string' || !id.trim() || ids.has(id.trim())) throw new Error('Expected part IDs must be unique and nonempty.');
  if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start || end > duration) {
   throw new Error(`Part ${id} needs a valid start and end within the clip.`);
  }
  if (!['accept', 'reject'].includes(expected)) throw new Error(`Part ${id} needs an expected decision of accept or reject.`);
  if (defect !== undefined && (expected !== 'reject' || typeof defect !== 'string' || !defect.trim())) {
   throw new Error(`Part ${id} can only name a defect for an expected reject.`);
  }
  ids.add(id.trim());
  return {id: id.trim(), start, end, expected, ...(defect === undefined ? {} : {defect: defect.trim()})};
 }).sort((a, b) => a.start - b.start);
 if (passages.some((entry, i) => i > 0 && entry.start < passages[i-1].end)) {
  throw new Error('Expected passage windows must not overlap.');
 }
 return passages;
}

function compareReplay(labels, observations) {
 const windows = labels.map(label => ({...label, observations: []}));
 const unexpected = [];
 const counts = {expected: labels.length, matched: 0, missed: 0, withoutFrame: 0,
  duplicateCaptures: 0, unexpectedCaptures: 0, falseRejects: 0, missedDefects: 0};
 for (const observation of observations) {
  const match = windows.find(window => observation.time >= window.start && observation.time < window.end);
  if (match) match.observations.push(observation);
  else {
   unexpected.push(observation);
   if (observation.inspectionId) counts.unexpectedCaptures++;
  }
 }
 const rows = windows.map(window => {
  const captures = window.observations.filter(observation => observation.inspectionId);
  const primary = captures[0] ?? null;
  let result;
  if (!primary) {
   counts.missed++;
   if (window.observations.length) counts.withoutFrame++;
   result = window.observations.length ? 'No usable frame' : 'Missed passage';
  } else {
   counts.matched++;
   counts.duplicateCaptures += captures.length - 1;
   if (primary.decision === window.expected) result = 'Match';
   else if (window.expected === 'accept') {
    counts.falseRejects++;
    result = 'False reject';
   } else {
    counts.missedDefects++;
    result = 'Missed defect';
   }
  }
  return {...window, primary, result, duplicateCaptures: Math.max(0, captures.length - 1)};
 });
 return {counts, rows, unexpected};
}

if (typeof module !== 'undefined') module.exports = {createPassageTracker, parseReplayLabels, compareReplay};

if (typeof document !== 'undefined' && !offline) (() => {
 const file = $('replayFile'), video = $('recordedVideo'), status = $('videoReplayStatus');
 const labelFile = $('replayLabels'), comparison = $('replayComparison'), download = $('downloadReplayComparison');
 const start = $('startVideoReplay'), pause = $('pauseVideoReplay'), stopButton = $('stopVideoReplay');
 const source = 'VIDEO REPLAY';
 const fps = 10;
 let replay;
 let comparisonURL;

 function updateControls() {
  start.disabled = !file.files.length || !activeBatch || !ready() || !!mode || !!pending || benchmarking;
  file.disabled = !!mode;
  labelFile.disabled = !!mode;
  pause.disabled = !replay?.tracker;
  pause.textContent = replay?.paused ? 'Resume' : 'Pause';
  stopButton.disabled = !replay;
 }

 function mediaEvent(event, signal, change) {
  return new Promise((resolve, reject) => {
   signal.throwIfAborted();
   const timeout = setTimeout(() => settle(new Error('The video did not load or seek in time.')), 8000);
   const loaded = () => settle();
   const failed = () => settle(new Error('Could not decode the selected video.'));
   const cancelled = () => settle(signal.reason);
   function settle(error) {
    clearTimeout(timeout);
    video.removeEventListener(event, loaded);
    video.removeEventListener('error', failed);
    signal.removeEventListener('abort', cancelled);
    if (error) reject(error);
    else resolve();
   }
   video.addEventListener(event, loaded);
   video.addEventListener('error', failed);
   signal.addEventListener('abort', cancelled);
   try { change(); } catch (error) { settle(error); }
  });
 }

 function pixelsAt(context) {
  context.drawImage(video, 0, 0, V.W, V.H);
  return grayscale(context.canvas);
 }

 async function captureId(videoHash, index) {
  const key = new TextEncoder().encode('conveyor-replay-v2:' + videoHash + ':' + index);
  const bytes = new Uint8Array(await crypto.subtle.digest('SHA-256', key));
  return Array.from(bytes.subarray(0, 16), byte => byte.toString(16).padStart(2, '0')).join('');
 }

 function summary(run) {
  return `${run.saved} passage${run.saved === 1 ? '' : 's'} processed, ${run.skipped} without a usable frame.`;
 }

 function clearComparison() {
  comparison.hidden = true;
  download.removeAttribute('href');
  if (comparisonURL) URL.revokeObjectURL(comparisonURL);
  comparisonURL = null;
 }

 function showComparison(run) {
  if (!run.labels) return;
  const result = compareReplay(run.labels, run.observations);
  const {counts} = result;
  $('replayComparisonSummary').textContent = `${counts.matched}/${counts.expected} parts captured. ` +
   `${counts.missed} missed (${counts.withoutFrame} without a usable frame), ${counts.duplicateCaptures} duplicate captures, ` +
   `${counts.unexpectedCaptures} unexpected captures, ${counts.falseRejects} false rejects, ${counts.missedDefects} missed defects.`;
  const body = $('replayComparisonRows');
  body.replaceChildren();
  function addRow(id, expected, observation, outcome) {
   const row = body.insertRow();
   row.insertCell().textContent = id;
   row.insertCell().textContent = expected;
   const actual = row.insertCell();
   if (observation?.inspectionId) {
    const link = document.createElement('a');
    link.href = '#batches?inspection=' + observation.inspectionId;
    link.textContent = observation.decision;
    actual.append(link);
   } else actual.textContent = '—';
   row.insertCell().textContent = observation ? observation.time.toFixed(2) + ' s' : '—';
   row.insertCell().textContent = outcome;
  }
  for (const row of result.rows) {
   addRow(row.id, row.expected, row.primary ?? row.observations[0], row.result);
   for (const extra of row.observations.filter(item => item.inspectionId && item !== row.primary)) {
    addRow(row.id, row.expected, extra, 'Duplicate capture');
   }
  }
  for (const extra of result.unexpected) {
   addRow('Unlabeled passage', '—', extra, extra.inspectionId ? 'Unexpected capture' : 'No usable frame');
  }
  comparisonURL = URL.createObjectURL(new Blob([JSON.stringify({batch: run.batch, video: run.filename,
   videoSha256: run.hash, labelFile: run.labelName, recipe: run.recipe, ...result}, null, 2)], {type:'application/json'}));
  download.href = comparisonURL;
  download.download = `replay-batch-${run.batch}.json`;
  comparison.hidden = false;
 }

 async function process(run) {
  if (run.processing) return;
  run.processing = true;
  try {
   while (replay === run && !run.paused && run.sample / fps < video.duration) {
    const time = run.sample / fps;
    await mediaEvent('seeked', run.controller.signal, () => { video.currentTime = time; });
    run.sample++;
    const passage = run.tracker.sample(pixelsAt(run.context), video.currentTime);
    if (passage?.frame) {
     const id = await captureId(run.hash, passage.index);
     if (replay !== run) return;
     const result = await submit({pixels: passage.frame.pixels, videoTime: passage.frame.time,
      batchId: run.batch, captureId: id, source});
     if (!result) {
      if (failed?.captureId === id) status.textContent = 'Replay interrupted. Retry the failed capture or restart the clip.';
      return;
     }
     run.saved++;
     run.observations.push({index: passage.index, time: passage.frame.time, inspectionId: result.inspectionId,
      decision: result.reject ? 'reject' : 'accept', inferenceMs: result.ms});
    } else if (passage) {
     run.skipped++;
     run.observations.push({index: passage.index, time: passage.start, inspectionId: null});
    }
    if (replay === run) status.textContent = `${run.paused ? 'Paused' : time.toFixed(1) + ' s'} · ${summary(run)}`;
   }
   if (replay === run && run.sample / fps >= video.duration) {
    const incomplete = run.tracker.incomplete();
    if (incomplete) {
     run.skipped++;
     run.observations.push({index: incomplete.index, time: incomplete.start, inspectionId: null});
    }
    stop();
    status.textContent = 'Replay finished. ' + summary(run);
    showComparison(run);
   }
  } catch (error) {
   if (replay === run) {
    stop();
    status.textContent = error.message;
    recordCaptureIssue('Video replay: ' + error.message);
   }
  } finally { run.processing = false; }
 }

 start.onclick = async () => {
  const selected = file.files[0];
  const labels = labelFile.files[0];
  if (!selected || !activeBatch || mode || pending) return;
  if (selected.size > 100 * 1024 * 1024) {
   status.textContent = 'Choose a video smaller than 100 MiB.';
   return;
  }
  clearComparison();
  failed = null;
  const run = {batch: activeBatch.id, recipe: activeBatch.recipe, filename: selected.name, labelName: labels?.name,
   region: activeBatch.recipe.region, controller: new AbortController(), observations: [],
   context: canvas().getContext('2d', {willReadFrequently: true}), url: URL.createObjectURL(selected),
   sample: 1, saved: 0, skipped: 0, paused: false};
  replay = run;
  mode = 'video';
  controls();
  status.textContent = 'Opening video…';
  try {
   await mediaEvent('loadeddata', run.controller.signal, () => { video.src = run.url; });
   if (!Number.isFinite(video.duration) || video.duration <= 1 / fps) throw new Error('Choose a seekable video clip longer than 0.1 seconds.');
   if (labels) run.labels = parseReplayLabels(await labels.text(), video.duration);
   const digest = await crypto.subtle.digest('SHA-256', await selected.arrayBuffer());
   if (replay !== run) return;
   run.hash = Array.from(new Uint8Array(digest), value => value.toString(16).padStart(2, '0')).join('');
   // Some browsers have not painted the first decoded frame at loadeddata.
   await mediaEvent('seeked', run.controller.signal, () => { video.currentTime = 1 / fps; });
   await mediaEvent('seeked', run.controller.signal, () => { video.currentTime = 0; });
   run.tracker = createPassageTracker(pixelsAt(run.context), V.W, run.region);
   video.hidden = false;
   updateControls();
   await process(run);
  } catch (error) {
   if (replay === run) {
    stop();
    status.textContent = error.message;
    recordCaptureIssue('Video replay: ' + error.message);
   }
  }
 };
 pause.onclick = () => {
  replay.paused = !replay.paused;
  updateControls();
  if (replay.paused) status.textContent = 'Paused · ' + summary(replay);
  else process(replay);
 };
 stopButton.onclick = () => stop();
 file.onchange = labelFile.onchange = () => { status.textContent = ''; clearComparison(); updateControls(); };
 document.addEventListener('station-controls', updateControls);
 document.addEventListener('station-stop', () => {
  if (!replay) return;
  replay.controller.abort();
  URL.revokeObjectURL(replay.url);
  replay = null;
  video.removeAttribute('src');
  video.load();
  video.hidden = true;
  status.textContent = 'Replay stopped. Restarting the same clip in this batch reuses its capture IDs.';
 });
 $('videoReplay').hidden = false;
 updateControls();
})();
