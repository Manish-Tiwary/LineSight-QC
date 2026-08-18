/* Replay a prepared subset against a disposable local station. */
const assert = require('node:assert/strict');
const {randomUUID} = require('node:crypto');
const {readFileSync, writeFileSync} = require('node:fs');
const path = require('node:path');
const {chromium} = require('playwright-core');

const [station, subset, output] = process.argv.slice(2);
if (!station || !subset || !output) {
 console.error('Usage: node tools/check_conveyorad_browser.cjs LOCAL_STATION SUBSET REPORT');
 process.exit(2);
}

async function run() {
 const url = new URL(station);
 assert(['127.0.0.1', 'localhost', '[::1]'].includes(url.hostname), 'Use a disposable local station');
 const manifest = JSON.parse(readFileSync(path.join(subset, 'manifest.json'), 'utf8'));
 const [x, y, width, height] = manifest.zone;
 const browser = await chromium.launch({channel: process.env.LINESIGHT_BROWSER_CHANNEL || 'msedge'});
 try {
  const page = await browser.newPage();
  const unique = randomUUID().slice(0, 8);
  async function api(method, route, data) {
   const response = await page.request.fetch(new URL(route, url).href, {
    method, data, headers: {'X-LineSight-Intent': '1'},
   });
   assert(response.ok(), `${method} ${route}: ${response.status()} ${await response.text()}`);
   return response.json();
  }

  const model = await api('GET', '/health');
  assert(model.ready, 'The disposable station needs a loaded ONNX model');
  const recipe = await api('POST', '/api/recipes', {
   product: `ConveyorAD-${unique}`, model_version: model.model_version,
   threshold: model.recommended_threshold ?? 0.5, minimum_area: 12, region: {x, y, width, height},
  });
  const results = [];
  for (const entry of manifest.views) {
   if (!entry.package) {
    results.push({passage: entry.passage, split: entry.split, condition: entry.condition, exclusion: entry.exclusion});
    continue;
   }
   const batch = await api('POST', '/api/batches', {
    number: `ConveyorAD-${unique}-${entry.passage}`, operator: 'Replay verification', recipe_id: recipe.id,
   });
   await page.goto(url.href);
   await page.locator('#resumeBatch').selectOption(String(batch.id));
   await page.locator('#replayFile').setInputFiles(path.join(subset, entry.package, 'clip.mp4'));
   await page.locator('#replayLabels').setInputFiles(path.join(subset, entry.package, 'labels.json'));
   const runs = [];
   for (let run = 0; run < (entry.split === 'development' ? 2 : 1); run++) {
    await page.locator('#startVideoReplay').click();
    try {
     await page.locator('#replayComparison:visible').waitFor({timeout: 20000});
    } catch (error) {
     throw new Error(`${entry.passage}: ${await page.locator('#videoReplayStatus').textContent()}`, {cause: error});
    }
    const comparison = await page.locator('#downloadReplayComparison').evaluate(async link =>
     (await fetch(link.href)).json());
    const stored = await api('GET', `/api/inspections?batch_id=${batch.id}`);
    runs.push({comparison, savedInspectionIds: stored.items.map(item => item.id).sort()});
   }
   if (runs.length === 2) {
    assert(runs[0].savedInspectionIds.length > 0, 'The development replay must save an inspection');
    assert.deepEqual(runs[1].savedInspectionIds, runs[0].savedInspectionIds, 'The second replay changed saved IDs');
    assert.deepEqual(runs[1].comparison.rows.map(row => row.primary?.inspectionId),
     runs[0].comparison.rows.map(row => row.primary?.inspectionId), 'The second replay returned different IDs');
   }
   await api('POST', `/api/batches/${batch.id}/finish`);
   results.push({passage: entry.passage, split: entry.split, condition: entry.condition, batch: batch.id, runs});
  }
  writeFileSync(output, JSON.stringify({dataset: manifest.dataset, revision: manifest.revision,
   zone: manifest.zone, browser: browser.version(), views: results}, null, 2) + '\n');
  console.log(`Wrote browser replay comparisons to ${output}`);
 } finally {
  await browser.close();
 }
}

run().catch(error => {
 console.error(error);
 process.exitCode = 1;
});
