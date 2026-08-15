(() => {
 if (offline) return;
 stationSession.then(allowed => {
 if (!allowed) return;
 const runs = $('evaluationRun'), status = $('evaluationStatus'), reportPanel = $('evaluationReport');
 const examples = $('evaluationExample'), images = $('evaluationImages');
 const failureNames = {missed_defect:'Missed defect', false_reject:'False reject', low_overlap:'Lowest mask IoU'};
 let report, request = 0;

 async function get(path) {
  const response = await fetch('/api/evaluations' + path);
  if (!response.ok) throw new Error('Could not load saved evaluations.');
  return response.json();
 }
 function example() {
  images.replaceChildren();
  const [model, index] = examples.value.split(':').map(Number);
  const entry = report?.models[model]?.examples[index];
  $('evaluationExampleInfo').textContent = entry ?
   [entry.sample, entry.defect, entry.reject ? 'REJECT' : 'ACCEPT', 'IoU ' + entry.iou.toFixed(3),
    'Score ' + entry.score.toPrecision(4)].join(' · ') : '';
  if (!entry) return;
  for (const [kind, title] of [['image','Input'], ['truth','Ground truth'], ['prediction','Predicted mask']]) {
   const figure = document.createElement('figure'), img = document.createElement('img');
   const caption = document.createElement('figcaption');
   img.src = '/api/evaluations/' + report.id + '/images/' + entry.id + '-' + kind + '.png';
   img.alt = title;
   caption.textContent = title;
   figure.append(img, caption);
   images.append(figure);
  }
 }
 async function render(id) {
  const sequence = ++request;
  reportPanel.hidden = true;
  if (!id) return;
  status.textContent = 'Loading evaluation…';
  try {
   const result = await get('/' + id);
   if (sequence !== request) return;
   report = result;
   const count = result.counts;
   $('evaluationTitle').textContent = result.dataset + ' · ' + result.category;
   $('evaluationInfo').textContent = [
    result.split_id, count.train_normals + ' training normals', count.validation_normals + ' calibration normals',
    count.test_normals + ' normal and ' + count.test_defective + ' defective test images',
    'Validation target false rejects ' + (100 * result.validation_target_false_reject_rate).toFixed(1) + '%',
    result.hardware.cpu, result.hardware.system, result.split_note
   ].filter(Boolean).join(' · ');
   $('evaluationManifest').href = '/api/evaluations/' + id + '/manifest';
   const table = $('evaluationMetrics');
   table.replaceChildren();
   const defectRows = $('evaluationDefectRows');
   defectRows.replaceChildren();
   const options = [];
   result.models.forEach((model, modelIndex) => {
    const row = table.insertRow();
    const pct = value => (100 * value).toFixed(1) + '%';
    const falseRejects = model.false_rejects + '/' + count.test_normals + ' (' + pct(model.false_reject_rate) + ')';
    const misses = model.misses + '/' + count.test_defective + ' (' + pct(model.miss_rate) + ')';
    for (const value of [model.name, model.threshold.toPrecision(4), model.auroc.toFixed(3),
     model.iou.toFixed(3), pct(model.pixel_accuracy), falseRejects, misses,
     model.mean_ms.toFixed(2) + ' / ' + model.p95_ms.toFixed(2) + ' ms']) row.insertCell().textContent = value;
    row.cells[0].title = model.kind + ' · ' + model.version;
    for (const [label, counts] of Object.entries(model.defects || {})) {
     const defectRow = defectRows.insertRow();
     for (const value of [model.name, label.replaceAll('_', ' '), counts.misses, counts.samples]) {
      defectRow.insertCell().textContent = value;
     }
    }
    model.examples.forEach((entry,index) => options.push(new Option(
     model.name + ' · ' + failureNames[entry.kind] + ' · ' + entry.sample, modelIndex + ':' + index)));
   });
   $('evaluationDefects').hidden = defectRows.rows.length === 0;
   examples.replaceChildren(...(options.length ? options : [new Option('No failure examples', '')]));
   example();
   reportPanel.hidden = false;
   status.textContent = '';
  } catch (error) { if (sequence === request) status.textContent = error.message; }
 }
 async function refresh() {
  const button = $('reloadEvaluations');
  button.disabled = true;
  try {
   const saved = await get('');
   const current = runs.value;
   runs.replaceChildren(...saved.map(run => new Option(
    run.dataset + ' · ' + run.category + ' · ' + new Date(run.created).toLocaleString(), run.id)));
   if (saved.some(run => run.id === current)) runs.value = current;
   if (saved.length) await render(runs.value);
   else {
    reportPanel.hidden = true;
    status.textContent = 'No saved runs. Use the evaluation command in the README to add one.';
   }
  } catch (error) { status.textContent = error.message; }
  finally { button.disabled = false; }
 }
 $('evaluationSection').hidden = false;
 runs.onchange = () => render(runs.value);
 examples.onchange = example;
 $('reloadEvaluations').onclick = refresh;
 refresh();
 });
})();
