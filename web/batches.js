/* Batch forms and durable history, served by the station API. */
(async () => {
 if (!await stationSession) return;
 const recipeForm = $('recipeForm');
 const batchForm = $('batchForm');
 const filters = $('historyFilters');
 const message = $('batchMessage');
 const recipeMessage = $('recipeMessage');
 const queueFilters = $('queueFilters'), reportForm = $('reportForm'), manualQcForm = $('manualQcForm');
 const dispositionNames = {
  confirmed_defect:'Confirmed defect', false_rejection:'False rejection',
  missed_defect:'Missed defect', acceptable:'Acceptable part'
 };
 let queueOffset = 0, queueRequest = 0, reportRequest = 0, shownReport;
 let batches = [], recipes = [], offset = 0, historyRequest = 0, detailRequest = 0;
 let previewRevision = 0;

 function options(select, rows, label, empty) {
  const selected = select.value;
  select.replaceChildren(new Option(empty, ''), ...rows.map(row => new Option(label(row), row.id)));
  if ([...select.options].some(option => option.value === selected)) select.value = selected;
 }
 async function api(path, data) {
  const response = await fetch('/api/' + path, data === undefined ? {} : {
   method:'POST', headers:{'Content-Type':'application/json', 'X-LineSight-Intent':'1'}, body:JSON.stringify(data)
  });
  const result = await response.json();
  if (!response.ok) {
   const detail = result.detail;
   throw new Error(Array.isArray(detail) ? detail.map(item => item.msg).join(' ') : detail || 'Request failed.');
  }
  return result;
 }
 function showModel() {
  const modelSelect = recipeForm.elements.model_version;
  const previousVersion = modelSelect.value;
  const classification = model.result_type === 'classification';
  modelSelect.replaceChildren(model.ready ?
   new Option([model.model_name, model.model_version, model.view].filter(Boolean).join(' · '), model.model_version) :
   new Option('No ONNX model available', ''));
  recipeForm.elements.threshold.min = classification ? '' : '0';
  recipeForm.elements.minimum_area.disabled = classification;
  recipeForm.elements.minimum_area.closest('label').hidden = classification;
  $('recipeRegionLabel').textContent = (classification ? 'Replay capture zone' : 'Inspection region') + ' in frame pixels (256 × 160)';
  if (model.model_version !== previousVersion || !recipeForm.elements.threshold.value) {
   recipeForm.elements.threshold.value = model.recommended_threshold ?? '';
  }
 }
 function showBatch(batch) {
  stop();
  failed = null;
  $('cameraPartId').value = '';
  activeBatch = batch;
  $('demoStatus').textContent = '';
  if (batch) {
   queueFilters.elements.batch_id.value = batch.id;
   reportForm.elements.batch_id.value = batch.id;
   queueOffset = 0;
   loadQueue();
  }
  if (batch) {
   $('method').value = 'onnx';
   $('onnxThreshold').value = batch.recipe.threshold;
   $('batchState').textContent = batch.number + ' · ' + batch.recipe.product + ' v' + batch.recipe.version;
   $('resumeBatch').value = batch.id;
   filters.elements.batch_id.value = batch.id;
  } else {
   $('batchState').textContent = 'STANDALONE';
   $('resumeBatch').value = '';
  }
  $('finishBatch').disabled = !batch;
  $('standalone').disabled = !batch;
  controls();
 }
 async function refreshLists() {
  [recipes, batches] = await Promise.all([api('recipes'), api('batches')]);
  options(batchForm.elements.recipe_id, recipes, r => r.product + ' v' + r.version, 'Select a recipe');
  options($('editRecipe'), recipes, r => r.product + ' v' + r.version, 'Select a saved recipe');
  options($('previewBatch'), batches, b => b.number + ' · ' + b.recipe.product, 'Select a batch');
  const products = [...new Set(batches.map(batch => batch.recipe.product))].sort((a, b) => a.localeCompare(b));
  options(filters.elements.product, products.map(product => ({id:product})), row => row.id, 'Any product');
  options($('resumeBatch'), batches.filter(b => !b.finished), b => b.number + ' · ' + b.recipe.product, 'Select an open batch');
  options(filters.elements.batch_id, batches, b => b.number, 'Any batch');
  options(queueFilters.elements.batch_id, batches, b => b.number, 'Any batch');
  options(reportForm.elements.batch_id, batches, b => b.number, 'Select a batch');
  options(manualQcForm.elements.batch_id, batches, b => b.number, 'Select a batch');
 }
 function editRecipe(recipe) {
  for (const [name, value] of Object.entries({...recipe, ...recipe.region})) {
   const field = recipeForm.elements.namedItem(name);
   if (field && name !== 'model_version') field.value = value;
  }
 }
 $('editRecipe').onchange = () => {
  const recipe = recipes.find(row => row.id === +$('editRecipe').value);
  if (recipe) editRecipe(recipe);
 };
 function details(result) {
  const container = $('savedDetail');
  container.replaceChildren();
  const title = document.createElement('h3');
  title.textContent = 'Inspection ' + result.id;
  title.tabIndex = -1;
  const back = document.createElement('a');
  back.href = location.hash.split('?')[0];
  back.textContent = back.hash === '#review' ? 'Back to review queue' : 'Back to inspections';
  const summary = document.createElement('dl');
  summary.className = 'detail-meta';
  const values = {
   Batch:result.number, Captured:result.created, Source:result.source, Decision:result.reject ? 'REJECT' : 'ACCEPT',
   'Defect type':result.defect, Detector:result.model_name, 'Model version':result.model_version,
   Threshold:result.threshold, Score:result.score.toPrecision(4), Latency:result.inference_ms.toFixed(2)+' ms',
   Recipe:result.recipe.product+' v'+result.recipe.version,
   [result.view ? 'Replay capture zone' : 'Region']:[result.recipe.region.x, result.recipe.region.y, result.recipe.region.width, result.recipe.region.height].join(', ')
  };
  if (result.view) {
   delete values['Defect type'];
   values['Screw view'] = result.view;
  } else values['Minimum defect pixels'] = result.recipe.minimum_area;
  if (result.video_time !== undefined) values['Video timestamp'] = result.video_time.toFixed(2) + ' s';
  if (result.physical_part_id) values['Physical part ID'] = result.physical_part_id;
  if (result.snapshot_to_result_ms != null) values['Camera snapshot to result'] = result.snapshot_to_result_ms.toFixed(2) + ' ms';
  for (const [name, value] of Object.entries(values)) {
   const dt = document.createElement('dt');
   const dd = document.createElement('dd');
   dt.textContent = name;
   dd.textContent = value;
   summary.append(dt, dd);
  }
  const base = '/api/inspections/' + result.id + '/';
  const images = document.createElement('div');
  images.className = 'inspection-images';
  const artifacts = [['frame','Inspected image']];
  if (!result.view) artifacts.push(['mask','Decision mask']);
  for (const [kind, caption] of artifacts) {
   const figure = document.createElement('figure');
   const image = document.createElement('img');
   image.src = base + kind;
   image.alt = caption;
   const label = document.createElement('figcaption');
   label.textContent = caption;
   figure.append(image, label);
   images.append(figure);
  }
  const download = document.createElement('a');
  download.href = base + 'original';
  download.textContent = 'Download original capture';
  const controls = document.createElement('div');
  controls.className = 'review-tools';
  controls.innerHTML = '<label>Zoom <input type="range" min="1" max="4" step=".25" value="1"></label>' +
   (result.view ? '' : '<label><input type="checkbox" checked> Show mask</label>');
  const [zoom, toggle] = controls.querySelectorAll('input');
  zoom.oninput = () => images.style.setProperty('--review-zoom', zoom.value);
  if (toggle) toggle.onchange = () => { images.lastElementChild.hidden = !toggle.checked; };
  container.append(back, title);
  if (back.hash === '#review') {
   const sequence = [...$('queueRows').querySelectorAll('a')];
   const index = sequence.findIndex(link => link.hash === location.hash);
   if (index >= 0) {
    const navigation = document.createElement('nav');
    navigation.className = 'review-navigation';
    navigation.setAttribute('aria-label', 'Review queue navigation');
    const previous = sequence[index-1];
    const next = sequence[index+1];
    for (const [label, target] of [['Previous inspection', previous], ['Next inspection', next]]) {
     if (!target) continue;
     const link = document.createElement('a');
     link.href = target.href;
     link.textContent = label;
     navigation.append(link);
    }
    if (navigation.childElementCount) {
     const hint = document.createElement('small');
     hint.id = 'reviewKeyboardHint';
     hint.textContent = 'Use the left and right arrow keys on the inspection heading or these links.';
     title.setAttribute('aria-describedby', hint.id);
     function navigateReview(event) {
      if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
      const target = event.key === 'ArrowLeft' ? previous : event.key === 'ArrowRight' ? next : null;
      if (target) {
       event.preventDefault();
       location.hash = target.hash;
      }
     }
     title.addEventListener('keydown', navigateReview);
     navigation.addEventListener('keydown', navigateReview);
     container.append(navigation, hint);
    }
   }
  }
  container.append(summary, controls, images, download, reviewEditor(result));
  container.hidden = false;
  container.scrollIntoView({block:'start'});
 }
 async function loadHistory() {
  const request = ++historyRequest;
  const params = new URLSearchParams({offset});
  for (const [key, value] of new FormData(filters)) if (value.trim()) params.set(key, value.trim());
  try {
   const {items, has_more} = await api('inspections?' + params);
   if (request !== historyRequest) return;
   const body = $('savedInspections');
   body.replaceChildren();
   for (const item of items) {
    const row = body.insertRow();
    row.insertCell().append(inspectionLink(item, 'batches'));
    for (const value of [item.number, item.physical_part_id || '—', item.created, item.reject ? 'REJECT' : 'ACCEPT',
     item.review_defect || item.defect, dispositionNames[item.review_disposition] || 'Unreviewed']) {
     row.insertCell().textContent = value;
    }
   }
   $('prevPage').disabled = offset === 0;
   $('nextPage').disabled = !has_more;
   $('historyStatus').textContent = items.length ? 'Showing ' + (offset+1) + '–' + (offset+items.length) : 'No matching inspections';
  } catch (error) { if (request === historyRequest) $('historyStatus').textContent = error.message; }
 }
 function inspectionLink(item, view) {
  const link = document.createElement('a');
  link.href = '#' + view + '?inspection=' + item.id;
  link.textContent = item.id.slice(0, 8);
  link.setAttribute('aria-label', 'Open inspection ' + item.id);
  return link;
 }
 async function openInspectionFromURL() {
  const detail = ++detailRequest;
  const [view, query] = location.hash.split('?');
  const id = new URLSearchParams(query).get('inspection');
  const status = $('inspectionStatus');
  const container = $('savedDetail');
  container.hidden = true;
  container.replaceChildren();
  status.hidden = true;
  if (!id || !['#batches', '#review'].includes(view)) return;
  status.hidden = false;
  status.textContent = 'Loading inspection…';
  try {
   if (!/^[a-f0-9]{32}$/i.test(id)) throw new Error('Invalid inspection link.');
   const result = await api('inspections/' + id);
   if (detail !== detailRequest) return;
   status.hidden = true;
   details(result);
   container.querySelector('h3').focus({preventScroll:true});
  } catch (error) {
   if (detail === detailRequest) status.textContent = error.message;
  }
 }
 function reviewEditor(item) {
  const section = document.createElement('section');
  section.className = 'review-editor';
  section.innerHTML = '<h3>Review decision</h3><form>' +
   '<label>Reviewer<input name="reviewer" required maxlength="80"></label>' +
   '<label>Disposition<select name="disposition" required></select></label>' +
   '<label>Defect type<select name="defect_label"><option value="">Select type</option><option>Scratch</option>' +
   '<option>Crack</option><option>Dent</option><option>Inclusion</option><option>Other</option></select></label>' +
   '<label>Notes<textarea name="notes" maxlength="2000" rows="3"></textarea></label>' +
   '<button class="primary">Save review</button><p role="status"></p></form><h3>Review history</h3>';
  const form = section.querySelector('form'), status = form.querySelector('p');
  const {reviewer, disposition, defect_label, notes} = form.elements;
  reviewer.value = stationUser?.username || item.reviews[0]?.reviewer || '';
  reviewer.readOnly = !!stationUser;
  if (!canUseRole('reviewer')) form.hidden = true;
  const choices = item.reject ? ['confirmed_defect','false_rejection'] : ['acceptable','missed_defect'];
  disposition.replaceChildren(new Option('Select disposition', ''),
   ...choices.map(value => new Option(dispositionNames[value], value)));
  function labelState() {
   defect_label.required = ['confirmed_defect','missed_defect'].includes(disposition.value);
   defect_label.disabled = !defect_label.required;
   if (defect_label.disabled) defect_label.value = '';
  }
  disposition.onchange = labelState;
  labelState();
  form.onsubmit = async event => {
   event.preventDefault();
   const button = form.querySelector('button');
   button.disabled = true;
   try {
    await api('inspections/' + item.id + '/reviews', {
     reviewer:reviewer.value, disposition:disposition.value, defect_label:defect_label.value || null, notes:notes.value
    });
    status.textContent = 'Review saved.';
    await Promise.all([loadHistory(), loadQueue(), shownReport ? loadReport(shownReport) : null]);
    if (section.isConnected) details(await api('inspections/' + item.id));
   } catch (error) { status.textContent = error.message; }
   finally { button.disabled = false; }
  };
  const history = document.createElement('ol');
  if (!item.reviews.length) {
   const empty = document.createElement('p');
   empty.textContent = 'No reviews yet.';
   section.append(empty);
  }
  for (const review of item.reviews) {
   const row = document.createElement('li');
   row.textContent = [dispositionNames[review.disposition], review.defect_label,
    review.reviewer, review.created, review.notes].filter(Boolean).join(' · ');
   history.append(row);
  }
  section.append(history);
  return section;
 }
 async function loadQueue() {
  const sequence = ++queueRequest;
  const params = new URLSearchParams({offset:queueOffset});
  for (const [key, value] of new FormData(queueFilters)) if (value) params.set(key, value);
  try {
   const {items, has_more} = await api('review-queue?' + params);
   if (sequence !== queueRequest) return;
   const body = $('queueRows'), status = $('queueStatus');
   body.replaceChildren();
   for (const item of items) {
    const row = body.insertRow();
    row.insertCell().append(inspectionLink(item, 'review'));
    const reason = [item.reject && 'Reject', item.borderline && 'Borderline', item.sampled && 'Sample'].filter(Boolean).join(', ');
    for (const value of [item.number, item.reject ? 'REJECT' : 'ACCEPT', reason,
     dispositionNames[item.review_disposition] || 'Awaiting review']) row.insertCell().textContent = value;
   }
   $('queuePrev').disabled = queueOffset === 0;
   $('queueNext').disabled = !has_more;
   status.textContent = items.length ? 'Showing ' + (queueOffset+1) + '–' + (queueOffset+items.length) : 'No matching reviews';
  } catch (error) { if (sequence === queueRequest) $('queueStatus').textContent = error.message; }
 }
 async function loadReport(batchId) {
  const sequence = ++reportRequest;
  const status = $('reportStatus'), body = $('reportBody');
  try {
   const {batch, counts, examples, camera_timing} = await api('batches/' + batchId + '/report');
   if (sequence !== reportRequest) return;
   shownReport = batchId;
   status.textContent = '';
   body.replaceChildren();
   const heading = document.createElement('h3');
   heading.textContent = 'Batch ' + batch.number + ' · ' + batch.recipe.product;
   const caption = document.createElement('p');
   caption.textContent = 'Recipe v' + batch.recipe.version + ' · ' + batch.operator + ' · ' +
    batch.started + (batch.finished ? ' to ' + batch.finished : ' · Open batch');
   const summary = document.createElement('dl');
   const labels = {
    inspected:'Inspected', automated_accepts:'Automated accepts', automated_rejects:'Automated rejects',
    confirmed_defects:'Confirmed defects', false_rejections:'False rejections', missed_defects:'Missed defects',
    acceptable_parts:'Reviewed acceptable', outstanding_reviews:'Outstanding reviews'
   };
   for (const [key, label] of Object.entries(labels)) {
    const dt = document.createElement('dt'), dd = document.createElement('dd');
    dt.textContent = label;
    dd.textContent = counts[key];
    summary.append(dt, dd);
   }
   body.append(heading, caption, summary);
   if (camera_timing?.camera_captures) {
    const timing = document.createElement('p');
    timing.textContent = `Snapshot-to-result timing measured for ${camera_timing.measured}/${camera_timing.camera_captures} saved camera captures.` +
     (camera_timing.p95_ms == null ? '' : ` p95: ${camera_timing.p95_ms.toFixed(2)} ms.`);
    body.append(timing);
   }
   if (examples.length) {
    const galleryHeading = document.createElement('h3');
    galleryHeading.textContent = 'Representative inspections';
    const gallery = document.createElement('div');
    gallery.className = 'report-gallery';
    for (const item of examples) {
     const figure = document.createElement('figure');
     const image = document.createElement('img');
     image.src = '/api/inspections/' + item.id + '/frame';
     image.alt = 'Inspection ' + item.id.slice(0, 8);
     const label = document.createElement('figcaption');
     label.textContent = (item.reject ? 'Automated reject' : 'Automated accept') + ' · ' +
      (dispositionNames[item.review_disposition] || 'Unreviewed');
     figure.append(image, label);
     gallery.append(figure);
    }
    body.append(galleryHeading, gallery);
   }
   body.hidden = false;
   $('printReport').disabled = false;
   $('reportCsv').href = '/api/batches/' + batchId + '/report.csv';
   $('reportCsv').hidden = false;
  } catch (error) { if (sequence === reportRequest) status.textContent = error.message; }
 }
 function action(button, fn, status = message) {
  return async event => {
   event.preventDefault();
   button.disabled = true;
   try { await fn(); } catch (error) { status.textContent = error.message; }
   finally {
    button.disabled = (button === $('finishBatch') || button === $('standalone')) && !activeBatch;
   }
  };
 }
 function setupManualComparison() {
  const panel = $('manualQcSection'), result = $('manualQcResult'), download = $('exportManualQc');
  const button = manualQcForm.querySelector('button[type=submit]'), status = $('manualQcStatus');
  const outcomes = {agreement:'Agreement', false_reject:'False reject', missed_defect:'Missed defect',
   no_capture:'No camera capture', no_manual_verdict:'No manual verdict', unidentified_capture:'Capture without part ID'};
  let comparison, revision = 0;
  function clear() {
   comparison = null;
   result.hidden = true;
   download.hidden = true;
  }
  manualQcForm.onchange = () => {
   revision++;
   clear();
   status.textContent = '';
  };
  manualQcForm.onsubmit = async event => {
   event.preventDefault();
   const batchId = manualQcForm.elements.batch_id.value;
   const data = new FormData();
   data.append('log', manualQcForm.elements.log.files[0]);
   const request = ++revision;
   clear();
   button.disabled = true;
   status.textContent = 'Comparing the log with saved camera inspections…';
   try {
    const response = await fetch('/api/batches/' + batchId + '/manual-qc', {method:'POST', body:data, headers:{'X-LineSight-Intent':'1'}});
    const view = await response.json();
    if (request !== revision) return;
    if (!response.ok) throw new Error(typeof view.detail === 'string' ? view.detail : 'Could not compare the log.');
    comparison = view;
    const {counts} = view;
    $('manualQcSummary').textContent = `${view.batch_number} · ${counts.matched}/${counts.manual} manual parts matched. ` +
     `${counts.agreement} agreements, ${counts.false_reject} false rejects, ${counts.missed_defect} missed defects, ` +
     `${counts.no_capture} manual parts without a capture (${counts.defective_no_capture} defective), ` +
     `${counts.no_manual_verdict} captures without a manual verdict, ${counts.unidentified_capture} captures without a part ID.`;
    const body = $('manualQcRows');
    body.replaceChildren();
    for (const item of view.rows) {
     const row = body.insertRow();
     for (const value of [item.physical_part_id, item.manual_decision, item.defect, item.automated_decision, outcomes[item.status]]) {
      row.insertCell().textContent = value || '—';
     }
     const inspection = row.insertCell();
     if (item.inspection_id) inspection.append(inspectionLink({id:item.inspection_id}, 'batches'));
     else inspection.textContent = '—';
    }
    status.textContent = '';
    result.hidden = false;
    download.hidden = false;
   } catch (error) {
    if (request === revision) status.textContent = error.message;
   } finally { button.disabled = false; }
  };
  download.onclick = () => {
   if (!comparison) return;
   const link = document.createElement('a');
   link.href = URL.createObjectURL(new Blob([JSON.stringify(comparison, null, 2)], {type:'application/json'}));
   link.download = `manual-qc-batch-${comparison.batch_id}.json`;
   link.click();
   setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };
  panel.hidden = false;
 }
 if (offline) {
  for (const section of document.querySelectorAll('.batch-panel')) section.hidden = true;
  return;
 }
 if (stationUser) {
  batchForm.elements.operator.value = stationUser.username;
  batchForm.elements.operator.readOnly = true;
 }
 if (!canUseRole('operator')) {
  batchForm.hidden = true;
  $('resumeBatch').disabled = true;
  message.textContent = 'An operator or administrator can start a batch.';
 }
 if (!canUseRole('reviewer')) {
  $('previewRecipe').disabled = true;
  recipeForm.querySelector('button[type="submit"]').disabled = true;
  recipeMessage.textContent = 'A reviewer or administrator can preview or publish a recipe.';
 }
 if (canUseRole('reviewer')) setupManualComparison();
 document.addEventListener('model-health', showModel);
 document.addEventListener('inspection-saved', () => {
  loadHistory();
  loadQueue();
  if (shownReport) loadReport(shownReport);
 });
 document.addEventListener('camera-timing-saved', () => {
  if (shownReport) loadReport(shownReport);
 });
 queueFilters.onsubmit = event => { event.preventDefault(); queueOffset = 0; loadQueue(); };
 $('queuePrev').onclick = () => { queueOffset = Math.max(0, queueOffset-50); loadQueue(); };
 $('queueNext').onclick = () => { queueOffset += 50; loadQueue(); };
 reportForm.onsubmit = event => { event.preventDefault(); loadReport(reportForm.elements.batch_id.value); };
 $('printReport').onclick = () => {
  document.body.classList.add('printing-report');
  try { window.print(); } finally { document.body.classList.remove('printing-report'); }
 };
 function draftRecipe() {
  const fields = Object.fromEntries(new FormData(recipeForm));
  return {
   product:fields.product, model_version:fields.model_version, threshold:+fields.threshold,
   result_type:model.result_type ?? 'map', view:model.view ?? null,
   minimum_area:+(fields.minimum_area ?? 8), region:{x:+fields.x,y:+fields.y,width:+fields.width,height:+fields.height}
  };
 }
 recipeForm.addEventListener('input', () => {
  previewRevision++;
  $('recipePreview').hidden = true;
  recipeMessage.textContent = '';
 });
 $('previewRecipe').onclick = action($('previewRecipe'), async () => {
  if (!recipeForm.reportValidity()) return;
  const batchId = $('previewBatch').value;
  if (!batchId) throw new Error('Select a batch to preview the draft.');
  const revision = ++previewRevision;
  $('recipePreview').hidden = true;
  recipeMessage.textContent = 'Evaluating saved images…';
  let result;
  try {
   result = await api('batches/' + batchId + '/recipe-preview', draftRecipe());
  } catch (error) {
   if (revision === previewRevision) throw error;
   return;
  }
  if (revision !== previewRevision) return;
  recipeMessage.textContent = '';
  const {evaluated, unavailable, truncated, changes} = result;
  $('previewSummary').textContent = `${changes.length} changed of ${evaluated} evaluated.` +
   (unavailable ? ` ${unavailable} saved frames could not be read.` : '') +
   (truncated ? ' Preview covers the 50 most recent captures.' : '');
  const body = $('previewRows');
  $('previewMeasurement').textContent = model.result_type === 'classification' ? 'Draft score' : 'Draft defect pixels';
  body.replaceChildren();
  for (const item of changes) {
   const row = body.insertRow();
   const link = inspectionLink({id:item.inspection_id}, 'batches');
   link.target = '_blank';
   link.rel = 'noopener';
   row.insertCell().append(link);
   const review = [dispositionNames[item.review_disposition], item.review_defect].filter(Boolean).join(' · ');
   for (const value of [item.original_reject ? 'Reject' : 'Accept', item.candidate_reject ? 'Reject' : 'Accept',
    item.score?.toPrecision(4) ?? item.pixels, review || 'Unreviewed']) row.insertCell().textContent = value;
  }
  $('recipePreview').hidden = false;
 }, recipeMessage);
 recipeForm.onsubmit = action(recipeForm.querySelector('button[type="submit"]'), async () => {
  const recipe = await api('recipes', draftRecipe());
  await refreshLists();
  batchForm.elements.recipe_id.value = recipe.id;
  $('editRecipe').value = recipe.id;
  recipeMessage.textContent = 'Saved ' + recipe.product + ' recipe v' + recipe.version + '.';
 }, recipeMessage);
 async function startDemoBatch(recipeId) {
  const created = await api('batches', {
   number:'DEMO-' + crypto.randomUUID().slice(0, 8).toUpperCase(),
   operator:'Demo operator', recipe_id:recipeId
  });
  await refreshLists();
  showBatch(created);
  offset = 0;
  await loadHistory();
  message.textContent = 'Demo batch ' + created.number + ' started.';
 }
 $('startDemo').onclick = action($('startDemo'), async () => {
  await startDemoBatch(model.demo_recipe_id);
  $('demoStatus').textContent = 'Replay the eight synthetic samples to populate the batch.';
 });
 $('startScrewDemo').onclick = async () => {
  const button = $('startScrewDemo'), status = $('screwDemoStatus');
  if (button.disabled || activeBatch) return;
  loadingScrewDemo = true;
  controls();
  status.textContent = 'Loading the screw replay package…';
  try {
   const assets = await Promise.all(['clip.mp4', 'labels.json'].map(async name => {
    const response = await fetch('/api/demo/screws/' + name);
    if (!response.ok) throw new Error('Could not load ' + name + ' from the screw replay package.');
    const blob = await response.blob();
    return new File([blob], name, {type:blob.type});
   }));
   if (activeBatch || mode || pending || benchmarking) throw new Error('Finish the current station activity and retry.');
   await startDemoBatch(model.screw_demo_recipe_id);
   for (const [index, id] of ['replayFile', 'replayLabels'].entries()) {
    const transfer = new DataTransfer();
    transfer.items.add(assets[index]);
    $(id).files = transfer.files;
    $(id).dispatchEvent(new Event('change'));
   }
   status.textContent = 'Screw benchmark batch started.';
   $('startVideoReplay').click();
  } catch (error) { status.textContent = error.message; }
  finally { loadingScrewDemo = false; controls(); }
 };
 batchForm.onsubmit = action(batchForm.querySelector('button'), async () => {
  const fields = Object.fromEntries(new FormData(batchForm));
  const batch = await api('batches', {...fields, recipe_id:+fields.recipe_id});
  await refreshLists();
  showBatch(batch);
  message.textContent = 'Batch ' + batch.number + ' started. Captures are saved automatically.';
  offset = 0;
  await loadHistory();
 });
 $('resumeBatch').onchange = async () => {
  if (!$('resumeBatch').value) return;
  try {
   const batch = await api('batches/' + $('resumeBatch').value);
   if (batch.finished) throw new Error('This batch has already finished.');
   showBatch(batch);
   message.textContent = 'Batch ' + batch.number + ' resumed.';
   offset = 0;
   await loadHistory();
  } catch (error) { message.textContent = error.message; }
 };
 $('finishBatch').onclick = action($('finishBatch'), async () => {
  const id = activeBatch.id;
  stop();
  const batch = await api('batches/' + id + '/finish', {});
  showBatch(null);
  message.textContent = 'Batch ' + batch.number + ' finished.';
  await refreshLists();
  await loadHistory();
 });
 $('standalone').onclick = action($('standalone'), async () => {
  showBatch(null);
  message.textContent = 'Standalone inspections are kept in the current session.';
 });
 filters.onsubmit = event => { event.preventDefault(); offset = 0; loadHistory(); };
 $('prevPage').onclick = () => { offset = Math.max(0, offset-50); loadHistory(); };
 $('nextPage').onclick = () => { offset += 50; loadHistory(); };
 window.addEventListener('hashchange', openInspectionFromURL);
 showModel();
 refreshLists().then(() => Promise.all([loadHistory(), loadQueue()]))
  .catch(error => { message.textContent = error.message; })
  .finally(() => {
   if (detailRequest === 0 && location.hash.includes('?')) openInspectionFromURL();
  });
})();
