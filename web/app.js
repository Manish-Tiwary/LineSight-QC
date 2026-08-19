const $ = id => document.getElementById(id);
const V = Vision;
const records = [];
const kinds = ['normal', 'normal', 'scratch', 'normal', 'crack', 'normal', 'dent', 'inclusion'];
const offline = location.protocol === 'file:';
let stationUser = null;
let loadingScrewDemo = false;
const canUseRole = role => !stationUser || stationUser.role === role || stationUser.role === 'admin';
let current, customRef, pending, failed, liveStream, timer;
let activeBatch = null, model = {}, sequence = 0, generation = 0, mode = '', benchmarking = false;
function signature(r, pixels, ref){
 if(!r.reject)return 'Within tolerance';
 let x0=V.W,x1=0,y0=V.H,y1=0,positive=0;
 for(let i=0;i<V.N;i++)if(r.mask[i]){
  let x=i%V.W,y=Math.floor(i/V.W);x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y);
  positive+=pixels[i]>ref.mean[i];
 }
 let width=x1-x0+1,height=y1-y0+1;
 if(width>2.6*height || width>64)return positive/r.count>.6?'Scratch-like':'Crack-like';
 return width>1.3*height?'Dent-like':'Unclassified anomaly';
}

function canvas() {
 const element = document.createElement('canvas');
 element.width = V.W;
 element.height = V.H;
 return element;
}
function grayscale(element) {
 const rgba = element.getContext('2d').getImageData(0, 0, V.W, V.H).data;
 return Uint8Array.from({length: V.N}, (_, i) =>
  Math.round(.299 * rgba[4*i] + .587 * rgba[4*i+1] + .114 * rgba[4*i+2]));
}
async function decode(blob) {
 const image = await createImageBitmap(blob);
 const frame = canvas();
 try {
  frame.getContext('2d').drawImage(image, 0, 0, V.W, V.H);
  return grayscale(frame);
 } finally {
  image.close();
 }
}
function imageData(pixels, opacity = () => 0) {
 const ctx = $('frame').getContext('2d');
 const image = ctx.createImageData(V.W, V.H);
 for (let i = 0; i < V.N; i++) {
  const v = pixels[i], a = opacity(i);
  image.data.set([v*(1-a)+255*a, v*(1-a)+75*a, v*(1-a)+15*a, 255], 4*i);
 }
 return image;
}
function render() {
 if (!current) return;
 const {pixels, mask, heat} = current;
 const overlay = $('overlay').value;
 const opacity = current.view || overlay === 'Original' ? undefined :
  overlay === 'Segmentation' ? i => mask[i] ? .85 : 0 : i => heat[i];
 $('frame').getContext('2d').putImageData(imageData(pixels, opacity), 0, 0);
}
function commit(result, source) {
 current = result;
 const existing = result.inspectionId && records.find(record => record.inspectionId === result.inspectionId);
 const id = existing?.id || String(records.length+1).padStart(5, '0');
 const {label, detector, version, threshold, score, ms} = result;
 const decision = result.reject ? 'REJECT' : 'ACCEPT';
 if (!existing) records.push({id, source, label, decision, score, threshold, detector, version, ms, inspectionId:result.inspectionId || ""});
 $('part').textContent = result.physicalPartId ? 'PART ' + result.physicalPartId : (source === 'LIVE CAMERA' ? 'FRAME ' : 'PART ') + id;
 $('source').textContent = source;
 $('decision').textContent = decision;
 $('decision').className = result.reject ? 'bad' : '';
 $('resultDetector').textContent = version ? detector + ' · ' + version : detector;
 $('applied').textContent = threshold;
 $('signature').previousElementSibling.textContent = result.view ? 'Screw view' : 'Surface signature';
 $('signature').textContent = result.view || label;
 $('overlay').hidden = !!result.view;
 $('area').hidden = $('area').previousElementSibling.hidden = !!result.view;
 $('area').textContent = result.view ? '' : (100 * result.count / V.N).toFixed(2) + '%';
 $('score').previousElementSibling.textContent = result.view ? 'Classification score' : 'Anomaly score';
 $('score').textContent = score.toPrecision(4);
 $('score').title = result.view ? '' : version ? 'Peak pixel score' : 'Eighth-highest pixel score';
 $('latency').textContent = ms.toFixed(2) + ' ms';
 const rejects = records.filter(record => record.decision === 'REJECT').length;
 $('total').textContent = records.length;
 $('reject').textContent = rejects;
 $('accept').textContent = records.length - rejects;
 $('rate').textContent = Math.round(100*(1-rejects/records.length)) + '%';
 const history = $('history');
 history.replaceChildren();
 for (const record of records.slice(-30).reverse()) {
  const row = history.insertRow();
  for (const value of [record.id, record.label, record.decision, record.score.toPrecision(4), record.detector]) {
   row.insertCell().textContent = value;
  }
 }
 render();
}
function ready() {
 if (!canUseRole('operator')) return false;
 if (activeBatch) return model.ready && activeBatch.recipe.model_version === model.model_version &&
  (activeBatch.recipe.result_type ?? 'map') === (model.result_type ?? 'map') &&
  (activeBatch.recipe.view ?? null) === (model.view ?? null);
 const threshold = $('onnxThreshold').value;
 return $('method').value !== 'onnx' || (model.ready && threshold !== '' && Number.isFinite(+threshold) &&
  (model.result_type === 'classification' || +threshold > 0));
}
function recordCaptureIssue(message) {
 $('diagnosticCaptureError').textContent = new Date().toLocaleTimeString() + ' · ' + message;
}
function saveCameraTiming(inspectionId, milliseconds) {
 if (milliseconds <= 0 || milliseconds > 60000) return;
 fetch('/api/inspections/' + inspectionId + '/camera-timing', {
  method:'POST', headers:{'Content-Type':'application/json', 'X-LineSight-Intent':'1'},
  body:JSON.stringify({snapshot_to_result_ms:milliseconds}), keepalive:true, signal:AbortSignal.timeout(5000)
 }).then(response => {
  if (!response.ok) throw new Error('Camera timing could not be saved. The inspection was saved.');
  document.dispatchEvent(new Event('camera-timing-saved'));
 }).catch(() => recordCaptureIssue('Camera timing could not be saved. The inspection was saved.'));
}
function controls() {
 const onnx = $('method').value === 'onnx';
 const blocked = !ready() || !!pending || benchmarking;
 $('browserSettings').hidden = onnx;
 $('onnxSettings').hidden = !onnx;
 $('onnxThreshold').disabled = !!activeBatch;
 $('onnxThreshold').min = model.result_type === 'classification' ? '' : '0';
 $('method').disabled = !!activeBatch;
 $('capturePart').hidden = !(activeBatch && liveStream && mode === 'camera');
 $('capturePart').disabled = blocked;
 $('cameraPartLabel').hidden = $('capturePart').hidden;
 $('cameraPartId').disabled = blocked;
 $('step').disabled = blocked || !!mode;
 $('run').disabled = mode !== 'replay' && (blocked || !!mode);
 $('product').disabled = blocked || (!onnx && !customRef);
 $('camera').disabled = mode !== 'camera' && (blocked || (!onnx && !customRef));
 $('startDemo').disabled = !canUseRole('operator');
 $('retry').hidden = !failed;
 $('retry').disabled = blocked || !!mode;
 $('exportBtn').disabled = !records.length;
 $('demoActions').hidden = !model.demo_recipe_id;
 $('screwDemoActions').hidden = !model.screw_demo_recipe_id || !canUseRole('operator');
 $('startScrewDemo').disabled = loadingScrewDemo || !!activeBatch || !!mode || !!pending || benchmarking;
 $('replayDemo').disabled = mode !== 'demo' &&
  (blocked || !!mode || !activeBatch || activeBatch.recipe_id !== model.demo_recipe_id);
 $('replayDemo').textContent = mode === 'demo' ? 'Stop demo replay' : 'Replay demo samples';
 document.dispatchEvent(new Event('station-controls'));
}
function stop() {
 generation++;
 mode = '';
 clearTimeout(timer);
 pending?.abort();
 if (liveStream) liveStream.getTracks().forEach(track => track.stop());
 liveStream = null;
 $('video').srcObject = null;
 $('video').hidden = true;
 $('camera').textContent = 'Start live camera';
 $('run').textContent = 'Start conveyor';
 $('message').textContent = '';
 document.dispatchEvent(new Event('station-stop'));
 controls();
}
async function inspectOnnx(input, threshold, signal) {
 const form = new FormData();
 form.append('image', input.blob ?? await new Promise((resolve, reject) => {
  const frame = canvas();
  frame.getContext('2d').putImageData(imageData(input.pixels), 0, 0);
  frame.toBlob(blob => blob ? resolve(blob) : reject(new Error('Could not encode frame.')));
 }), 'frame.png');
 const params = new URLSearchParams({threshold});
 if (input.batchId) {
  params.set('batch_id', input.batchId);
  params.set('capture_id', input.captureId);
  params.set('source', {'UPLOADED IMAGE':'upload', 'SIMULATED CONVEYOR':'replay', 'LIVE CAMERA':'camera', 'VIDEO REPLAY':'video'}[input.source]);
  if (input.videoTime !== undefined) params.set('video_time', input.videoTime);
  if (input.physicalPartId) params.set('physical_part_id', input.physicalPartId);
 }
 const response = await fetch('/inspect?' + params, {method:'POST', body:form, signal, headers:{'X-LineSight-Intent':'1'}});
 const data = await response.json();
 if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Inspection request failed.');
 const images = data.result_type === 'classification' ? [data.frame_png] : [data.frame_png, data.mask_png, data.heatmap_png];
 const [pixels, mask, heatmap] = await Promise.all(images.map(
  async encoded => decode(await (await fetch('data:image/png;base64,' + encoded)).blob())));
 return {pixels, mask, inspectionId:data.inspection_id, physicalPartId:data.physical_part_id,
  heat: heatmap && Float32Array.from(heatmap, n => n/255*.87), view:data.view,
  reject:data.reject, count:data.pixels, score:data.score, threshold:data.threshold, ms:data.inference_ms,
  detector:data.model_name, version:data.model_version,
  label:data.view ? data.view + ' classification' : data.reject ? 'Unclassified anomaly' : 'Within tolerance'};
}
async function submit(input) {
 if (pending || !ready()) return false;
 if (activeBatch && !input.captureId) {
  input = {...input, batchId:activeBatch.id, captureId:crypto.randomUUID()};
 }
 const method = $('method').value;
 const controller = new AbortController();
 const timeout = setTimeout(() => controller.abort('Inspection timed out.'), 15000);
 pending = controller;
 failed = null;
 const run = generation;
 $('message').textContent = 'Inspecting ' + input.source.toLowerCase() + '…';
 controls();
 try {
  let result;
  if (method === 'onnx') {
   result = await inspectOnnx(input, +$('onnxThreshold').value, controller.signal);
  } else {
   const threshold = +$('threshold').value;
   const pixels = input.pixels ?? await decode(input.blob);
   const ref = input.source === 'SIMULATED CONVEYOR' ? V.reference : customRef;
   const browser = V.inspect(pixels, ref, method, threshold);
   result = {...browser, pixels, threshold, detector:method, version:'',
    heat:browser.map.map(value => Math.max(0, Math.min(.87, (value-2)/6))),
    label:signature(browser, pixels, ref)};
  }
  if (run !== generation) return false;
  if (controller.signal.aborted) throw new Error('Inspection timed out.');
  commit(result, input.source);
  if (input.physicalPartId && $('cameraPartId').value.trim() === input.physicalPartId) $('cameraPartId').value = '';
  if (result.inspectionId && input.cameraStartedAt !== undefined) {
   saveCameraTiming(result.inspectionId, performance.now() - input.cameraStartedAt);
  }
  if (result.inspectionId) document.dispatchEvent(new Event('inspection-saved'));
  $('message').textContent = '';
  return result;
 } catch (error) {
  if (run !== generation) return false;
  stop();
  failed = {...input, cameraStartedAt:undefined};
  $('message').textContent = controller.signal.reason === 'Inspection timed out.' ?
   'Inspection timed out. Retry the frame.' : 'Inspection failed. ' + error.message;
  recordCaptureIssue($('message').textContent);
  return false;
 } finally {
  clearTimeout(timeout);
  pending = null;
  controls();
 }
}
function next() {
 const {pixels} = V.specimen(7061+sequence*983, kinds[(sequence+2)%kinds.length]);
 sequence++;
 return submit({pixels, source:'SIMULATED CONVEYOR'});
}
async function replayDemo() {
 if (mode === 'demo') {
  stop();
  $('demoStatus').textContent = 'Demo replay paused. Replay again to resume without duplicate records.';
  return;
 }
 const samples = ['normal', 'scratch', 'normal', 'crack', 'dent', 'normal', 'inclusion', 'normal'];
 const batchId = activeBatch.id;
 const run = generation;
 mode = 'demo';
 controls();
 for (const [i, kind] of samples.entries()) {
  if (run !== generation) return;
  $('demoStatus').textContent = 'Inspecting sample ' + (i + 1) + ' of ' + samples.length;
  const pixels = V.specimen(2219 + i * 773, kind).pixels;
  const captureId = '71ce5c8e-f50f-4387-8a84-' + String(i + 1).padStart(12, '0');
  if (!await submit({pixels, source:'SIMULATED CONVEYOR', batchId, captureId})) {
   if (failed?.captureId === captureId) $('demoStatus').textContent = 'Replay interrupted. Retry or replay to resume.';
   return;
  }
  if (i < samples.length - 1) await new Promise(resolve => setTimeout(resolve, 300));
 }
 if (run === generation) {
  stop();
  $('demoStatus').textContent = 'Eight demo samples recorded. Open the review queue or batch report.';
 }
}
$('replayDemo').onclick = replayDemo;
async function repeat(capture) {
 const run = generation;
 if (await capture() && run === generation) timer = setTimeout(() => repeat(capture), 1000);
}
async function refreshModel() {
 $('refreshModel').disabled = true;
 try {
  if (!offline) {
   const response = await fetch('/health', {signal:AbortSignal.timeout(5000)});
   if (!response.ok) throw new Error('Health request failed');
   const previousVersion = model.model_version;
   model = await response.json();
   if (!activeBatch && (model.model_version !== previousVersion || !$('onnxThreshold').value)) {
    $('onnxThreshold').value = model.recommended_threshold ?? '';
   }
  }
  $('health').textContent = offline ? 'Offline mode. Open the local server to use ONNX.' :
   model.ready ? 'ONNX ready · ' + model.model_name + ' · ' + model.model_version : model.message;
 } catch {
  model = {};
  $('health').textContent = 'Station service unavailable.';
 } finally {
  $('refreshModel').disabled = offline;
  document.dispatchEvent(new Event('model-health'));
  controls();
 }
}
$('refreshModel').onclick = async () => { stop(); await refreshModel(); };
$('method').onchange = () => { stop(); failed = null; controls(); };
$('onnxThreshold').oninput = controls;
$('overlay').onchange = render;
$('threshold').oninput = () => {$('level').textContent = (+$('threshold').value).toFixed(1);};
$('step').onclick = next;
$('retry').onclick = () => submit(failed);
$('cameraPartId').onkeydown = event => {
 if (event.key === 'Enter' && !event.isComposing) {
  event.preventDefault();
  $('capturePart').click();
 }
};
$('run').onclick = () => {
 if (mode === 'replay') return stop();
 mode = 'replay';
 $('run').textContent = 'Pause conveyor';
 repeat(next);
};
$('refs').onchange = async () => {
 stop();
 const run = generation;
 const files = Array.from($('refs').files);
 customRef = null;
 failed = null;
 controls();
 try {
  const samples = await Promise.all(files.map(decode));
  if (run !== generation) return;
  if (samples.length) customRef = V.fit(samples);
  $('message').textContent = samples.length + ' normal references loaded.';
 } catch {
  if (run === generation) $('message').textContent = 'Could not read the reference images.';
 }
 controls();
};
$('product').onchange = async () => {
 const blob = $('product').files[0];
 $('product').value = '';
 if (!blob) return;
 stop();
 await submit({blob, source:'UPLOADED IMAGE'});
};
$('camera').onclick = async () => {
 if (mode === 'camera') return stop();
 stop();
 const run = generation;
 mode = 'camera';
 $('camera').textContent = 'Stop live camera';
 controls();
 try {
  const stream = await navigator.mediaDevices.getUserMedia({video:true, audio:false});
  if (run !== generation) {
   stream.getTracks().forEach(track => track.stop());
   return;
  }
  liveStream = stream;
  for (const track of stream.getVideoTracks()) track.addEventListener('ended', () => {
   if (liveStream !== stream) return;
   stop();
   $('message').textContent = 'Camera disconnected. Reconnect it and start the camera again.';
   recordCaptureIssue($('message').textContent);
  });
  const video = $('video');
  video.srcObject = stream;
  await video.play();
  if (run !== generation) return;
  const frame = canvas();
  const capture = () => {
   const cameraStartedAt = performance.now();
   const physicalPartId = activeBatch ? $('cameraPartId').value.trim() : '';
   frame.getContext('2d').drawImage(video, 0, 0, V.W, V.H);
   return submit({pixels:grayscale(frame), source:'LIVE CAMERA', cameraStartedAt, physicalPartId});
  };
  if (activeBatch) {
   video.hidden = false;
   $('capturePart').onclick = capture;
   $('message').textContent = 'Capture once for each physical part.';
   controls();
  } else {
   repeat(capture);
  }
 } catch {
  if (run !== generation) return;
  stop();
  $('message').textContent = 'Camera unavailable. Check browser permission and use localhost or HTTPS.';
  recordCaptureIssue($('message').textContent);
 }
};
$('exportBtn').onclick = () => {
 const csv = [Object.keys(records[0]), ...records.map(Object.values)].map(row =>
  row.map(value => '"' + String(value).replaceAll('"', '""') + '"').join(',')).join('\r\n');
 const url = URL.createObjectURL(new Blob([csv], {type:'text/csv'}));
 const link = document.createElement('a');
 link.href = url;
 link.download = 'linesight-qc-history.csv';
 link.click();
 setTimeout(() => URL.revokeObjectURL(url), 1000);
};
$('bench').onclick=async()=>{
 stop();benchmarking=true;controls();$('bench').disabled=true;$('metrics').innerHTML='';const threshold=+$('threshold').value;
 for(const method of ['standardized','absolute']){
 let pos=[],neg=[],intersection=0,union=0,correct=0,fr=0,time=0;
 for(let n=0;n<60;n++){if(n%5===0){$('benchmsg').textContent='Benchmarking '+method+' · '+n+'/60';await new Promise(r=>setTimeout(r,0))}
 const sample=V.specimen(900001+n*717,n%2?['scratch','crack','dent','inclusion'][(n>>1)%4]:'normal'),r=V.inspect(sample.pixels,V.reference,method,threshold);
 (n%2?pos:neg).push(r.score);if(!(n%2)&&r.reject)fr++;time+=r.ms;
 for(let i=0;i<V.N;i++){intersection+=r.mask[i]&sample.truth[i];union+=r.mask[i]|sample.truth[i];correct+=r.mask[i]===sample.truth[i]}
 }
 let wins=0;for(const a of pos)for(const b of neg)wins+=a>b?1:a===b?.5:0;
 const values=[method,(wins/(pos.length*neg.length)).toFixed(3),(intersection/union).toFixed(3),(100*correct/(60*V.N)).toFixed(2)+'%',(100*fr/neg.length).toFixed(1)+'%',(time/60).toFixed(2)+' ms'];
 $('metrics').innerHTML+='<tr>'+values.map(v=>'<td>'+v+'</td>').join('')+'</tr>';
 }
 $('benchmsg').textContent='Completed · 30 normal and 30 defective synthetic panels · threshold '+threshold;$('bench').disabled=false;benchmarking=false;controls();
};
const stationSession = (async () => {
 try {
  if (!offline) {
   const response = await fetch('/api/session');
   if (!response.ok) throw new Error('Could not check station access. Reload to retry.');
   const session = await response.json();
   if (session.required && !session.user) {
    $('signInPanel').hidden = false;
    $('signInForm').elements.username.focus();
    return false;
   }
   stationUser = session.user;
   if (stationUser) {
    $('accountControls').hidden = false;
    $('accountIdentity').textContent = stationUser.username + ' · ' + stationUser.role;
   }
  }
  $('workspace').hidden = false;
  refreshModel();
  next();
  return true;
 } catch (error) {
  $('sessionError').textContent = error.message;
  $('sessionError').hidden = false;
  return false;
 }
})();

$('signInForm').onsubmit = async event => {
 event.preventDefault();
 const form = event.currentTarget, button = form.querySelector('button');
 button.disabled = true;
 $('signInStatus').textContent = '';
 try {
  const response = await fetch('/api/session', {method:'POST', headers:{'Content-Type':'application/json', 'X-LineSight-Intent':'1'},
   body:JSON.stringify(Object.fromEntries(new FormData(form)))});
  if (!response.ok) throw new Error((await response.json()).detail || 'Sign-in failed.');
  location.reload();
 } catch (error) {
  $('signInStatus').textContent = error.message;
  button.disabled = false;
 }
};
$('signOut').onclick = async () => {
 $('signOut').disabled = true;
 try {
  const response = await fetch('/api/session', {method:'DELETE', headers:{'X-LineSight-Intent':'1'}});
  if (!response.ok) throw new Error('Sign-out failed. Retry.');
  location.reload();
 } catch (error) {
  $('sessionError').textContent = error.message;
  $('sessionError').hidden = false;
  $('signOut').disabled = false;
 }
};

stationSession.then(allowed => {
 if (!allowed) return;
 const nav = document.querySelector('.workspace-nav');
 const links = [...nav.querySelectorAll('a')].filter(link => {
  const available = ['#audit', '#models'].includes(link.hash) ? stationUser?.role === 'admin' :
   !offline || ['#station', '#evaluation'].includes(link.hash);
  link.hidden = !available;
  return available;
 });
 const panels = document.querySelectorAll('[data-view]');
 const heading = $('workspaceTitle');
 function showView() {
  const selected = links.find(link => link.hash === location.hash.split('?')[0]) || links[0];
  const view = selected.hash.slice(1);
  for (const link of links) {
   if (link === selected) link.setAttribute('aria-current', 'page');
   else link.removeAttribute('aria-current');
  }
  for (const panel of panels) panel.classList.toggle('view-hidden', !panel.dataset.view.split(' ').includes(view));
  heading.hidden = view === 'station';
  heading.textContent = selected.textContent;
  document.title = 'LineSight QC · ' + selected.textContent;
 }
 nav.hidden = false;
 window.addEventListener('hashchange', showView);
 showView();
 if (!offline) {
  const refresh = $('refreshDiagnostics'), status = $('diagnosticStatus');
  function showBrowserState() {
   const cameraAvailable = !!navigator.mediaDevices?.getUserMedia;
   const cameraActive = liveStream?.getVideoTracks().some(track => track.readyState === 'live');
   $('diagnosticCamera').textContent = cameraActive ? 'Streaming' : mode === 'camera' ? 'Opening camera' :
    cameraAvailable ? 'Idle' : 'Unavailable in this browser context';
   $('diagnosticReplay').textContent = mode === 'video' ? $('videoReplayStatus').textContent || 'Opening video' : 'Idle';
  }
  refresh.onclick = async () => {
   refresh.disabled = true;
   status.textContent = 'Checking station…';
   try {
    const response = await fetch('/api/diagnostics', {signal:AbortSignal.timeout(5000)});
    if (!response.ok) throw new Error(response.status === 401 ? 'Sign in again to view diagnostics.' : 'Could not load station data.');
    const data = await response.json();
    $('diagnosticModel').textContent = data.model.ready ? data.model.model_name + ' · ' + data.model.model_version : data.model.message;
    const gib = bytes => (bytes / 1024**3).toLocaleString(undefined, {maximumFractionDigits:2}) + ' GiB';
    $('diagnosticStorage').textContent = data.storage ?
     gib(data.storage.free_bytes) + ' free of ' + gib(data.storage.total_bytes) : 'Capacity unavailable';
    $('diagnosticDatabase').textContent = data.database_ready ? 'Readable' : 'Unavailable';
    const latest = data.last_saved_inspection;
    const inspection = $('diagnosticInspection');
    inspection.textContent = data.database_ready ? 'No saved inspections' : 'Unavailable';
    if (latest) {
     const link = document.createElement('a');
     link.href = '#batches?inspection=' + latest.id;
     link.textContent = [latest.id.slice(0, 8), latest.reject ? 'Reject' : 'Accept', latest.source,
      new Date(latest.created).toLocaleString()].join(' · ');
     inspection.replaceChildren(link);
    }
    status.textContent = 'Checked at ' + new Date().toLocaleTimeString();
   } catch (error) { status.textContent = error.message; }
   finally { refresh.disabled = false; }
  };
  const showDiagnostics = () => {
   if (location.hash === '#diagnostics') refresh.click();
  };
  document.addEventListener('station-controls', showBrowserState);
  document.addEventListener('inspection-saved', showDiagnostics);
  new MutationObserver(showBrowserState).observe($('videoReplayStatus'), {childList:true});
  window.addEventListener('hashchange', showDiagnostics);
  showBrowserState();
  showDiagnostics();
 }
 if (stationUser?.role === 'admin') {
  setupDeploymentView();
  $('auditPanel').hidden = false;
  $('refreshAudit').onclick = async () => {
   $('refreshAudit').disabled = true;
   try {
    const response = await fetch('/api/audit');
    if (!response.ok) throw new Error((await response.json()).detail || 'Could not load audit history.');
    const entries = await response.json();
    const body = $('auditEvents');
    body.replaceChildren();
    for (const entry of entries) {
     const row = body.insertRow();
     for (const value of [entry.created, entry.actor, entry.action, entry.target]) row.insertCell().textContent = value;
    }
    $('auditStatus').textContent = entries.length ? `Showing ${entries.length} most recent events.` : 'No audit events.';
   } catch (error) { $('auditStatus').textContent = error.message; }
   finally { $('refreshAudit').disabled = false; }
  };
  const showAudit = () => { if (location.hash === '#audit') $('refreshAudit').click(); };
  window.addEventListener('hashchange', showAudit);
  showAudit();
 }
});

function setupDeploymentView() {
 const form = $('deployForm'), options = form.elements.checkpoint, status = $('deploymentStatus');
 const deploy = form.querySelector('button[type="submit"]'), rollback = $('rollbackModel'), refresh = $('refreshDeployments');
 let inventory, busy = false;
 function buttons() {
  refresh.disabled = busy;
  deploy.disabled = busy || !inventory || !!inventory.open_batches || !options.value;
  rollback.disabled = busy || !inventory?.previous || !!inventory.open_batches;
 }
 async function request(path, input) {
  const response = await fetch('/api/models' + path, input === undefined ? {} : {
   method:'POST', headers:{'Content-Type':'application/json', 'X-LineSight-Intent':'1'}, body:JSON.stringify(input)
  });
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Model request failed.');
  return data;
 }
 async function load() {
  inventory = await request('');
  const {active, previous, checkpoints, open_batches} = inventory;
  $('activeDeployment').textContent = active.ready ? active.model_name + ' · ' + active.model_version : active.message;
  $('previousDeployment').textContent = previous ? previous.name + ' · ' + previous.version : 'None';
  $('deploymentOpenBatches').textContent = open_batches;
  const selected = options.value;
  options.replaceChildren(new Option('Choose a checkpoint', ''), ...checkpoints.map(name => new Option(name, name)));
  if (checkpoints.includes(selected)) options.value = selected;
  return open_batches ? 'Finish open batches before switching the station model.' :
   checkpoints.length ? '' : 'Place an ONNX checkpoint in the station model directory and refresh.';
 }
 async function run(action, input) {
  if (busy) return;
  busy = true;
  buttons();
  status.textContent = action ? 'Checking and loading the checkpoint…' : 'Loading model information…';
  try {
   const deployed = action ? await request(action, input) : null;
   if (deployed) await refreshModel();
   const message = await load();
   status.textContent = deployed ? 'Active model: ' + deployed.model_name + ' · ' + deployed.model_version : message;
  } catch (error) { status.textContent = error.message; }
  finally { busy = false; buttons(); }
 }
 form.onsubmit = event => {
  event.preventDefault();
  const threshold = form.elements.threshold.value;
  run('/deploy', {checkpoint:options.value, threshold:threshold === '' ? null : Number(threshold)});
 };
 options.onchange = buttons;
 rollback.onclick = () => run('/rollback', {});
 refresh.onclick = () => run('');
 $('modelDeployment').hidden = false;
 const show = () => { if (location.hash === '#models') run(''); };
 window.addEventListener('hashchange', show);
 show();
}
