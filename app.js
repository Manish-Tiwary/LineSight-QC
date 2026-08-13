const $=id=>document.getElementById(id), V=Vision;
let records=[],timer=null,sequence=0,current,result,customRef;
const kinds=['normal','normal','scratch','normal','crack','normal','dent','inclusion'];
function signature(r){
 if(!r.reject)return 'Within tolerance';
 let x0=V.W,x1=0,y0=V.H,y1=0,positive=0;
 for(let i=0;i<V.N;i++)if(r.mask[i]){
  let x=i%V.W,y=Math.floor(i/V.W);x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y);
  positive+=current.pixels[i]>current.ref.mean[i];
 }
 let width=x1-x0+1,height=y1-y0+1;
 if(width>2.6*height || width>64)return positive/r.count>.6?'Scratch-like':'Crack-like';
 return width>1.3*height?'Dent-like':'Unclassified anomaly';
}
function render(){
 const ctx=$('frame').getContext('2d'),img=ctx.createImageData(V.W,V.H),mode=$('overlay').value;
 for(let i=0;i<V.N;i++){const v=current.pixels[i],a=mode==='Original'?0:mode==='Segmentation'?result.mask[i]*.85:Math.max(0,Math.min(.87,(result.map[i]-2)/6));
 img.data.set([v*(1-a)+255*a,v*(1-a)+75*a,v*(1-a)+15*a,255],i*4)}
 ctx.putImageData(img,0,0);
}
function inspect(pixels,ref,source){
 current={pixels,ref};result=V.inspect(pixels,ref,$('method').value,+$('threshold').value);
 const id=String(records.length+1).padStart(5,'0'),label=signature(result),decision=result.reject?'REJECT':'ACCEPT';
 records.push({id,source,label,decision,score:result.score.toFixed(2),threshold:$('threshold').value,detector:$('method').value,ms:result.ms.toFixed(2)});
 $('part').textContent='PART '+id;$('source').textContent=source;$('decision').textContent=decision;$('decision').className=result.reject?'bad':'';
 $('area').textContent=(100*result.count/V.N).toFixed(2)+'%';$('signature').textContent=label;$('score').textContent=result.score.toFixed(2);$('latency').textContent=result.ms.toFixed(2)+' ms';
 const rejects=records.filter(x=>x.decision==='REJECT').length;
 $('total').textContent=records.length;$('reject').textContent=rejects;$('accept').textContent=records.length-rejects;$('rate').textContent=Math.round(100*(1-rejects/records.length))+'%';
 $('history').innerHTML=records.slice(-30).reverse().map(r=>'<tr><td>'+r.id+'</td><td>'+r.label+'</td><td>'+r.decision+'</td><td>'+r.score+'</td></tr>').join('');render();
}
function next(){const sample=V.specimen(7061+sequence*983,kinds[(sequence + 2) % kinds.length]);sequence++;inspect(sample.pixels,V.reference,'SIMULATED CAMERA')}
function stop(){closeCamera();clearInterval(timer);timer=null;$('run').textContent='Start conveyor'}
$('step').onclick=next;$('run').onclick=()=>{if(timer)return stop();next();timer=setInterval(next,1000);$('run').textContent='Pause conveyor'};
$('overlay').onchange=render;$('threshold').oninput=()=>{$('level').textContent=(+$('threshold').value).toFixed(1)};
async function decode(file){const image=await createImageBitmap(file),canvas=document.createElement('canvas');canvas.width=V.W;canvas.height=V.H;const ctx=canvas.getContext('2d');ctx.drawImage(image,0,0,V.W,V.H);image.close();const rgba=ctx.getImageData(0,0,V.W,V.H).data;return Uint8Array.from({length:V.N},(_,i)=>.299*rgba[i*4]+.587*rgba[i*4+1]+.114*rgba[i*4+2])}
$('refs').onchange=async()=>{stop();$('product').disabled=true;try{const samples=await Promise.all(Array.from($('refs').files,decode));if(!samples.length)return;customRef=V.fit(samples);camera.disabled=false;$('product').disabled=false;$('message').textContent=samples.length+' normal references loaded.'}catch{$('message').textContent='Could not read reference image.'}};
$('product').onchange=async()=>{stop();try{inspect(await decode($('product').files[0]),customRef,'UPLOADED IMAGE')}catch{$('message').textContent='Could not read product image.'}};
$('exportBtn').onclick=()=>{const csv=[Object.keys(records[0]),...records.map(Object.values)].map(row=>row.join(',')).join('\r\n'),url=URL.createObjectURL(new Blob([csv],{type:'text/csv'})),a=document.createElement('a');a.href=url;a.download='visioninspect-history.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};
$('bench').onclick=async()=>{
 stop();$('bench').disabled=true;$('metrics').innerHTML='';const threshold=+$('threshold').value;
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
 $('benchmsg').textContent='Completed · 30 normal and 30 defective synthetic panels · threshold '+threshold;$('bench').disabled=false;
};
next();

let liveStream=null;
function closeCamera(){
 if(liveStream)liveStream.getTracks().forEach(track=>track.stop());
 liveStream=null;$('video').srcObject=null;$('camera').textContent='Start live camera';
}
$('camera').onclick=async()=>{
 if(liveStream){stop();return}
 stop();$('camera').disabled=true;
 try{
  liveStream=await navigator.mediaDevices.getUserMedia({video:true,audio:false});
  const video=$('video');video.srcObject=liveStream;await video.play();
  const canvas=document.createElement('canvas');canvas.width=V.W;canvas.height=V.H;
  const ctx=canvas.getContext('2d',{willReadFrequently:true});
  function capture(){ctx.drawImage(video,0,0,V.W,V.H);const data=ctx.getImageData(0,0,V.W,V.H).data;
   inspect(Uint8Array.from({length:V.N},(_,i)=>.299*data[4*i]+.587*data[4*i+1]+.114*data[4*i+2]),customRef,'LIVE CAMERA')}
  capture();timer=setInterval(capture,1000);$('camera').textContent='Stop live camera';
 }catch{closeCamera();$('message').textContent='Camera unavailable. Check browser permission and use localhost or HTTPS.'}
 finally{$('camera').disabled=false}
};

