/* Registered grayscale surface inspection. All scores use 8-bit intensity units. */
const Vision = (() => {
 const W=256,H=160,N=W*H;
 function rng(seed){return ()=>((seed=(Math.imul(1664525,seed)+1013904223)>>>0)/4294967296)}
 function specimen(seed,kind='normal'){
  const rand=rng(seed), pixels=new Uint8ClampedArray(N),truth=new Uint8Array(N);
  const cx=55+rand()*140,cy=48+rand()*65,slope=rand()*.6-.3,phase=rand()*6;
  for(let y=0;y<H;y++){
   const grain=(rand()-.5)*8;
   for(let x=0;x<W;x++){
    const i=y*W+x,dx=x-cx,dy=y-cy;
    let v=142+29*Math.cos(x/W*3.5-.6)+11*Math.sin(y/38)+grain+4*Math.sin(x*.09+y*2+phase)+(rand()-.5)*15;
    const line=dy-dx*slope;
    let d=0;
    if(kind==='scratch' && Math.abs(dx)<48 && Math.abs(line)<2)d=65;
    if(kind==='crack' && Math.abs(dx)<38 && (Math.abs(line-5*Math.sin(dx*.2))<2 || (dx>0 && Math.abs(line-dx*.5)<1.8)))d=-75;
    if(kind==='dent'){let r=dx*dx/400+dy*dy/160;if(r<1)d=-56*Math.cos(r*1.5)+20*r}
    if(kind==='inclusion' && dx*dx+dy*dy<100+24*Math.sin(dx))d=-63;
    pixels[i]=v+d;truth[i]=Math.abs(d)>18?1:0;
   }
  }
  return {pixels,truth,kind};
 }
 function fit(samples){
  const mean=new Float32Array(N),sq=new Float32Array(N);
  for(const a of samples)for(let i=0;i<N;i++){mean[i]+=a[i]/samples.length;sq[i]+=a[i]*a[i]/samples.length}
  return {mean,std:sq.map((s,i)=>Math.sqrt(Math.max(25,s-mean[i]*mean[i])))};
 }
 function inspect(p,ref,method='standardized',threshold=4){
  const start=performance.now(),map=new Float32Array(N),mask=new Uint8Array(N);
  let count=0,peak=0,top=[];
  for(let y=1;y<H-1;y++)for(let x=1;x<W-1;x++){
   const i=y*W+x;let residual=0;
   for(const j of [i,i-1,i+1,i-W,i+W])residual+=Math.abs(p[j]-ref.mean[j])/(method==='standardized'?ref.std[j]:6);
   const score=map[i]=residual/5;
   if(score>peak)peak=score;
   if(score>=threshold){mask[i]=1;count++}
   if(score>(top[7]||0)){top.push(score);top.sort((a,b)=>b-a);top.length=Math.min(8,top.length)}
  }
  return {map,mask,count,peak,score:top[7]||0,reject:count>=8,ms:performance.now()-start};
 }
 const reference=fit(Array.from({length:24},(_,i)=>specimen(i*917+33).pixels));
 return {W,H,N,specimen,fit,inspect,reference};
})();
if(typeof module!=='undefined')module.exports=Vision;
