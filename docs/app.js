import {analyze} from './analyze.js';

const el=id=>document.getElementById(id);
const video=el('video'), canvas=el('frame'), ctx=canvas.getContext('2d');
let url,points=[],controller,csvUrl;
function valid() {
  if(points.length<5) return false;
  const zone=points.slice(2);
  const area=zone.reduce((a,[x,y],i)=>{const next=zone[(i+1)%zone.length];return a+x*next[1]-y*next[0];},0);
  return Math.abs(area)>2 && (points[0][0]!==points[1][0]||points[0][1]!==points[1][1]);
}
function controls() {
  const ready=!canvas.hidden, busy=Boolean(controller);
  el('run').disabled=!ready||busy||!valid();
  el('clip').disabled=busy;
  el('reset').hidden=!ready||busy||!points.length;
  el('undo').hidden=el('reset').hidden;
  el('cal').hidden=!ready;
  el('stop').hidden=!busy;
  canvas.style.cursor=busy?'default':'crosshair';
}
function draw(boxes=[]) {
  ctx.drawImage(video,0,0,canvas.width,canvas.height);
  ctx.lineWidth=Math.max(2,canvas.width/440);
  ctx.strokeStyle='#ffc269';
  for(const b of boxes) ctx.strokeRect(b.originX,b.originY,b.width,b.height);
  for(const [i,group] of [points.slice(0,2),points.slice(2)].entries()) {
    if(!group.length) continue;
    ctx.strokeStyle=ctx.fillStyle=i?'#c1f489':'#60cffa';
    ctx.beginPath();group.forEach(([x,y],j)=>j?ctx.lineTo(x,y):ctx.moveTo(x,y));
    if(i && group.length>=3) ctx.closePath();
    ctx.stroke();
    group.forEach(([x,y])=>{ctx.beginPath();ctx.arc(x,y,ctx.lineWidth*1.7,0,Math.PI*2);ctx.fill();});
  }
  el('coords').textContent='entrance_points = '+JSON.stringify(points.slice(0,2))+'\nshelf_corners = '+JSON.stringify(points.slice(2));
}
function clearResults() {
  if(csvUrl) URL.revokeObjectURL(csvUrl);
  csvUrl=null;
  el('results').replaceChildren();
}
function updated() {
  clearResults();draw();controls();
  el('status').textContent=points.length<2?'Click two endpoints across the doorway or aisle.':!valid()?'Mark at least three corners around the shelf floor area.':'Zones ready. Adjust them for this camera or select Analyze clip.';
}
el('clip').onchange=e=>{
  if(url) URL.revokeObjectURL(url);
  clearResults();points=[];canvas.hidden=true;controls();
  el('status').textContent='';
  const file=e.target.files[0];
  if(file){url=URL.createObjectURL(file);video.src=url;}
};
video.onloadeddata=()=>{
  canvas.width=video.videoWidth;canvas.height=video.videoHeight;
  points=[[1430,923],[830,923],[250,917],[640,912],[795,1079],[130,1079]]
    .map(([x,y])=>[Math.round(x*(canvas.width-1)/1919),Math.round(y*(canvas.height-1)/1079)]);
  canvas.hidden=false;updated();
  el('status').textContent='Blue counts crossings and green marks the shelf floor. Use Redraw zones if these guides miss the aisle.';
};
video.onerror=()=>{canvas.hidden=true;controls();el('status').textContent='This browser could not decode this clip. Try an H.264 MP4.';};
canvas.onclick=e=>{
  if(controller)return;
  const r=canvas.getBoundingClientRect();
  points.push([Math.min(canvas.width-1,Math.floor((e.clientX-r.left)*canvas.width/r.width)),Math.min(canvas.height-1,Math.floor((e.clientY-r.top)*canvas.height/r.height))]);
  updated();
};
el('reset').onclick=()=>{points=[];updated();};
el('undo').onclick=()=>{points.pop();updated();};
el('stop').onclick=()=>{controller?.abort();el('status').textContent='Cancelling…';};

function renderResults({visits,crossings}) {
  const results=el('results');
  const title=document.createElement('h2');
  title.textContent=crossings+' inward crossings · '+visits.length+' shelf visits';
  results.append(title);
  const text=document.createElement('p');
  text.textContent=visits.length?'Review the sampled frames for each visit. Colab also runs the automated item-pickup check.':'No tracked shopper stayed in the selected floor zone for two seconds.';
  results.append(text);
  const rows=['visit,track,start_sec,duration_sec'];
  visits.forEach((visit,i)=>{
    const item=document.createElement('details'),label=document.createElement('summary');
    label.textContent='Visit '+(i+1)+' · '+visit.start.toFixed(2)+' s into clip · '+visit.seconds.toFixed(2)+' s in zone';
    item.append(label);
    visit.images.forEach((src,j)=>{const img=new Image();img.src=src;img.alt='Visit '+(i+1)+', sample '+(j+1);item.append(img);});
    item.open=i===0;results.append(item);
    rows.push([i+1,visit.id,visit.start.toFixed(2),visit.seconds.toFixed(2)].join(','));
  });
  csvUrl=URL.createObjectURL(new Blob([rows.join('\n')+'\n'],{type:'text/csv'}));
  const link=document.createElement('a');link.href=csvUrl;link.download='panoptes-visits.csv';link.textContent='Download visit CSV';results.append(link);
}
el('run').onclick=async()=>{
  if(controller||!valid())return;
  controller=new AbortController();clearResults();controls();
  const progress=el('progress');progress.hidden=false;progress.removeAttribute('value');
  el('status').textContent='Loading the browser detector…';
  try {
    const result=await analyze(video,points,(t,boxes,crossings)=>{
      draw(boxes);progress.max=video.duration;progress.value=t;
      el('status').textContent='Analyzing '+t.toFixed(1)+' / '+video.duration.toFixed(1)+' s · '+crossings+' crossings';
    },controller.signal);
    renderResults(result);el('status').textContent='Analysis complete.';
  } catch(error) {
    el('status').textContent=controller.signal.aborted?'Analysis cancelled.':'Analysis failed. '+error.message;
  } finally {progress.hidden=true;controller=null;controls();if(video.readyState>=2)draw();}
};
