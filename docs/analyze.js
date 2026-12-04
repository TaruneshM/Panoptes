import {VisitTracker} from './tracking.js';

const bundle='https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22-rc.20250304';
const model='https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite2/int8/1/efficientdet_lite2.tflite';

function seek(video,time) {
  if(Math.abs(video.currentTime-time)<.0001 && video.readyState>=2) return Promise.resolve();
  return new Promise((resolve,reject)=>{
    const timeout=setTimeout(()=>done(new Error('Could not seek in this MP4. Try a different clip.')),12000);
    function done(error) {
      clearTimeout(timeout);
      video.removeEventListener('seeked',success);
      video.removeEventListener('error',failure);
      error ? reject(error) : resolve();
    }
    const success=()=>done(), failure=()=>done(new Error('Video decoding failed.'));
    video.addEventListener('seeked',success);
    video.addEventListener('error',failure);
    video.currentTime=time;
  });
}

export async function analyze(video,points,onProgress,signal) {
  if(!Number.isFinite(video.duration)||video.duration<=0) throw new Error('Select an MP4 with a readable duration.');
  const {FilesetResolver,ObjectDetector}=await import(bundle+'/vision_bundle.mjs');
  const files=await FilesetResolver.forVisionTasks(bundle+'/wasm');
  signal.throwIfAborted();
  const detector=await ObjectDetector.createFromOptions(files,{
    baseOptions:{modelAssetPath:model},runningMode:'IMAGE',categoryAllowlist:['person'],scoreThreshold:.35
  });
  const tracker=new VisitTracker(points,video.duration);
  const tile=document.createElement('canvas');
  tile.width=140;tile.height=160;
  const ctx=tile.getContext('2d');
  function crop(box) {
    const x=Math.max(0,box.originX-.18*box.width),y=Math.max(0,box.originY-.15*box.height);
    const w=Math.min(video.videoWidth-x,box.width*1.36),h=Math.min(video.videoHeight-y,box.height*1.3);
    const scale=Math.min(tile.width/w,tile.height/h);
    ctx.fillStyle='#10191d';ctx.fillRect(0,0,tile.width,tile.height);
    ctx.drawImage(video,x,y,w,h,(tile.width-w*scale)/2,0,w*scale,h*scale);
    return tile.toDataURL('image/jpeg',.72);
  }
  try {
    for(let t=0;t<video.duration;t+=.25) {
      signal.throwIfAborted();
      await seek(video,t);
      const boxes=detector.detect(video).detections.map(d=>d.boundingBox).filter(b=>b && b.width>0 && b.height>0);
      tracker.update(boxes,t,crop);
      onProgress(t,boxes,tracker.crossings);
      await new Promise(resolve=>setTimeout(resolve,0));
    }
    tracker.finish();
    return tracker;
  } finally {
    detector.close();
    await seek(video,0);
  }
}
