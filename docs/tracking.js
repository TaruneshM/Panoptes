// Greedy one-to-one association by box overlap at four samples per second.
const foot = b => [b.originX + b.width / 2, b.originY + b.height];
const side = (a,b,p) => (b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0]);

function overlap(a,b) {
  const width = Math.max(0, Math.min(a.originX+a.width,b.originX+b.width)-Math.max(a.originX,b.originX));
  const height = Math.max(0, Math.min(a.originY+a.height,b.originY+b.height)-Math.max(a.originY,b.originY));
  const intersection = width*height;
  return intersection / (a.width*a.height+b.width*b.height-intersection);
}

function inside([x,y], polygon) {
  let result = false;
  for (let i=0,j=polygon.length-1; i<polygon.length; j=i++) {
    const [ax,ay]=polygon[i], [bx,by]=polygon[j];
    if ((ay>y)!==(by>y) && x<(bx-ax)*(y-ay)/(by-ay)+ax) result=!result;
  }
  return result;
}

export class VisitTracker {
  constructor(points, duration) {
    this.line=points.slice(0,2);
    this.zone=points.slice(2);
    this.duration=duration;
    this.tracks=[];
    this.visits=[];
    this.crossings=0;
    this.nextId=1;
  }
  close(track) {
    const visit=track.visit;
    if (!visit) return;
    visit.seconds=Math.min(this.duration,visit.last+.25)-visit.start;
    if (visit.seconds>=2) this.visits.push(visit);
    track.visit=null;
  }
  update(boxes,t,crop) {
    for (const track of this.tracks) {
      if (track.visit && t-track.visit.last>1) this.close(track);
    }
    this.tracks=this.tracks.filter(track=>t-track.last<=1);
    const pairs=[];
    for (const track of this.tracks) boxes.forEach((box,i)=>{
      const score=overlap(track.box,box);
      if(score>=.25) pairs.push({track,i,score});
    });
    pairs.sort((a,b)=>b.score-a.score);
    const used=new Set(), matches=new Map();
    for(const {track,i} of pairs) {
      if(used.has(track)||matches.has(i)) continue;
      used.add(track);
      matches.set(i,track);
    }
    boxes.forEach((box,i)=>{
      const p=foot(box);
      let track=matches.get(i);
      if(track) {
        const previous=foot(track.box), [a,b]=this.line;
        if(side(a,b,previous)>=0 && side(a,b,p)<0 && side(previous,p,a)*side(previous,p,b)<=0) this.crossings++;
      } else {
        track={id:this.nextId++};
        this.tracks.push(track);
      }
      track.box=box;
      track.last=t;
      if(!inside(p,this.zone)) return;
      if(!track.visit) track.visit={id:track.id,start:t,images:[],sampleTimes:[],lastImage:-Infinity};
      const visit=track.visit;
      visit.last=t;
      if(t-visit.lastImage>=.5) {
        visit.images.push(crop(box));
        visit.sampleTimes.push(t);
        if (visit.images.length>4) {
          // Keep the endpoints and discard the most closely spaced interior sample.
          const times=visit.sampleTimes;
          let discard=1;
          for (let j=2;j<times.length-1;j++) {
            if (times[j+1]-times[j-1]<times[discard+1]-times[discard-1]) discard=j;
          }
          times.splice(discard,1);
          visit.images.splice(discard,1);
        }
        visit.lastImage=t;
      }
    });
  }
  finish() {
    this.tracks.forEach(track=>this.close(track));
    this.visits.sort((a,b)=>a.start-b.start);
  }
}
