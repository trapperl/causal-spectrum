// Exercise a trusted lab build in Node, including timing, geometry and stereo playback.
'use strict';
const fs=require('node:fs');
const vm=require('node:vm');
const assert=require('node:assert/strict');
if(process.argv.length!==3) throw Error('Run node binary/listen_ui_check.js <built-lab.html>');
const html=fs.readFileSync(process.argv[2],'utf8');
assert.doesNotMatch(html,/\/\* DATA \*\/|<script src|\bfetch\(|@id|@name/);
const scripts=Array.from(html.matchAll(/<script>([\s\S]*?)<\/script>/g),m=>m[1]);
assert.equal(scripts.length,1);
const ids=Array.from(html.split('<script>')[0].matchAll(/\bid="([^"]+)"/g),m=>m[1]);
assert.equal(new Set(ids).size,ids.length);
const elements=Object.fromEntries(ids.map(id=>[id,{
  style:{},value:'',attributes:{},
  setAttribute(key,v){this.attributes[key]=v}
}]));
function get(id){assert.ok(elements[id],id);return elements[id]}
get('speed').value='0.25';

let now=0, next, clips=[];
class AudioContext {
  constructor(){this.currentTime=0}
  async resume(){}
  createBuffer(n,len,hz){
    assert.deepEqual([n,len,hz],[2,160,8000]);
    const data=[new Float32Array(len),new Float32Array(len)];
    return {getChannelData:i=>data[i]};
  }
  createBufferSource(){
    return {connect(){},start(t){clips.push({t,buffer:this.buffer})}};
  }
}
const runtime=vm.createContext({
  window:{AudioContext},
  document:{getElementById:get},
  performance:{now:()=>now},
  requestAnimationFrame(f){next=f;return 1},
  cancelAnimationFrame(){next=null}
});
vm.runInContext(scripts[0],runtime);
const book=JSON.parse(vm.runInContext('JSON.stringify(book)',runtime));
const press=id=>get(id).onclick();
const seek=t=>{get('seek').value=t;get('seek').oninput()};
const time=()=>Number(get('seek').value);
const close=(a,b)=>assert.ok(Math.abs(a-b)<1e-6,[a,b].join(' ≠ '));

function checkRig(arm,state,t){
  const [q,r,,hq,hr]=state.trace[Math.min(t,state.trace.length-1)];
  const svg=get(arm+'Pose').innerHTML;
  assert.doesNotMatch(svg,/NaN|Infinity|undefined/);
  const paths=Array.from(svg.matchAll(/<polyline points="([^"]+)"/g),m=>m[1]);
  for(const [path,a,b] of [[paths[0],q,r],[paths.at(-1),hq,hr]]){
    const [x0,y0,x1,y1,x2,y2]=path.split(/[ ,]+/).map(Number);
    close(x1-x0,96*Math.sin(a));
    close(y0-y1,96*Math.cos(a));
    close(x2-x1,72*Math.sin(a+b));
    close(y1-y2,72*Math.cos(a+b));
  }
}

async function check(run){
  press(run.kind);
  assert.equal(get(run.kind).attributes['aria-pressed'],'true');
  assert.equal(time(),run.start-10);
  assert.doesNotMatch(get('setup').innerHTML,/NaN|undefined/);
  assert.match(get('setup').innerHTML,({real:/Striker/,decoy:/Speaker/,copy:/Digital copy/})[run.kind]);
  assert.equal(get('adaptiveEar').textContent,'Waiting');
  seek(run.start-1);
  assert.match(get('camera').textContent,/on/);
  press('step');
  assert.equal(time(),run.start);
  assert.match(get('camera').textContent,/off.*400 ms/);
  press('knock');
  assert.equal(time(),run.hit);
  for(const arm of ['adaptive','frozen']){
    assert.equal(get(arm+'Ear').textContent,run[arm].react?'Applied':'Ignored');
  }
  clips=[];
  await press('hear');
  assert.equal(clips.length,3);
  clips.forEach(({t,buffer},index)=>{
    close(t,index*.22);
    for(let side=0;side<2;side++){
      assert.deepEqual(Array.from(buffer.getChannelData(side),v=>128*v),run.pcm[side]);
    }
  });
  for(let t=160;t<=360;t++){
    seek(t);
    assert.equal(get('camera').className==='dark',t>=run.start&&t<run.start+20);
    for(const arm of ['adaptive','frozen']) checkRig(arm,run[arm],t);
  }
  assert.equal(get('step').disabled,true);
  press('back');
  assert.equal(time(),run.start+20);
  assert.match(get('camera').textContent,/on/);
  press('finish');
  assert.equal(time(),360);
  for(const arm of ['adaptive','frozen']){
    assert.equal(get(arm+'State').textContent==='Held',run[arm].held);
  }
  press('play');
  const tick=time();
  next(now+=80);
  assert.equal(time(),tick+1);
  press('play');
  assert.equal(next,null);
  get('speed').value='1';
  press('play');
  next(now+=5000);
  assert.equal(time(),Math.max(run.adaptive.trace.length,run.frozen.trace.length)-1);
  assert.equal(get('play').textContent,'Replay');
  get('speed').value='0.25';
  press('reset');
  assert.equal(time(),run.start-10);
}

(async()=>{
  assert.deepEqual(book.runs[0].pcm,book.runs[2].pcm);
  assert.equal((get('rows').innerHTML.match(/<tr>/g)||[]).length,4);
  assert.doesNotMatch(get('rows').innerHTML,/null|undefined/);
  assert.match(get('recall').textContent,new RegExp(book.carry+' holds in '+book.original_n));
  assert.match(get('recall').textContent,new RegExp('held '+book.retained));
  for(const run of book.runs) await check(run);
  console.log('Listening Lab controls, 400 ms gap, true and estimated poses and stereo samples passed for all three recordings.');
})().catch(err=>{console.error(err);process.exitCode=1});
