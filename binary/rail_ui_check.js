// Run the exact offline replay script in Node. No network, browser or sound device.
'use strict';
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
if(process.argv.length!==3) throw Error('Run node binary/rail_ui_check.js Chess-in-the-Dark.html');
const page=fs.readFileSync(process.argv[2],'utf8');
assert.doesNotMatch(page,/\/\* DATA \*\/|<script src|\bfetch\(/);
const script=page.match(/<script>([\s\S]*?)<\/script>/)[1];
const book=JSON.parse(script.match(/const data=(\{[\s\S]*?\});\s*\/\/ Own two-tone silhouettes/)[1]);
const elements=Object.create(null);
function node(tagName='div'){
  return {tagName:tagName.toUpperCase(),children:[],attrs:{},style:{},
    hidden:false,disabled:false,innerHTML:'',textContent:'',value:'',className:'',
    appendChild(child){this.children.push(child)},
    replaceChildren(){this.children=[]},
    setAttribute(k,v){this.attrs[k]=v},removeAttribute(k){delete this.attrs[k];delete this[k]}};
}
for(const m of page.split('<script>')[0].matchAll(/<(\w+)\b[^>]*?\bid="([^"]+)"/g)){
  assert.ok(!elements[m[2]],'duplicate '+m[2]);
  elements[m[2]]=node(m[1]);
}
function get(id){assert.ok(elements[id],id);return elements[id]}
const timers=new Map();
let timer=0,listener=null,plays=0,audioContexts=0,latest;
class AudioContext{
  constructor(){audioContexts++;this.state='running'}
  createBuffer(ch,length,rate){
    assert.ok(ch===1||ch===2);assert.equal(length,4096);assert.equal(rate,24000);
    const arrays=Array.from({length:ch},()=>new Float32Array(length));
    return {getChannelData(i){return arrays[i]}};
  }
  createBufferSource(){
    return {connect(){},disconnect(){},stop(){},start(){
      latest=this.buffer.getChannelData(0);
      assert.ok(latest.some(x=>x!==0));plays++;
    }};
  }
}
const runtime=vm.createContext({
  atob,window:{AudioContext},
  document:{createElement:node,getElementById:get,addEventListener(k,fn){assert.equal(k,'keydown');listener=fn}},
  setTimeout(fn){timers.set(++timer,fn);return timer},clearTimeout(id){timers.delete(id)}
});
vm.runInContext(script,runtime);
const press=el=>{assert.ok(!el.disabled);el.onclick()};
const click=id=>press(get(id));
const choose=(id,i)=>{get(id).value=String(i);get(id).onchange()};
const seek=i=>press(get('timeline').children[i]);
const tick=()=>{
  assert.equal(timers.size,1);
  const [id,fn]=timers.entries().next().value;
  timers.delete(id);fn();
};
const key=key=>listener({key,preventDefault(){},target:node()});
assert.equal(audioContexts,0);
assert.equal(get('grid').children.length,64);
assert.equal(get('trial').children.length,book.trials.length);
assert.equal(get('mode').children.length,book.modes.length);
assert.equal(get('scores').children.length,book.modes.length);
assert.equal(get('reveal').attrs['aria-pressed'],'false');
let positions=0;
for(const [k,trial] of book.trials.entries()){
  choose('trial',k);
  const hidden=trial.frames.filter(f=>f.hidden);
  assert.equal(hidden.length,book.gap);
  assert.equal(get('timeline').children.length,trial.frames.length);
  assert.equal(get('ledger').children.length,book.gap);
  for(const [j,mode] of book.modes.entries()){
    press(get('scores').children[j]);
    assert.equal(get('mode').value,String(j));
    assert.equal(get('scores').children[j].children[2].textContent,mode.correct+'/'+mode.total);
    const previous=f=>f.traces[mode.key];
    let n=0;
    for(const [i,f] of trial.frames.entries()){
      seek(i);
      const t=previous(f);
      if(f.hidden)n++;
      positions++;
      assert.equal(t.board.length,64);
      assert.equal(t.path.length,n);
      assert.equal(get('grid').attrs['data-grid'],t.board.join(','));
      assert.equal(get('camera').hidden,f.hidden);
      assert.equal(get('cover').hidden,!f.hidden);
      assert.equal(get('back').disabled,i===0);
      assert.equal(get('next').disabled,i+1===trial.frames.length);
      assert.equal(get('heard').disabled,!t.audio);
      assert.equal(get('camera').src,f.hidden?undefined:f.image);
      assert.match(f.image,/^data:image\/png;base64,/);
      if(f.hidden){
        assert.equal(get('actual').textContent,'Move hidden');
        assert.equal(get('verdict').textContent,'Estimate');
        assert.ok(!get('grid').children.some(x=>x.className.includes('miss')));
      }
      const count=plays;
      if(t.audio){
        click('heard');
        assert.equal(plays,count+1);
        const bytes=Buffer.from(t.audio.split(',')[1],'base64');
        const channels=bytes.readUInt16LE(22);
        const offset=bytes.indexOf('data')+8;
        for(let z=0;z<latest.length;z+=37)
          assert.equal(latest[z],bytes.readInt16LE(offset+z*2*channels)/32768);
      }
      const prior=get('grid').attrs['data-grid'];
      const ledger=get('ledger').children;
      for(const [z,b] of ledger.entries()){
        assert.equal(b.disabled,z>=n);
        assert.ok(b.innerHTML.endsWith((z<n?'••••':'–')+'</span>'));
      }
      click('reveal');
      assert.equal(get('camera').src,f.image);
      assert.equal(get('grid').attrs['data-grid'],prior);
      const wrong=t.board.filter((v,z)=>v!==f.truth[z]).length;
      assert.equal(get('grid').children.filter(x=>x.className.includes('miss')).length,wrong);
      for(const [z,b] of ledger.entries()){
        assert.equal(b.disabled,z>=n);
        assert.ok(b.innerHTML.endsWith((z<n?hidden[z].move:'–')+'</span>'));
        if(z<n){
          assert.ok(b.innerHTML.includes('>'+t.path[z]+'</span>'));
          assert.equal(b.innerHTML.includes('changed'),t.path[z]!==previous(hidden[z]).move);
        }
      }
      click('reveal');
      assert.equal(get('camera').hidden,f.hidden);
      assert.equal(timers.size,0);
    }
  }
}
choose('mode',0);choose('trial',0);
click('play');tick();tick();
assert.equal(get('actual').textContent,'Move hidden');
click('play');assert.equal(timers.size,0);
key('ArrowLeft');assert.equal(get('camera').hidden,false);
key('ArrowRight');assert.equal(get('camera').hidden,true);
click('play');choose('mode',1);assert.equal(timers.size,0);
click('play');choose('trial',1);assert.equal(timers.size,0);
choose('mode',0);click('play');
for(let i=1;i<book.trials[1].frames.length;i++)tick();
assert.equal(timers.size,0);assert.ok(get('next').disabled);
click('play');assert.ok(get('back').disabled);
click('play');assert.equal(timers.size,0);
assert.equal(audioContexts,1);
console.log('Checked',positions,'recorded estimates, answer masking, path revisions, PCM playback and replay controls.');
