// Run against a trusted Diagnostic Lab HTML build. No browser or npm dependencies.
'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');

if(process.argv.length!==3) throw Error('Usage: node binary/identify_ui_check.js <built-lab.html>');
const html=fs.readFileSync(process.argv[2],'utf8');
const ids=Array.from(html.matchAll(/\bid="([^"]+)"/g),m=>m[1]);
assert.equal(new Set(ids).size,ids.length);
assert.equal((html.match(/<script>/g)||[]).length,1);
assert.equal((html.match(/<\/script>/g)||[]).length,1);
assert.doesNotMatch(html,/\/\* DATA \*\/|<script src|fetch\(/);

class Element{
    constructor(id){
        this.id=id;
        this.children=[];
        this.props={};
        this.style={};
        this.value='';
        this.clientWidth=id==='plot'?900:260;
        this.clientHeight=id==='plot'?158:id.endsWith('Test')?32:260;
        this.arcs=[];
        this.bars=[];
    }
    appendChild(item){
        if(!this.children.length)this.value=item.value;
        this.children.push(item);
    }
    setAttribute(k,v){this.props[k]=v}
    getContext(){
        const el=this;
        const graphics={
            clearRect(){el.arcs=[];el.bars=[]},
            fillRect(...args){el.bars.push(args)},
            arc(...args){el.arcs.push(args)},
            createRadialGradient(){return {addColorStop(){}}}
        };
        return new Proxy(graphics,{get:(target,k)=>target[k]||function(){}});
    }
}

let now=0,nextFrame,resize;
const nodes=Object.fromEntries(ids.map(k=>[k,new Element(k)]));
const el=id=>{assert.ok(id in nodes,id);return nodes[id]};
el('speed').value='1';
const context=vm.createContext({
    window:{
        devicePixelRatio:2,
        matchMedia(){return {matches:false}},
        addEventListener(name,handler){if(name==='resize')resize=handler}
    },
    document:{getElementById:el,createElement:k=>new Element(k)},
    performance:{now:()=>now},
    requestAnimationFrame(fn){nextFrame=fn}
});
const script=html.split('<script>')[1].split('</script>')[0];
vm.runInContext(script,context);
const runs=vm.runInContext('DATA.runs',context);
assert.ok(runs.length>0);
assert.equal(el('case').children.length,runs.length);
const click=id=>{assert.ok(!el(id).disabled,id);el(id).onclick()};
const frame=ms=>nextFrame(now+=ms);
const seek=t=>{el('seek').value=String(t);el('seek').oninput()};
const at=t=>assert.equal(Number(el('seek').value),t);
const names=['Normal','Gravity','Motor','Drag','Payload'];
function checkRig(key,trace,t){
    const p=Math.min(t,trace.length-1),row=trace[p];
    assert.equal(el(key+'Cause').textContent,names[row[6]]);
    if(row[6]===0) assert.equal(el(key+'Scale').textContent,'Original setting');
    else if(row[6]===4) assert.equal(el(key+'Scale').textContent,(row[8]<1?'Lighter tip':'Heavier tip'));
    else assert.ok(el(key+'Scale').textContent.includes(Math.abs(row[8]).toFixed(2)));
    const tap=trace.slice(0,p+1).findLastIndex(row=>row[9]!==0);
    const displayed=el(key+'Tap').textContent;
    if(tap===-1)assert.equal(displayed,'None yet');
    else{
        assert.ok(displayed.includes(Math.abs(trace[tap][9]).toFixed(2)));
        assert.ok(displayed.endsWith((tap/50).toFixed(2)+' s'));
    }
    const graph=el(key+'Test'), bars=graph.bars;
    const taps=trace.slice(Math.max(0,p-11),p+1).map(row=>row[9]);
    assert.equal(bars.length,taps.length*2);
    for(let k=0;k<taps.length;k++){
        assert.ok(Math.abs(bars[k*2+1][3]+taps[k]*(graph.clientHeight/2-2)/1.5)<1.e-9);
    }
    assert.ok(el(key+'Torque').textContent.includes(Math.abs(row[7]).toFixed(2)));
    const canvas=el(key+'Rig'), cx=canvas.clientWidth/2,cy=canvas.clientHeight/2;
    const r=Math.min(cx,cy)*.8;
    // The final four circles mark the true elbow and tip and their two estimates.
    const points=canvas.arcs.slice(-4);
    assert.equal(points.length,4);
    for(let j=0;j<4;j++){
        const a=row[j<2?0:4],b=a+row[j<2?1:5];
        const x=cx+r*(4*Math.sin(a)+(j%2)*3*Math.sin(b))/7;
        const y=cy-r*(4*Math.cos(a)+(j%2)*3*Math.cos(b))/7;
        assert.ok(Math.abs(points[j][0]-x)<1.e-8);
        assert.ok(Math.abs(points[j][1]-y)<1.e-8);
    }
}

for(const [index,run] of runs.entries()){
    el('case').value=String(index);el('case').onchange();
    at(0);
    const truth=run.adaptive.length>=run.previous.length?run.adaptive:run.previous;
    const end=truth.length-1;
    assert.equal(Number(el('seek').max),end);
    assert.equal(el('play').textContent,'Pause');
    click('play');frame(80);at(0);
    click('step');at(1);frame(80);at(1);
    el('speed').value='.25';
    click('play');frame(80);at(2);
    el('speed').value='1';
    click('restart');at(0);frame(100);at(5);
    for(const key of ['change','back','hit']){
        const start=run[key];
        const enabled=Number.isInteger(start)&&start>0&&start<=end;
        assert.equal(el(key).disabled,!enabled);
        if(!enabled)continue;
        click(key);at(start);frame(80);at(start);
        for(const t of [start-1,start,Math.min(end,start+25)]){
            seek(t);
            const changed=run.change!=null&&run.change<=t&&(run.back==null||t<run.back);
            assert.equal(el('truth').textContent,names[changed?run.truth:0]);
            for(const [id,trace] of [['a',run.adaptive],['p',run.previous]]){
                checkRig(id,trace,t);
            }
        }
    }
    el('plot').onclick({offsetX:86});at(0);
    el('plot').onclick({offsetX:el('plot').clientWidth-18});at(end);
    assert.equal(el('play').textContent,'Replay');
    assert.ok(el('step').disabled);
    resize();
    for(const [id,trace] of [['a',run.adaptive],['p',run.previous]]){
        checkRig(id,trace,end);
        if(trace.length<end+1)assert.match(el(id+'Badge').textContent,/Stopped/);
    }
    click('play');frame(20);at(1);
    seek(end-1);click('play');frame(40);at(end);frame(100);at(end);
}
console.log('Diagnostic Lab controls, timing and link geometry passed for '+runs.length+' runs.');
