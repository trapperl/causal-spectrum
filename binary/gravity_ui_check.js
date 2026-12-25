// Run against a trusted Gravity Lab HTML build. No browser or npm dependencies.
'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');

if(process.argv.length!==3) throw Error('Usage: node binary/gravity_ui_check.js <built-lab.html>');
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
        this.clientHeight=id==='plot'?125:260;
        this.arcs=[];
    }
    appendChild(item){
        if(!this.children.length)this.value=item.value;
        this.children.push(item);
    }
    setAttribute(k,v){this.props[k]=v}
    getContext(){
        const el=this;
        const graphics={
            clearRect(){el.arcs=[]},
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
const firstMatch=(trace,truth,start,end)=>{
    const direction=Math.sign(truth[start][8]);
    if(!direction||direction===Math.sign(truth[start-1][8]))return '—';
    if(trace.length<=start)return 'Stopped';
    if(Math.sign(trace[start-1][6])===direction)return 'Already matched';
    const first=trace.findIndex((row,i)=>i>=start&&i<=end&&Math.sign(row[6])===direction);
    if(first>=start)return (1+first-start)*20+' ms';
    return end<trace.length-1?'Waiting':'No match';
};
function checkRig(key,trace,t){
    const row=trace[Math.min(t,trace.length-1)];
    assert.ok(el(key+'Scale').textContent.includes(Math.abs(row[6]*9.81).toFixed(2)));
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
    const truth=run.adaptive.length>=run.frozen.length?run.adaptive:run.frozen;
    const end=truth.length-1;
    assert.equal(Number(el('seek').max),end);
    assert.equal(el('play').textContent,'Pause');
    click('play');frame(80);at(0);
    click('step');at(1);frame(80);at(1);
    el('speed').value='.25';
    click('play');frame(80);at(2);
    el('speed').value='1';
    click('restart');at(0);frame(100);at(5);
    for(const key of ['change','back']){
        const start=run[key];
        const enabled=Number.isInteger(start)&&start>0&&start<=end;
        assert.equal(el(key).disabled,!enabled);
        if(!enabled)continue;
        click(key);at(start);frame(80);at(start);
        const stop=key==='change'&&run.back?Math.min(run.back-1,end):end;
        for(const t of [start,stop]){
            seek(t);
            assert.ok(el('truth').textContent.includes(Math.abs(truth[t][8]*9.81).toFixed(2)));
            for(const [id,trace] of [['a',run.adaptive],['f',run.frozen]]){
                assert.equal(el(id+'Match').textContent,firstMatch(trace,truth,start,t));
                checkRig(id,trace,t);
            }
        }
    }
    el('plot').onclick({offsetX:57});at(0);
    el('plot').onclick({offsetX:el('plot').clientWidth-18});at(end);
    assert.equal(el('play').textContent,'Replay');
    assert.ok(el('step').disabled);
    resize();
    for(const [id,trace] of [['a',run.adaptive],['f',run.frozen]]){
        checkRig(id,trace,end);
        if(trace.length<end+1)assert.match(el(id+'Badge').textContent,/Stopped/);
    }
    click('play');frame(20);at(1);
    seek(end-1);click('play');frame(40);at(end);frame(100);at(end);
}
console.log('Gravity Lab controls, timing and link geometry passed for '+runs.length+' runs.');
