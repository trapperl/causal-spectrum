const assert=require('node:assert/strict'),fs=require('fs'),vm=require('vm');
const html=fs.readFileSync('Ninefold.html','utf8');
const elements={},keys={},storage={};
function element(){
 let e={children:[],append(x){this.children.push(x)},classList:{toggle(){}},style:{},setAttribute(){},focus(){},click(){if(!this.disabled)this.onclick()},showModal(){this.open=true},close(){this.open=false},firstChild:{style:{}}};
 return e
}
const levels=[0,1,2].map(level=>({...element(),dataset:{level}}));
for(const [,id] of html.matchAll(/id="(\w+)"/g))elements[id]=element();
const context=vm.createContext({document:{getElementById:id=>elements[id],createElement:element,querySelectorAll:()=>levels,addEventListener:(k,v)=>keys[k]=v},localStorage:{setItem:(k,v)=>storage[k]=v,getItem:k=>storage[k]},console});
const run=s=>vm.runInContext(s,context);
run(html.split('<script>')[1].split('</script>')[0]);
const click=id=>elements[id].click(),msg=()=>elements.message.textContent;
const solutions=fs.readFileSync('results.log','utf8').trim().split('\n').slice(2).map(l=>l.split(' ').pop());
for(let s of run("samples.flat()")){
 let res=run("answers(Array.from('"+s+"',Number))");assert(!res.cut&&res.a.length===1); assert(solutions.includes(res.a[0].join('')));
 console.log('sample',s.slice(0,8),res.branches)
}
assert(run('cells.length===81 && board.filter(Boolean).length===30'));
click('hint');console.log(msg());click('undo');
click('pencil');run('put(4)');assert(run('notes[sel]===16'));
click('undo');click('pencil');run('put(5)');click('check');assert(msg().includes('matching'));
click('undo');click('solve');assert(msg().includes('Unique'));click('undo');
click('import');elements.code.value='11'+'.'.repeat(79);click('load');assert(elements.err.textContent.includes('Repeated'));
elements.code.value=run('samples[2][1]').match(/.{9}/g).join('\n');click('load');click('solve');console.log(msg());assert(msg().includes('Unique'));
click('new');click('blank');click('solve');assert(msg().includes('several'));
click('undo');click('new');levels[2].click();click('check');assert(msg().includes('unique'));
click('reset');click('yes');
assert(run('(()=>{for(let i=0;i<42;i++){let v=fresh(i%3),res=answers(v); if(res.cut||res.a.length!==1)return false}return true})()'));
assert(run("answers(Array.from('531070000'+samples[0][0].slice(9),Number)).a.length===0"));
console.log('JS checks passed')
const rows=fs.readFileSync('fresh.log','utf8').trim().split('\n').slice(1);
assert.equal(rows.length,50);
for(let i=0;i<50;i++){
 const [puzzle,solution]=rows[i].split(' ').slice(-2);
 click('new');click('library');elements.list.children[i].click();
 assert.equal(run("board.join('')"),puzzle);
 click('solve');assert(msg().includes('Unique'));assert.equal(run("board.join('')"),solution);
 click('undo');assert.equal(run("board.join('')"),puzzle);
}
console.log('50 collection puzzles verified against Python answers')
for(const s of run('samples.flat()')){
 const res=run("deduce(Array.from('"+s+"',Number))");
 const expected=solutions.find(a=>[...s].every((d,i)=>d==='0'||a[i]===d));
 console.log('deduction',s.slice(0,8),res.values.filter(Boolean).length,res.pairs);
 assert.equal(res.values.join(''),expected);
}
let done=0;
for(let i=0;i<50;i++){
 const [puzzle,solution]=rows[i].split(' ').slice(-2);
 click('new');click('library');elements.list.children[i].click();
 assert(!run('deduce(board).pairs?.trials'));
 click('deduce');
 const result=run('board.join("")');
 assert([...result].every((d,j)=>d==='0'||d===solution[j]));
 if(result===solution)done++;
 if(i===49){console.log(msg());assert(msg().includes('modulo 2'));assert.equal(result,solution)}
 if(result!==puzzle){click('undo');assert.equal(run('board.join("")'),puzzle)}
}
assert.equal(done,50);
console.log('50 deduction results checked, completed',done);
click('new');click('blank');click('deduce');assert(!run('board.some(Boolean)'));

click('new');click('challenge');
const challenge=run('board.join("")');
assert.equal(challenge,run('samples[2][1]'));
assert(!run("deduce(board,0).values.every(Boolean)"));
click('deduce');assert.equal(run("board.join('')"),solutions[2]);
assert(msg().includes('Tested 3 placements and ruled out 2'));
click('undo');assert.equal(run('board.join("")'),challenge);
click('hint');assert(msg().includes('pair checks'));click('undo');
click('solve');assert(msg().includes('3 one-step trials'));click('undo');
click('new');click('blank');click('deduce');assert(!run('board.some(Boolean)'));
const kept=run('answers(board,2).a');
assert.equal(kept.length,2);
for(let k=0;k<20;k++){
 const state=kept[0].map((v,i)=>v===kept[1][i]&&(i*19+k*13)%31<17?v:0);
 const partial=run("deduce("+JSON.stringify(state)+").values");
 for(const a of kept)assert(partial.every((v,i)=>!v||v===a[i]));
}
assert.throws(()=>run("deduce(Array.from('531070000'+samples[0][0].slice(9),Number))"),/conflict/);
console.log('Challenge, hint, undo, impossible and ambiguous controls passed');
// Force the cooperative fallback to yield even on small samples.
const tasks=[];
context.setTimeout=fn=>tasks.push(fn);
run('var completed=null; continueSearch(Array(81).fill(0),r=>completed=r,1)');
assert(elements.working.open&&tasks.length===1);
const previous=run("board.join('')");
click('cancelSearch');tasks.shift()();
assert.equal(run('completed'),null);
assert.equal(run("board.join('')"),previous);
assert(!elements.working.open);
for(const s of [run('samples[2][1]'),'0'.repeat(81),'800010000003600000070090200050007000000045700000100030001000068008500010090000400']){
 run("completed=null; continueSearch(Array.from('"+s+"',Number),r=>completed=r,3)");
 while(tasks.length)tasks.shift()();
 assert(!elements.working.open);
 assert(run("!completed.cut&&JSON.stringify(completed.a)===JSON.stringify(answers(Array.from('"+s+"',Number)).a)"));
}
console.log('Cooperative solving, cancellation and all three outcomes verified');
