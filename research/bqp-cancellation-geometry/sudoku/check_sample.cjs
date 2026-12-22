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
const rows=fs.readFileSync(0,'utf8').trim().split('\n');
let totals={linear:0,pairs:0,lookahead:0,stalled:0};
let work={};
for(const row of rows){
 const [s,a]=row.trim().split(/\s+/);
 assert(/^[0-9]{81}$/.test(s)&&/^[1-9]{81}$/.test(a));
 const res=run("deduce(Array.from('"+s+"',Number))");
 assert(res.values.every((v,i)=>!v||v===+a[i]));
 const how=!res.values.every(Boolean)?'stalled':!res.pairs?'linear':res.pairs.trials?'lookahead':'pairs';
 totals[how]++;
 if(how==="lookahead"){const n=res.pairs.trials;work[n]=(work[n]||0)+1}
 if(how==="stalled")console.log(s,how,res.pairs);
}
console.log(rows.length,totals,"trials",work);
assert.equal(totals.stalled,0);
