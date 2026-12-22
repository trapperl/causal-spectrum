const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
const html=fs.readFileSync(path.join(__dirname,'GlobalCounts.html'),'utf8');
function element(){
 return {style:{},attrs:{},children:[],append(...args){this.children.push(...args)},
 replaceChildren(){this.children=[]},setAttribute(k,v){this.attrs[k]=v;},
 querySelectorAll(){return Array(12).fill({focus(){}})}};
}
const ids=Object.fromEntries(Array.from(html.matchAll(/id="(\w+)"/g),m=>[m[1],element()]));
const document={getElementById:id=>ids[id],createElement:element};
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],{document});
for(const mode of ['single','double']){
 ids[mode].onclick();
 const blocked=new Set();
 for(let i=0;i<27;i++){
   assert.equal(ids.verdict.textContent,'1 small request is blocked');
   const triple=['A','B','C'].map((x,j)=>x+(Math.floor(i/3**j)%3+1)).join(', ');
   assert.ok(ids.why.textContent.includes(triple));
   blocked.add(triple);ids.next.onclick();
 }
 assert.equal(blocked.size,27);
}
const choose=(i,v)=>{const select=ids.panel.children[0].children[2+i].children[1];select.value=v;select.onchange();};
choose(3,1);assert.equal(ids.verdict.textContent,'2 small requests are blocked');
choose(3,0);assert.equal(ids.verdict.textContent,'A1 exceeds its capacity');
ids.reset.onclick();assert.equal(ids.verdict.textContent,'1 small request is blocked');
console.log('All 27 triples in both modes, multiple blockages, overload and reset checked');
