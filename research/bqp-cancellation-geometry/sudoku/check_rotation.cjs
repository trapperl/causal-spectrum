// Replay the offline controls against a minimal DOM, as in check_app.cjs.
const assert = require('node:assert/strict');
const fs = require('node:fs'), vm = require('node:vm'), path = require('node:path');
const html = fs.readFileSync(path.join(__dirname,'Rotation.html'),'utf8');
function element(){
  return {children:[],style:{},setAttribute(k,v){this[k]=v},append(x){this.children.push(x)}};
}
const ids = Object.fromEntries(Array.from(html.matchAll(/id="(\w+)"/g),m=>[m[1],element()]));
ids.instance.textContent = html.split('id="instance">')[1].split('</script>')[0];
const document = {getElementById:id=>ids[id],createElement:element};
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],{document});
const nodes = ids.board.children;
assert.equal(nodes.length,289);
const {edges,record} = JSON.parse(ids.instance.textContent);
const seen = new Set();
for(const sign of [1,-1])for(const layout of ['grid','raw']){
  ids[sign===1?'plus':'minus'].onclick();
  ids[layout].onclick();
  for(const control of ['next','back']){
    for(let t=0;t<17;t++){
      ids[control].onclick();
      const selected = nodes.map(n=>n.className.split(' ').includes('on'));
      seen.add(selected.join(''));
      assert.equal(selected.filter(Boolean).length,136);
      assert.equal(ids.count.textContent,136);
      assert.equal(ids.bad.textContent,0);
      for(const [x,y] of edges)assert(!(selected[x]&&selected[y]));
      nodes.forEach((n,i)=>{
        const [x,y] = record.coordinates[i];
        assert.equal(n.style.order,layout==='grid'?17*x+y:i);
        assert.equal(selected[i],[0,2,4,6,8,10,12,14].includes((x+sign*y+34-ids.slider.value)%17));
      });
    }
  }
}
assert.equal(seen.size,34);
ids.slider.value='11';
ids.slider.oninput();
assert.equal(ids.phase.textContent,'11 / 16');
nodes.forEach((node,i)=>{
  node.onclick();
  const peers = nodes.flatMap((n,j)=>n.className.includes('neighbor')?[j]:[]);
  assert.equal(peers.length,4);
  assert(peers.every(j=>edges.some(pair=>pair.includes(j)&&pair.includes(i))));
});
console.log('Verified 34 selections, both layouts, both buttons, slider and all 289 neighborhoods');
