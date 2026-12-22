// Exercise the saved lesson offline in a minimal DOM.
const assert = require('node:assert/strict');
const fs = require('node:fs'), path = require('node:path'), vm = require('node:vm');
const html = fs.readFileSync(path.join(__dirname,'Operations.html'),'utf8');
function element(){return {children:[],append(x){this.children.push(x)}}}
const ids = Object.fromEntries(Array.from(html.matchAll(/id="(\w+)"/g),m=>[m[1],element()]));
const document = {getElementById:id=>ids[id],createElement:element};
ids.tables.textContent = html.split('id="tables">')[1].split('</script>')[0];
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],{document});
const {laws} = JSON.parse(ids.tables.textContent);
assert.equal(ids.checks.textContent,'2,560 edge checks passed');
for(let k=0;k<2;k++){
  const nodes=ids['table'+k].children.filter(el=>el.onclick);
  assert.equal(nodes.length,256);
  assert.equal(nodes.filter(el=>el.className.includes('back')).length,k?7:3);
  nodes.forEach((node,i)=>{
    node.onclick();
    const x=Math.floor(i/16),y=i%16;
    for(let t=0;t<2;t++){
      const z=laws[t].table[x][y];
      assert.equal(ids['value'+t].textContent,x+' ∘ '+y+' = '+z);
    }
  });
}
ids.x.value='1';ids.y.value='4';ids.x.onchange();
assert(ids.value0.textContent.startsWith('1 ∘ 4'));
ids.reset.onclick();
assert.notEqual(ids.value0.textContent,ids.value1.textContent);
console.log('Verified all 512 interactive cells, input selectors, reset and edge count');
