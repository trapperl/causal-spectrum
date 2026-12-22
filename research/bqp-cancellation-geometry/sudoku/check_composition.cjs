// Exercise the offline replay and every toggle combination in a minimal DOM.
const fs = require('node:fs'), path = require('node:path'), vm = require('node:vm');
const assert = require('node:assert/strict');
const html = fs.readFileSync(path.join(__dirname,'Composition.html'),'utf8');
function element(){
    return {style:{},children:[],attrs:{},textContent:'',
        append(x){this.children.push(x)},replaceChildren(){this.children=[]},
        setAttribute(k,v){this.attrs[k]=v}};
}
const ids = Object.fromEntries(Array.from(html.matchAll(/id="(\w+)"/g),m=>[m[1],element()]));
ids.outcomes.textContent = html.split('id="outcomes">')[1].split('</script>')[0];
const document = {getElementById:id=>ids[id],createElement:element};
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],{document});
const data=JSON.parse(ids.outcomes.textContent);
assert.equal(ids.questions.children.length,7);
assert.equal(ids.switches.children.length,6);
for (const li of ids.questions.children) assert.match(li.textContent,/[123] or [123]\.$/);
for (let m=0;m<64;m++){
    ids.reset.onclick();
    ids.switches.children.forEach((button,i)=>{
        if(m>>i&1) button.onclick();
        assert.equal(button.attrs['aria-pressed'],String(!!(m>>i&1)));
    });
    const [count,added,cells]=data.cases[m];
    assert.equal(+ids.left.textContent,count);
    assert.equal(+ids.fixed.textContent,cells.filter(s=>s.length===1).length);
    assert.equal(ids.board.children.length,81);
    ids.board.children.forEach((c,i)=>{
        assert.equal(c.textContent+c.children.map(x=>x.textContent).join(''),cells[i]);
    });
}
ids.all.onclick();
assert.equal(+ids.left.textContent,81);
ids.reset.onclick();
assert.equal(+ids.left.textContent,266);
console.log('Checked 64 subsets, 5,184 displayed cells, seven questions and both controls');
