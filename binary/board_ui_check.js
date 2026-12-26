// Exercise the offline controls and actual embedded inference code in Node.
'use strict';
const fs=require('node:fs');
const vm=require('node:vm');
const assert=require('node:assert/strict');
if(process.argv.length!==3) throw Error('Run node binary/board_ui_check.js Chess-Lab.html');
const html=fs.readFileSync(process.argv[2],'utf8');
assert.doesNotMatch(html,/\/\* (RULES|PLAYER|BOOK) \*\/|<script src|\bfetch\(/);
const scripts=Array.from(html.matchAll(/<script>([\s\S]*?)<\/script>/g),m=>m[1]);
assert.equal(scripts.length,3);
const book=JSON.parse(scripts[2].match(/data=(\{.*\});/)[1]);
const elements=Object.create(null);
function node(id=''){
  const result={id,value:'',attributes:{},hidden:false,disabled:false,innerHTML:'',textContent:'',
    children:[],setAttribute(k,v){this.attributes[k]=v},
    appendChild(child){this.children.push(child);if(child.id)elements[child.id]=child},
    focus(){document.activeElement=this}};
  if(id) elements[id]=result;
  return result;
}
for(const m of html.split('<script>')[0].matchAll(/\bid="([^"]+)"/g)){
  assert.ok(!elements[m[1]],m[1]);
  node(m[1]);
}
function get(id){assert.ok(elements[id],id);return elements[id]}
const document={getElementById:get,createElement:()=>node()};
let seq=0;
const callbacks=new Map();
function tick(){
  assert.equal(callbacks.size,1);
  const [token,run]=callbacks.entries().next().value;
  callbacks.delete(token);
  run();
}
const runtime=vm.createContext({
  document,setTimeout(f){callbacks.set(++seq,f);return seq},clearTimeout(t){callbacks.delete(t)}
});
for(const [k,v] of Object.entries({side:'1',opponent:'practice',black:'practice',white:'watch'}))get(k).value=v;
for(const script of scripts) vm.runInContext(script,runtime);
const {BoardRules:R,BoardModel:M}=runtime;
const press=id=>{assert.ok(!get(id).disabled,id+' disabled');get(id).onclick()};
const change=(id,v)=>{get(id).value=String(v);get(id).onchange?.()};
const fen=()=>get('squares').attributes['data-fen'];
const tiles=get('squares').children;
const tile=name=>tiles.find(el=>el.attributes['data-square']===name);
const move=uci=>{tile(uci.slice(0,2)).onclick();tile(uci.slice(2,4)).onclick()};
const reps=history=>history.filter(k=>k===history.at(-1)).length;
const seek=k=>{get('seek').value=k;get('seek').oninput()};
const start=R.start();
assert.equal(tiles.length,64);
assert.equal(get('game').children.length,book.games.length);
assert.doesNotMatch(get('accuracy').textContent+get('points').textContent,/NaN|undefined/);
press('start');
assert.equal(fen(),R.fen(start));
assert.equal(tiles[0],tile('a8'));
press('flip');
assert.equal(tiles[0],tile('h1'));
press('flip');
press('auto');
tick();
assert.equal(Number(get('seek').value),1);
press('auto');
assert.equal(callbacks.size,0);
press('finish');
press('auto');
assert.equal(Number(get('seek').value),0);
press('actual');
assert.equal(callbacks.size,0);
for(let i=0;i<book.games.length;i++){
  const record=book.games[i];
  change('game',i);
  let p=start;
  const idx=new Set([0,Math.floor(record.moves.length/2),record.moves.length-1]);
  for(let k=0;k<record.moves.length;k++){
    const m=R.parse(p,record.moves[k]);
    const next=R.play(p,m);
    if(idx.has(k)){
      seek(k);
      assert.equal(fen(),R.fen(p));
      assert.equal(get('played').textContent,'?');
      for(const stage of ['watch','practice']){
        press(stage);
        const prediction=M.choose(book.model,p,stage,false);
        assert.equal(get('guess').textContent,R.san(p,prediction));
        press('forecast');
        assert.equal(fen(),R.fen(R.play(p,prediction)));
        press('forecast');
        assert.equal(fen(),R.fen(p));
      }
      press('actual');
      assert.equal(fen(),R.fen(next));
      assert.equal(get('played').textContent,R.san(p,m));
      const rank=1+M.rank(book.model,p,'practice').findIndex(x=>x.move===m);
      assert.ok(get('comparison').textContent.includes('ranked '+rank+' of '+R.legal(p).length));
      press('next');
      assert.equal(fen(),R.fen(next));
      press('prev');
      assert.equal(fen(),R.fen(p));
    }
    p=next;
  }
  press('finish');
  assert.equal(fen(),R.fen(p));
  assert.ok(get('next').disabled);
}
change('game',0);
seek(1);
const afterFirst=R.play(start,R.parse(start,book.games[0].moves[0]));
press('forecast');
press('take');
assert.equal(fen(),R.fen(afterFirst));
assert.equal(get('side').value,'-1');
press('begin');
assert.equal(callbacks.size,0);
move(R.uci(R.legal(afterFirst)[0]));
tick();
press('undo');
assert.equal(fen(),R.fen(afterFirst));
press('resign');
assert.match(get('notice').textContent,/White wins/);
press('reset');
change('side',-1);
change('opponent','watch');
get('search').checked=true;
press('begin');
tick();
const first=M.choose(book.model,start,'watch',true);
assert.equal(fen(),R.fen(R.play(start,first)));
assert.equal(get('undo').disabled,true);
press('reset');
change('side',1);
press('begin');
tile('e2').onclick();
assert.match(tile('e4').className,/step/);
tile('e5').onclick();
assert.equal(fen(),R.fen(start));
move('e2e4');
assert.equal(callbacks.size,1);
press('undo');
assert.equal(callbacks.size,0);
assert.equal(fen(),R.fen(start));
press('duel');
assert.match(html,/id="white"><option value="watch" selected>/);
assert.match(html,/id="black"><option value="watch">Imitation<\/option><option value="practice" selected>/);
assert.equal(get('search').checked,false);
press('begin');
press('pause');
assert.equal(callbacks.size,0);
press('step');
assert.equal(callbacks.size,0);
press('pause');
tick();
assert.equal(get('moveCount').textContent,'2 turns');
press('again');
let position=start;
const keys=[R.key(position)];
for(let i=0;i<800&&!R.status(position,reps(keys));i++){
  tick();
  const stage=position.turn===1?'watch':'practice';
  position=R.play(position,M.choose(book.model,position,stage,false));
  keys.push(R.key(position));
  assert.equal(fen(),R.fen(position));
}
const outcome=R.status(position,reps(keys));
assert.ok(outcome);
assert.equal(get('notice').textContent,(outcome.winner===1?'White wins':outcome.winner===-1?'Black wins':'Draw')+' · '+outcome.reason);
console.log('Default model match',get('notice').textContent,'after',keys.length-1,'plies.');
assert.equal(callbacks.size,0);
assert.equal(get('pause').disabled,true);

// Script the opponent for rare events. All decisions still pass through the referee.
const choose=M.choose;
function script(replies){
  press('reset');
  change('side',1);
  M.choose=(_,p)=>R.parse(p,replies.shift());
  press('begin');
}
press('play');
script(['h7h5','h5h4','h4h3','h3g2']);
for(const white of ['a2a4','a4a5','a5a6','a6b7']){move(white);tick()}
move('b7a8');
assert.equal(get('promote').hidden,false);
press('cancel');
assert.equal(get('promote').hidden,true);
tile('a8').onclick();
press('promo2');
assert.equal(R.fromFen(fen()).b[56],2);
script(['e7e5','d8h4']);
move('f2f3');tick();move('g2g4');tick();
assert.equal(callbacks.size,0);
assert.match(get('notice').textContent,/Black wins · checkmate/);
script(['g8f6','f6g8','g8f6','f6g8']);
for(const white of ['g1f3','f3g1','g1f3','f3g1']){move(white);tick()}
assert.match(get('notice').textContent,/threefold repetition/);
assert.equal(callbacks.size,0);
M.choose=choose;
console.log('Checked',book.games.length,'records, predictions, takeover, both colors, timers, promotion, mate, repetition and a full model match.');
