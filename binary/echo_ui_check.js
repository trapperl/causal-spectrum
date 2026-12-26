// Exercise the offline controls and actual embedded inference code in Node.
'use strict';
const fs=require('node:fs');
const vm=require('node:vm');
const assert=require('node:assert/strict');
if(process.argv.length!==3) throw Error('Run node binary/echo_ui_check.js Spectrum-Chess.html');
const html=fs.readFileSync(process.argv[2],'utf8');
assert.doesNotMatch(html,/\/\* (RULES|PLAYER|BOOK) \*\/|<script src|\bfetch\(/);
const scripts=Array.from(html.matchAll(/<script>([\s\S]*?)<\/script>/g),m=>m[1]);
assert.equal(scripts.length,3);
const book=JSON.parse(scripts[2].match(/data=(\{.*\});/)[1]);
assert.equal(typeof book.model,'string');
const elements=Object.create(null);
function node(id=''){
  const result={id,value:'',attributes:{},hidden:false,disabled:false,innerHTML:'',textContent:'',
    children:[],style:{},scrollIntoView(){},replaceChildren(){this.children=[]},setAttribute(k,v){this.attributes[k]=v},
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
const {BoardRules:R,Echo:M}=runtime;
const press=id=>{assert.ok(!get(id).disabled,id+' disabled');get(id).onclick()};
const change=(id,v)=>{get(id).value=String(v);get(id).onchange?.()};
const fen=()=>get('squares').attributes['data-fen'];
const squares=()=>get('squares').attributes['data-board'];
const tiles=get('squares').children;
const tile=name=>tiles.find(el=>el.attributes['data-square']===name);
const move=uci=>{tile(uci.slice(0,2)).onclick();tile(uci.slice(2,4)).onclick()};
const reps=history=>history.filter(k=>k===history.at(-1)).length;
const seek=k=>{get('seek').value=k;get('seek').oninput()};
const start=R.start();
assert.equal(tiles.length,64);
assert.equal(get('game').children.length,book.games.length);
for(const label of ['echo','previous']){
  assert.match(get(label+'Accuracy').textContent,/^\d+\.\d% → \d+\.\d%$/);
  assert.match(get(label+'Points').textContent,/^\d+½? → \d+½?$/);
}
assert.equal(get('test').hidden,true);
assert.equal(get('played').textContent,'?');
assert.equal(get('elapsed').textContent,'');
press('actual');
assert.equal(get('played').textContent,'O-O');
if(book.games[0].timing[9]){
  assert.equal(get('timing').hidden,false);
  assert.match(get('elapsed').textContent,/^(Yes|No)/);
}
assert.equal(get('test').hidden,false);
press('given');
assert.equal(fen(),'');
press('start');
assert.equal(fen(),R.fen(start));
assert.equal(get('timing').hidden,true);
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
for(const [index,id] of ['asWhite','asBlack'].entries()){
  press(id);
  assert.equal(get('seek').value,0);
  assert.equal(get('practice').attributes['aria-pressed'],'true');
  assert.equal(book.games[get('game').value].side,index===0?1:-1);
  assert.equal(get('source').textContent,'Recorded');
  assert.ok(get('timing').hidden);
}
for(let i=0;i<book.games.length;i++){
  const record=book.games[i];
  change('game',i);
  let p=start;
  const history=[];
  const idx=new Set([0,record.moves.length>>1,record.moves.length-1]);
  for(let k=0;k<record.moves.length;k++){
    const m=R.parse(p,record.moves[k]);
    const next=R.play(p,m);
    if(record.side===p.turn) assert.equal(M.choose(book.model,p,'practice',R.legal(p),history),m);
    if(idx.has(k)){
      seek(k);
      assert.equal(fen(),R.fen(p));
      const timing=record.timing?.[k];
      assert.equal(get('timing').hidden,!timing);
      if(timing){
        assert.equal(get('elapsed').textContent,'');
        for(const [index,id] of ['clock','joint'].entries()){
          const display=get(id+'Rate').textContent;
          assert.equal(get(id+'Bar').style.width,display);
          const scaled=BigInt(display.replace(/[.%]/g,''))*65536n-1000n*BigInt(timing[index]);
          assert.ok(-32768n<=scaled&&scaled<=32768n);
        }
      }
      assert.equal(get('played').textContent,'?');
      let forecast,rank;
      for(const stage of ['watch','practice']){
        press(stage);
        const moves=R.legal(p), list=M.rank(book.model,p,stage,moves,history);
        rank=1+list.findIndex(x=>x.move===m);
        forecast=list[rank-1];
        assert.equal(get('branch').children.length,moves.length);
        assert.equal(get('guess').textContent,list[0].san||'—');
        assert.equal(get('played').textContent,'?');
        assert.ok(get('test').hidden);
        press('forecast');
        assert.equal(fen(),'');
        assert.equal(squares(),list[0].board.join(','));
        change('branch',list.length-1);
        assert.equal(get('played').textContent,'?');
        assert.equal(get('guess').textContent,list.at(-1).san||'—');
        assert.equal(squares(),list.at(-1).board.join(','));
        press('forecast');
        assert.equal(fen(),R.fen(p));
      }
      press('actual');
      if(timing) assert.ok(get('elapsed').textContent.startsWith(timing[2]?'Yes':'No'));
      assert.equal(fen(),R.fen(next));
      assert.equal(get('played').textContent,R.san(p,m));
      assert.ok(get('comparison').textContent.includes('ranked '+rank+' of '+R.legal(p).length));
      const matches=forecast.board.filter((x,i)=>next.b[i]===x).length;
      assert.ok(get('match').textContent.startsWith(matches+'/64 squares'));
      assert.equal(get('match').textContent.endsWith(' matches'),forecast.san===R.san(p,m));
      press('given');
      assert.equal(squares(),forecast.board.join(','));
      assert.equal(tiles.filter(el=>el.className.includes('disagree')).length,64-matches);
      press('next');
      assert.equal(fen(),R.fen(next));
      press('prev');
      assert.equal(fen(),R.fen(p));
    }
    p=next; history.push(m);
  }
  press('finish');
  assert.equal(fen(),R.fen(p));
  assert.ok(get('next').disabled);
}
// Force a wrong forecast and prove the UI never repairs it with the referee.
const rank=M.rank;
M.rank=(model,p,stage,moves,history)=>{
  const list=rank(model,p,stage,moves,history);
  return list.map(item=>({...item,board:new Int8Array(64),san:'wrong'}));
};
change('game',0);
const play=R.play;
R.play=()=>{throw Error('Forecast preview unexpectedly consulted the referee')};
press('forecast');
assert.equal(squares(),new Int8Array(64).join(','));
assert.equal(get('guess').textContent,'wrong');
press('actual');
assert.equal(get('match').textContent,'32/64 squares · wrong differs');
assert.equal(tiles.filter(el=>el.className.includes('disagree')).length,32);
press('given');
assert.equal(squares(),new Int8Array(64).join(','));
M.rank=rank;
R.play=play;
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
press('begin');
tick();
const first=M.choose(book.model,start,'watch',R.legal(start),[]);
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
assert.match(html,/id="black"><option value="watch">Before self-play<\/option><option value="practice" selected>/);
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
const keys=[R.key(position)], record=[];
for(let i=0;i<800&&!R.status(position,reps(keys));i++){
  tick();
  const stage=position.turn===1?'watch':'practice';
  const m=M.choose(book.model,position,stage,R.legal(position),record);
  position=R.play(position,m);
  record.push(m);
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
console.log('Checked',book.games.length,'records, alternative forecasts, rejection of a false forecast, takeover, both colors, timers, promotion, mate, repetition and a full model match.');
