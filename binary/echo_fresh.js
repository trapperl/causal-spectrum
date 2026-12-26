// Independent confirmation after the original comparison. Both practiced
// checkpoints stay fixed. Exclude every earlier depth-eight position.
'use strict';
const E=require('./echo_ref.js'), C=require('./board_score.js'), B=require('./board_play.js');
const path=require('node:path'), fs=require('node:fs'), crypto=require('node:crypto');
const assert=require('node:assert/strict');
const old=path.resolve(__dirname,'../results/spectrum/board');
const read=file=>JSON.parse(fs.readFileSync(file));
const hash=file=>crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
const write=(dir,name,data)=>fs.writeFileSync(path.join(dir,name+'.json'),JSON.stringify(data)+'\n');

function reserve(dir,out,held){
  const seen=new Set(['train','dev','test'].flatMap(k=>E.data(dir,k).map(g=>C.position(C.prefix(g)))));
  for(const d of [out,old]){
    for(const p of read(path.join(d,'practice.json')).prefixes)
      if(p.length===8) seen.add(C.position(p));
  }
  const distinct=[];
  for(const g of held){
    const moves=C.prefix(g), key=C.position(moves);
    if(!seen.has(key)) distinct.push({id:g.id,moves});
    seen.add(key);
  }
  assert.ok(distinct.length>=128);
  return {eligible:distinct.length,selected:distinct.slice(0,128)};
}
function summarize(games){
  const wins=games.filter(g=>g.side===g.winner).length;
  const draws=games.filter(g=>!g.winner).length;
  return {wins,draws,losses:games.length-wins-draws,points:wins+draws/2};
}
function run(exe,dir,file,out){
  const freshHash=hash(file), modelHash=hash(path.join(out,'model.json'));
  const opponentHash=hash(path.join(old,'model.json'));
  assert.equal(freshHash,'6f021ed76649c43d367ee7e92dc455a21c223f6d793a83058207e027a7947544');
  assert.equal(modelHash,'28c9c031d3ed63dd50813306ce693c3ecff6de8c1a732d35941b8268ff5cd76b');
  assert.equal(opponentHash,'b5107f2d06cb9e85b0354f731cc4cc5b81bd0ca6ec0bba9b706d113324d694d3');
  const held=read(file),starts=reserve(dir,out,held),prior=read(path.join(old,'model.json'));
  const io=E.connect(exe,'score',out);
  const human=E.predict(io,held,17826);
  const reference=C.prediction(prior,held);
  for(const [k,g] of human.perGame.entries()){
    const x=reference.perGame[k];
    assert.equal(g.id,x.id);
    g.previous=x.practice;
  }
  human.byStage.previous=reference.byStage.practice;
  const original=C.matches(prior,'practice',starts.selected).games;
  const spectrum=[],direct=[];
  for(const opponent of ['watch','greedy','practice']){
    const bot=B.player(prior,opponent);
    for(const [k,start] of starts.selected.entries()) for(const side of [1,-1]){
      const g=E.game(start.moves,(p,legal,ply,last)=>{
        if(side!==p.turn) return bot(p,legal);
        const [line]=io.batch(['P '+E.input(p,ply,last)+' '+E.options(legal)]);
        return E.parseRank(line,legal)[0];
      });
      (opponent==='practice'?direct:spectrum).push({opponent,k,side,...g});
    }
  }
  io.close(()=>{
    const summary={spectrum:summarize(spectrum),original:summarize(original),direct:summarize(direct)};
    const paired=C.paired(spectrum,original,128);
    const headToHead=C.paired(direct,direct.map(g=>({...g,winner:0})),128);
    const headers={modelHash,opponentHash,freshHash};
    write(out,'fresh-games',{...headers,original,spectrum,direct});
    write(out,'fresh',{...headers,summary,paired,headToHead,starts,...human});
    console.log(summary,paired.p,headToHead.p,human.byStage.practice.all,human.byStage.previous.all);
  });
}
if(require.main===module) run(...process.argv.slice(2));
