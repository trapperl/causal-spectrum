// Paired selector comparison. This external referee can read Chess Lab's
// floating-point opponents. No files from those opponents enter fitting.
'use strict';
const fs=require('node:fs'), path=require('node:path'), assert=require('node:assert/strict');
const crypto=require('node:crypto');
const E=require('./echo_ref.js'), R=require('./board_rules.js'), C=require('./board_score.js'), B=require('./board_play.js');
const echo=path.resolve(__dirname,'../results/spectrum/echo'), baseline=path.join(echo,'../board');
const load=(dir,file)=>JSON.parse(fs.readFileSync(path.join(dir,file)));
const hash=file=>crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
const digest=rows=>crypto.createHash('sha256').update(JSON.stringify(rows)).digest('hex');
const modes={grouped:'P',local:'U',tree:'D',groupedWatch:'W'};

function human(io,games){
  const rows={}, perGame=[], changed={local:0,tree:0};
  for(const key in modes) rows[key]={n:0,raw:0,illegal:0,correct:0,top3:0};
  for(const {id,san} of games){
    const record={id,n:0};
    for(const key in modes) record[key]=0;
    let p=R.start(),last=0;
    for(const symbol of san.split(' ')){
      const all=R.pseudo(p), legal=new Set(R.legal(p));
      const query=' '+E.input(p,record.n,last)+' '+E.options(all);
      const answers=io.batch(Object.values(modes).map(op=>op+query));
      const m=R.parse(p,symbol);
      let index=0;
      const top={};
      for(const key in modes){
        const list=E.parseRank(answers[index++],all), row=rows[key], filtered=list.filter(a=>legal.has(a));
        row.n++;
        if(!legal.has(list[0])) row.illegal++;
        if(list[0]===m) row.raw++;
        if(filtered[0]===m) {row.correct++; record[key]++;}
        if(filtered.slice(0,3).includes(m)) row.top3++;
        top[key]=filtered[0];
      }
      for(const other in changed) if(top.grouped!==top[other]) changed[other]++;
      record.n++;
      p=R.play(p,m);
      last=m;
    }
    perGame.push(record);
  }
  return {rows,changed,perGame};
}
function matches(io,starts,model,mode){
  const games=[];
  for(const opponent of C.OPPONENTS){
    const bot=B.player(model,opponent);
    for(const [k,start] of starts.entries()) for(const side of [1,-1]){
      const game=E.game(start.moves,(p,moves,ply,previous)=>{
        if(side!==p.turn) return bot(p,moves);
        const cmd=mode+' '+E.input(p,ply,previous)+' '+E.options(moves);
        return E.parseRank(io.batch([cmd])[0],moves)[0];
      });
      games.push({opponent,k,side,...game});
    }
  }
  return games;
}
function summary(games){
  const wins=games.filter(g=>g.side===g.winner).length;
  const draws=games.filter(g=>!g.winner).length;
  return {wins,draws,losses:games.length-wins-draws,points:wins+draws/2};
}
function run(exe,dir,out,fresh){
  const io=E.connect(exe,'score',out);
  if(!fresh){
    const dev=E.data(dir,'dev');
    const {rows,changed}=human(io,dev);
    return io.close(()=>console.log({rows,changed}));
  }
  const choiceHash=hash(path.join(out,'choice.txt'));
  const echoHash=hash(path.join(echo,'model.json'));
  const opponentHash=hash(path.join(baseline,'model.json'));
  assert.equal(echoHash,'28c9c031d3ed63dd50813306ce693c3ecff6de8c1a732d35941b8268ff5cd76b');
  assert.equal(opponentHash,'b5107f2d06cb9e85b0354f731cc4cc5b81bd0ca6ec0bba9b706d113324d694d3');
  const comparison={choiceHash,echoHash,opponentHash};
  const opponents=load(baseline,'model.json');
  for(const suite of ['original','fresh']){
    const first=suite==='original';
    const before=load(echo,first?'scores.json':'fresh.json');
    const starts=before.starts.selected;
    if(!first) assert.equal(hash(fresh),before.freshHash);
    const held=first?E.data(dir,'test'):JSON.parse(fs.readFileSync(fresh));
    const forecasts=human(io,held);
    for(const [i,g] of forecasts.perGame.entries()){
      const old=before.perGame[i];
      assert.deepEqual([g.id,g.n,g.tree],[old.id,old.n,old.practice]);
    }
    for(const [name,n] of Object.entries(forecasts.rows.tree)) assert.equal(n,before.byStage.practice.all[name]);
    const results=first?load(echo,'games-practice.json'):load(echo,'fresh-games.json');
    const tree=first?results.games.filter(g=>C.OPPONENTS.includes(g.opponent)):results.spectrum;
    const arms={tree};
    for(const key of ['grouped','local']) arms[key]=matches(io,starts,opponents,modes[key]);
    const records={}, paired={};
    for(const [key,games] of Object.entries(arms)){
      assert.equal(games.length,512);
      // Order follows opponent, opening, then White and Black. Archive one
      // signed result per game and a digest including every action.
      const trace=games.map(({k,side,opponent,winner,reason,moves},i)=>{
        assert.equal(k,(i>>1)%128); assert.equal(side,(i&1)?-1:1);
        assert.equal(opponent,C.OPPONENTS[i>>8]);
        assert.deepEqual(moves.slice(0,8),starts[k].moves);
        return [k,side,opponent,winner,reason,moves];
      });
      const against={};
      for(const rival of C.OPPONENTS) against[rival]=summary(games.filter(g=>g.opponent===rival));
      records[key]={...summary(games),against,traceHash:digest(trace),outcomes:games.map(g=>g.side*g.winner)};
      if(key!=='grouped') paired[key]=C.paired(arms.grouped,games,128);
    }
    comparison[suite]={forecasts,records,paired};
    console.log(suite,forecasts.rows,forecasts.changed,Object.fromEntries(Object.keys(arms).map(k=>[k,summary(arms[k])])),paired.tree.p,paired.local.p);
  }
  io.close(()=>{
    assert.equal(hash(path.join(out,'choice.txt')),choiceHash);
    fs.writeFileSync(path.join(out,'choice-scores.json'),JSON.stringify(comparison)+'\n');
  });
}
if(require.main===module) run(...process.argv.slice(2));
