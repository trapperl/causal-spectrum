// Offline verification. The referee and Chess Lab run only in this process.
'use strict';
const fs=require('node:fs'), path=require('node:path'), os=require('node:os');
const assert=require('node:assert/strict'), {spawnSync}=require('node:child_process');
const {createHash}=require('node:crypto');
const R=require('./board_rules.js'), C=require('./board_score.js'), B=require('./board_play.js');
const old=path.resolve(__dirname,'../results/spectrum/board');
const read=(root,name)=>JSON.parse(fs.readFileSync(path.join(root,name+'.json')));
const sha=(root,name)=>createHash('sha256').update(fs.readFileSync(path.join(root,name+'.json'))).digest('hex');
const stages=['watch','practice'];
const query=(stage,p,ply,previous,moves)=>
  [stage==='watch'?'W':'P',p.turn,ply,previous,...p.b,moves.length,...moves].join(' ');

function native(exe,dir,lines){
  const child=spawnSync(exe,['score',dir],{input:lines.join('\n')+'\nQ\n',encoding:'utf8',maxBuffer:64<<20});
  if(child.error) throw child.error;
  assert.equal(child.status,0,child.stderr);
  const out=child.stdout.trim().split('\n').map(x=>x.trim());
  assert.equal(out.length,lines.length);
  return out;
}

function parity(exe,dir){
  require('./echo_model.js');
  const E=globalThis.Echo, model=fs.readFileSync(path.join(dir,'model.json'),'utf8');
  const requests=[],expected=[],watch=[],before=[];
  let positions=0,children=0;
  function examine(p,h){
    const moves=R.legal(p);
    if(!moves.length) return;
    const previous=h.at(-1)||0, input=JSON.stringify([p,h,moves]);
    positions++;
    const boards=new Map();
    for(const stage of stages){
      const ordered=E.rank(model,p,stage,moves,h);
      assert.deepEqual(ordered.map(x=>x.move).sort(),moves.slice().sort());
      assert.equal(JSON.stringify([p,h,moves]),input);
      const row=query(stage,p,h.length,previous,moves), ranking=ordered.map(x=>x.move).join(' ');
      requests.push(row); expected.push(ranking);
      if(stage==='watch'){watch.push(row); before.push(ranking);}
      for(const item of ordered){
        assert.equal(typeof item.score,'bigint');
        assert.equal(item.board.length,64);
        assert.equal(typeof item.san,'string');
        const frame=item.board.join(' ')+' '+item.san;
        if(stage==='watch') boards.set(item.move,frame);
        else assert.equal(frame,boards.get(item.move));
      }
    }
    for(const m of moves){
      requests.push(['F',p.turn,h.length,previous,...p.b,m].join(' '));
      expected.push(boards.get(m)); children++;
    }
  }
  for(const game of read(old,'watch').games){
    const h=[];
    let p=R.start();
    for(const uci of game.moves){
      examine(p,h);
      const m=R.parse(p,uci);
      p=R.play(p,m);h.push(m);
    }
  }
  // Exercise rare legal candidates on both sides, including underpromotions.
  for(const fen of [
    'r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1', 'r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1',
    '4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1', '4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 1',
    '1r2k3/P7/8/8/8/8/7p/4K1R1 w - - 0 1', '1r2k3/P7/8/8/8/8/7p/4K1R1 b - - 0 1'
  ]) examine(R.fromFen(fen),[]);
  const out=native(exe,dir,requests);
  for(const [i,request] of requests.entries()){
    const values=out[i].split(/\s+/);
    if(request.startsWith('F ')) assert.equal(values.length,65);
    assert.equal(values.join(' '),expected[i],request);
  }
  const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'echo-restore-'));
  try {
    fs.copyFileSync(path.join(dir,'watch.json'),path.join(tmp,'model.json'));
    const restored=native(exe,tmp,watch);
    for(const [i,line] of restored.entries()) assert.equal(line.replace(/\s+/g,' '),before[i],watch[i]);
  } finally { fs.rmSync(tmp,{recursive:true}); }
  console.log('Verified both rankings at',positions,'positions,',children,'candidate forecasts and watch restoration.');
}

function replay(exe,dir){
  const scores=read(dir,'scores'), frozen=read(old,'scores'), model=read(old,'model');
  assert.equal(sha(old,'model'),frozen.modelHash);
  assert.equal(sha(dir,'model'),scores.modelHash);
  const practice=read(dir,'practice');
  assert.equal(practice.modelHash,scores.modelHash);
  assert.equal(practice.watchHash,sha(dir,'watch'));
  assert.equal(practice.games,2048);
  assert.equal(practice.prefixes.length,practice.games);
  const starts=scores.starts.selected;
  assert.deepEqual(starts,frozen.starts.selected);
  assert.equal(new Set(starts.map(s=>C.position(s.moves))).size,C.N);
  const opponents=['watch','greedy','practice'], primary={};
  let checked=0,decisions=0;
  for(const stage of stages){
    const ledger=read(dir,'games-'+stage);
    assert.equal(ledger.arm,stage);
    assert.equal(ledger.modelHash,scores.modelHash);
    assert.equal(ledger.games.length,C.N*2*opponents.length);
    assert.equal(ledger.full.length,2*opponents.length);
    const seen=new Set(),requests=[],decided=[];
    for(const group of [ledger.games,ledger.full]) for(const g of group){
      const paired=group===ledger.games;
      const opening=paired?starts[g.k].moves:[];
      assert.ok(g.side===1 || g.side===-1);
      assert.ok(opponents.includes(g.opponent));
      const key=[g.opponent,g.side,paired?g.k:'start'].join('/');
      assert.ok(!seen.has(key));seen.add(key);
      const bot=B.player(model,g.opponent);
      const pick=(p,moves)=>{
        const ply=2*(p.full-1)+(p.turn<0);
        requests.push(query(stage,p,ply,g.moves[ply-1]||0,moves));
        decided.push(g.moves[ply]);
        return g.moves[ply];
      };
      const actual=B.play(opening,g.side===1?pick:bot,g.side===1?bot:pick);
      assert.deepEqual(actual,{moves:g.moves,reason:g.reason,winner:g.winner},key);
      checked++;
    }
    const rankings=native(exe,dir,requests);
    for(const [i,line] of rankings.entries()) assert.equal(parseInt(line,10),decided[i],requests[i]);
    decisions+=rankings.length;
    let primaryPoints=0;
    for(const opponent of opponents){
      const games=ledger.games.filter(g=>g.opponent===opponent), summary=scores.summaries[stage][opponent];
      assert.equal(games.length,2*C.N);
      const wins=games.filter(g=>g.side===g.winner).length,draws=games.filter(g=>!g.winner).length;
      const points=wins+draws/2;
      assert.deepEqual([summary.wins,summary.draws,summary.losses,summary.points],
                       [wins,draws,games.length-wins-draws,points]);
      if(opponent!=='practice') primaryPoints+=points;
    }
    assert.equal(scores.summary[stage+'Points'],primaryPoints);
    if(stage==='practice'){
      const direct=ledger.games.filter(g=>g.opponent==='practice');
      const tied=direct.map(g=>({...g,winner:0}));
      assert.deepEqual(scores.comparisons.direct,C.paired(direct,tied,C.N));
    }
    primary[stage]=ledger.games.filter(g=>g.opponent!=='practice');
    assert.deepEqual(scores.comparisons[stage],C.paired(primary[stage],read(old,'games-'+stage).games,C.N));
  }
  assert.deepEqual(scores.comparisons.primary,C.paired(primary.practice,primary.watch,C.N));
  console.log('Replayed',checked,'games with frozen opponents, verified',decisions,'decisions and paired scores.');
}

function confirm(exe,dir){
  const scores=read(dir,'fresh'),ledger=read(dir,'fresh-games'),model=read(old,'model');
  assert.equal(scores.modelHash,sha(dir,'model'));
  assert.equal(scores.opponentHash,sha(old,'model'));
  for(const key of ['modelHash','opponentHash','freshHash']) assert.equal(scores[key],ledger[key]);
  const starts=scores.starts.selected;
  assert.equal(starts.length,128);
  const blocked=new Set(read(dir,'scores').starts.selected.map(x=>C.position(x.moves)));
  const queries=[],answers=[];
  for(const start of starts){
    const key=C.position(start.moves);
    assert.ok(!blocked.has(key));blocked.add(key);
  }
  assert.deepEqual(C.matches(model,'practice',starts).games,ledger.original);
  for(const key of ['spectrum','direct','original']){
    const games=ledger[key], seen=new Set();
    assert.equal(games.length,key==='direct'?256:512);
    for(const g of games){
      const tag=[g.k,g.side,g.opponent].join('/');
      assert.ok(!seen.has(tag));seen.add(tag);
      assert.ok([1,-1].includes(g.side));
      assert.ok((key==='direct'?['practice']:C.OPPONENTS).includes(g.opponent));
      if(key==='original') continue;
      const bot=B.player(model,g.opponent);
      const pick=(p,moves)=>{
        const ply=2*(p.full-1)+(p.turn<0);
        queries.push(query('practice',p,ply,g.moves[ply-1],moves));
        answers.push(g.moves[ply]);
        return g.moves[ply];
      };
      const replay=B.play(starts[g.k].moves,g.side===1?pick:bot,g.side===1?bot:pick);
      assert.deepEqual(replay,{moves:g.moves,winner:g.winner,reason:g.reason});
    }
    const wins=games.filter(g=>g.winner===g.side).length,draws=games.filter(g=>!g.winner).length;
    assert.deepEqual(scores.summary[key],{wins,draws,losses:games.length-wins-draws,points:wins+draws/2});
  }
  for(const [i,line] of native(exe,dir,queries).entries()) assert.equal(parseInt(line,10),answers[i]);
  assert.deepEqual(C.paired(ledger.spectrum,ledger.original,128),scores.paired);
  assert.deepEqual(C.paired(ledger.direct,ledger.direct.map(g=>({...g,winner:0})),128),scores.headToHead);
  console.log('Confirmed 1,280 new games and',queries.length,'practiced model decisions.');
}

if(require.main===module){
  const [exe,dir,mode]=process.argv.slice(2);
  parity(exe,dir);
  if(mode!=='--model-only'){
    replay(exe,dir);
    if(fs.existsSync(path.join(dir,'fresh.json'))) confirm(exe,dir);
  }
}
