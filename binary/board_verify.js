// Replay the complete ledgers, verify the reported scores and export PGN.
'use strict';
const assert=require('node:assert/strict'), fs=require('node:fs'), path=require('node:path');
const R=require('./board_rules.js'), C=require('./board_score.js');
const names={watch:'Imitation',practice:'After self-play',greedy:'Capture opponent',
             'watch+search':'Imitation with search','practice+search':'After self-play with search'};

function replay(g,arm,round,exportGame){
  const counts=new Map(), text=[];
  let p=R.start(), result;
  for(let i=0;i<=g.moves.length;i++){
    const key=R.key(p), reps=1+(counts.get(key)||0);
    counts.set(key,reps);
    const moves=R.legal(p);
    result=R.status(p,reps,moves);
    if(i===g.moves.length) break;
    const m=g.moves[i];
    assert.equal(result,null);
    assert.ok(moves.includes(m));
    if(exportGame){
      if(p.turn===1) text.push(p.full+'.');
      text.push(R.san(p,m));
    }
    p=R.play(p,m);
  }
  assert.deepEqual(result,{winner:g.winner,reason:g.reason});
  if(!exportGame) return;
  const outcome=g.winner===1?'1-0':g.winner===-1?'0-1':'1/2-1/2';
  const tags={Event:'Causal Spectrum Chess Lab',Site:'Local CPU',Date:'????.??.??',Round:round,
    White:names[g.side===1?arm:g.opponent],Black:names[g.side===1?g.opponent:arm],Result:outcome};
  let line='';
  for(const word of [...text,outcome]){
    const tail=line.split('\n').at(-1).length;
    line+=(tail===0?'':tail+1+word.length>79?'\n':' ')+word;
  }
  return Object.entries(tags).map(([k,v])=>'['+k+' "'+v+'"]').join('\n')+'\n\n'+line;
}

function verify(out,exportPath,all){
  const read=name=>JSON.parse(fs.readFileSync(path.join(out,name+'.json')));
  const scores=read('scores'), ledgers={}, pgn=[];
  const digest=require('node:crypto').createHash('sha256').update(fs.readFileSync(path.join(out,'model.json'))).digest('hex');
  assert.equal(scores.modelHash,digest);
  const starts=scores.starts.selected;
  assert.equal(starts.length,C.N);
  assert.equal(new Set(starts.map(s=>C.position(s.moves))).size,C.N);
  let checked=0;
  for(const arm of C.ARMS){
    const ledger=read('games-'+arm.replace('+','-'));
    const {games,full}=ledger;
    assert.equal(ledger.modelHash,digest);
    assert.equal(ledger.arm,arm);
    assert.equal(games.length,C.N*4);
    assert.equal(full.length,4);
    ledgers[arm]=games;
    const seen=new Set();
    for(const group of [games,full]){
      const paired=group===games;
      for(const g of group){
        assert.ok(g.side===1||g.side===-1);
        assert.ok(C.OPPONENTS.includes(g.opponent));
        const key=[paired,g.opponent,g.side,g.k].join('/');
        assert.ok(!seen.has(key));seen.add(key);
        if(paired) assert.deepEqual(g.moves.slice(0,8),starts[g.k].moves);
        const record=replay(g,arm,pgn.length+1,!!exportPath&&(all||!paired));
        if(record) pgn.push(record);
        checked++;
      }
    }
    for(const who of C.OPPONENTS){
      const group=games.filter(g=>g.opponent===who);
      const wins=group.filter(g=>g.winner===g.side).length;
      const draws=group.filter(g=>!g.winner).length;
      const losses=group.length-wins-draws;
      const {points,...rest}=scores.summaries[arm][who];
      assert.deepEqual([rest.wins,rest.draws,rest.losses,points],[wins,draws,losses,wins+draws/2]);
    }
  }
  for(const tail of ['','+search']){
    const result=C.paired(ledgers['practice'+tail],ledgers['watch'+tail],C.N);
    assert.deepEqual(result,scores.comparisons[tail?'searched':'primary']);
  }
  if(exportPath) fs.writeFileSync(exportPath,pgn.join('\n\n')+'\n');
  console.log('Replayed',checked,'completed games. Verified paired results. Exported',pgn.length);
}

if(require.main===module) verify(process.argv[2],process.argv[3],process.argv[4]==='--all');
module.exports={verify,replay};
