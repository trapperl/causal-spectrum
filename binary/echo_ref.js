// External referee, recording adapter and benchmark. No learned arithmetic here.
// Only score() opens Chess Lab files. Training exports observed examples only.
'use strict';
const assert=require('node:assert/strict'), fs=require('node:fs'), path=require('node:path');
const {spawn}=require('node:child_process'), {createHash}=require('node:crypto');
const R=require('./board_rules.js');
const original=path.resolve(__dirname,'../results/spectrum/board');
const digest=bytes=>createHash('sha256').update(bytes).digest('hex');
const hash=file=>digest(fs.readFileSync(file));
const read=(dir,name)=>JSON.parse(fs.readFileSync(path.join(dir,name+'.json')));
const write=(dir,name,obj)=>fs.writeFileSync(path.join(dir,name+'.json'),JSON.stringify(obj)+'\n');
const pinned={
  train:'1e0dc9e4501a171808109d4d2a2e8661cbdcb81fc6fe5cb938fa377c70dd7d89',
  dev:'d3c82b9e596ec953d1a77ca5e1cd0a538837b4d1599c72cde131f391306c0d66',
  test:'4d6d0e9e6a7ae72c6d82a482f36decb6c11c426eacb0b1568aad0ddce4ad3940'
};
function data(dir,split){
  assert.equal(hash(path.join(dir,split+'.json')),pinned[split]);
  return read(dir,split);
}

function exportTraining(dir,target,split='train'){
  const train=data(dir,split), fd=fs.openSync(target,'w');
  let n=0,offers=0;
  try{
    for(const game of train){
      let p=R.start(), ply=0, previous=0, lines='';
      for(const san of game.san.split(' ')){
        const moves=R.legal(p), m=R.parse(p,san), q=R.play(p,m);
        assert.ok(moves.includes(m));
        lines+=`${p.turn} ${ply} ${previous} ${m} ${p.b.join(' ')} ${q.b.join(' ')} ${moves.length} ${moves.join(' ')} ${san}\n`;
        p=q;previous=m;ply++;n++;offers+=moves.length;
      }
      fs.writeFileSync(fd,lines);
    }
  }finally{fs.closeSync(fd);}
  assert.equal(n,read(dir,'split')[split].plies);
  console.log({games:train.length,plies:n,offers,sha256:hash(target)});
}

// Synchronous, one response line per query. Node 24 on Linux. Small writes and
// at most a handful of responses in flight fit within the socket buffers.
function connect(exe,mode,out){
  const child=spawn(path.resolve(exe),[mode,out],{stdio:['pipe','pipe','inherit']});
  for(const pipe of [child.stdin,child.stdout]) pipe._handle.setBlocking(true);
  const input=child.stdin._handle.fd, output=child.stdout._handle.fd, buf=Buffer.alloc(8192);
  function send(lines){
    assert.equal(fs.writeSync(input,lines),lines.length);
  }
  function batch(lines){
    send(lines.join('\n')+'\n');
    let data='', count=0;
    while(count<lines.length){
      const n=fs.readSync(output,buf,0,buf.length);
      if(!n) throw Error('Unexpected end of model output');
      for(let k=0;k<n;k++) if(buf[k]===10) count++;
      data+=buf.toString('ascii',0,n);
    }
    assert.equal(count,lines.length);
    assert.equal(data.at(-1),'\n');
    return data.trimEnd().split('\n');
  }
  function close(done){
    child.on('close',(code,signal)=>{
      if(code!==0) throw Error('Model process failed '+(signal||code));
      done();
    });
    send('Q\n');
    child.stdin.end();
  }
  return {send,batch,close};
}

const input=(p,ply,previous,b=p.b)=>`${p.turn} ${ply} ${previous} ${b.join(' ')}`;
const options=moves=>`${moves.length} ${moves.join(' ')}`;

// Same claim rules and initial positions as board_play.play, with explicit
// move history provided to the learner and no baseline code used by self-play.
function game(prefix,choose){
  const moves=[], reps=new Map();
  let p=R.start();
  for(;;){
    const key=R.key(p), count=(reps.get(key)||0)+1;
    reps.set(key,count);
    const legal=R.legal(p), end=R.status(p,count,legal);
    if(end){
      assert.ok(moves.length>=prefix.length);
      return {...end,moves};
    }
    if(moves.length>10000) throw Error('Unexpected game length');
    const m=prefix[moves.length]??choose(p,legal,moves.length,moves.at(-1)||0);
    if(!legal.includes(m)) throw Error('Illegal action '+m+' in '+R.fen(p));
    moves.push(m);
    p=R.play(p,m);
  }
}

function self(exe,out){
  const watch=path.join(out,'watch.json'), watchHash=hash(watch);
  const io=connect(exe,'self',out);
  const games=[], endings={};
  let plies=0, white=0, black=0;
  function choose(p,legal,ply,previous){
    return Number(io.batch(['S '+input(p,ply,previous)+' '+options(legal)])[0]);
  }
  for(let k=0;k<2048;k++){
    const g=game([],choose);
    io.send('E '+g.winner+'\n');
    games.push(g);
    plies+=g.moves.length;
    endings[g.reason]=(endings[g.reason]||0)+1;
    if(g.winner>0) white++;
    if(g.winner<0) black++;
    if((k+1)%256===0) console.log('Finished self-play',k+1,plies);
  }
  io.close(()=>{
    assert.equal(hash(watch),watchHash);
    const summary={seed:779231,games:games.length,plies,endings,white,black,
                   watchHash,modelHash:hash(path.join(out,'model.json')),hash:digest(JSON.stringify(games))};
    write(out,'practice',{...summary,sample:games.slice(0,3),prefixes:games.map(g=>g.moves.slice(0,8))});
    console.log(summary);
  });
}
function parseRank(line,moves){
  const ranked=line.trim().split(/\s+/).map(Number);
  assert.equal(ranked.length,moves.length);
  const set=new Set(ranked);
  assert.ok(moves.every(m=>set.has(m)));
  return ranked;
}
function parseFrame(line){
  const fields=line.trim().split(/\s+/), san=fields.pop(), b=fields.map(Number);
  assert.equal(b.length,64);
  assert.ok(b.every(x=>Number.isInteger(x)&&x>=-6&&x<=6));
  return {b,san};
}
const blank=()=>({n:0,board:0,san:0,both:0});
const same=(a,b)=>a.every((x,i)=>x===b[i]);
function mark(row,q,san,pred){
  const frame=same(q.b,pred.b), word=san===pred.san;
  row.n++;
  if(frame) row.board++;
  if(word) row.san++;
  if(frame&&word) row.both++;
}
function kind(p,m){
  const i=m&63, j=(m>>6)&63;
  if(m>>12) return 'promotion';
  if(p.b[i]===6*p.turn&&Math.abs(i-j)===2) return 'castle';
  if(p.b[i]===p.turn&&j===p.ep) return 'enPassant';
  return p.b[j]?'capture':'quiet';
}

// Shuffle the preceding symbol across games at each ply, retaining color.
// If only one game reaches this depth use the same color in the next game.
function donors(games){
  const sequences=games.map(g=>{
    let p=R.start();
    return g.san.split(' ').map(s=>{
      const m=R.parse(p,s);
      p=R.play(p,m);
      return m;
    });
  });
  return sequences.map((a,i)=>a.map((_,ply)=>{
    if(!ply) return 0;
    for(let j=1;j<games.length;j++){
      const b=sequences[(i+j)%games.length];
      if(b.length>ply) return b[ply-1];
    }
    return sequences[(i+1)%games.length][(ply-1)&1];
  }));
}

function predict(io,games,expectedPlies=17127){
  const stages=['watch','practice','missing','shuffled','boardOnly','textOnly'];
  const byStage={}, perGame=[], shuffled=donors(games);
  const forecast={actual:blank(),alternate:blank(),byMove:{},alternateByMove:{},
                  blackout:Array.from({length:8},()=>({...blank(),stale:0}))};
  let seed=779231;
  for(const stage of stages){
    const groups=byStage[stage]={};
    for(const group of ['all','first8','later']) groups[group]={...blank(),raw:0,illegal:0,correct:0,top3:0};
  }
  for(const [index,g] of games.entries()){
    const tokens=g.san.split(' '), one={id:g.id,n:tokens.length};
    for(const stage of stages) one[stage]=0;
    let p=R.start(), previous=0, rolling, stale;
    for(const [ply,san] of tokens.entries()){
      const moves=R.pseudo(p), legal=R.legal(p), mask=new Set(legal);
      const x=input(p,ply,previous), list=' '+options(moves);
      const lines=io.batch([
        'W '+x+list,'P '+x+list,'W '+input(p,ply,0)+list,
        'W '+input(p,ply,shuffled[index][ply])+list,'B '+input(p,ply,0)+list,'T '+input(p,ply,previous,new Int8Array(64))+list
      ]);
      const ranks=lines.map(line=>parseRank(line,moves));
      const filtered=ranks.map(rank=>rank.filter(m=>mask.has(m)));
      const actual=R.parse(p,san), others=legal.filter(m=>m!==actual);
      seed=(Math.imul(seed,1664525)+1013904223)>>>0;
      const alt=others.length?others[seed%others.length]:0;

      // Request learned next frames and notation before scoring. Identical
      // proposals within a position need only one deterministic prediction.
      const candidates=[...new Set([actual,alt,...filtered.map(a=>a[0])].filter(Boolean))];
      const requests=candidates.map(m=>'F '+x+' '+m);
      const step=ply%8, complete=ply-step+8<=tokens.length;
      if(!step) rolling=stale=p.b;
      if(complete&&step) requests.push('F '+input(p,ply,previous,rolling)+' '+actual);
      const answers=io.batch(requests).map(parseFrame);
      const predictions=new Map(candidates.map((m,i)=>[m,answers[i]]));
      const q=R.play(p,actual);
      mark(forecast.actual,q,san,predictions.get(actual));
      mark(forecast.byMove[kind(p,actual)]??=blank(),q,san,predictions.get(actual));
      if(alt){
        const other=R.play(p,alt), text=R.san(p,alt), pred=predictions.get(alt);
        mark(forecast.alternate,other,text,pred);
        mark(forecast.alternateByMove[kind(p,alt)]??=blank(),other,text,pred);
      }
      if(complete){
        const row=forecast.blackout[step], pred=step?answers.at(-1):predictions.get(actual);
        mark(row,q,san,pred);
        if(same(stale,q.b)) row.stale++;
        rolling=pred.b;
      }
      for(const [k,stage] of stages.entries()){
        const raw=ranks[k][0], top=filtered[k][0], pred=predictions.get(top);
        if(top===actual) one[stage]++;
        for(const group of ['all',ply<8?'first8':'later']){
          const row=byStage[stage][group];
          if(raw===actual) row.raw++;
          if(!mask.has(raw)) row.illegal++;
          if(top===actual) row.correct++;
          if(filtered[k].slice(0,3).includes(actual)) row.top3++;
          mark(row,q,san,pred);
        }
      }
      previous=actual;
      p=q;
    }
    perGame.push(one);
  }
  assert.equal(byStage.watch.all.n,expectedPlies);
  return {byStage,perGame,forecast};
}

function score(exe,dir,out){
  const C=require('./board_score.js'), B=require('./board_play.js');
  const oldScores=read(original,'scores'), opponentModel=read(original,'model');
  const modelHash=hash(path.join(out,'model.json')), practice=read(out,'practice');
  assert.equal(hash(path.join(original,'model.json')),oldScores.modelHash);
  assert.equal(practice.games,2048);
  assert.equal(practice.modelHash,modelHash);
  assert.equal(hash(path.join(out,'watch.json')),practice.watchHash);
  const split=read(dir,'split');
  assert.deepEqual(split,oldScores.split);
  const selected=oldScores.starts.selected;
  assert.equal(selected.length,C.N);
  assert.equal(new Set(selected.map(s=>C.position(s.moves))).size,C.N);
  const seen=new Set(practice.prefixes.filter(a=>a.length===8).map(C.position));
  const selfOverlap=selected.filter(s=>seen.has(C.position(s.moves))).map(s=>s.id);
  console.log('Repeated openings in integer self-play',selfOverlap.length);

  const io=connect(exe,'score',out);
  const human=predict(io,data(dir,'test'));
  console.log('Human moves',human.byStage,human.forecast);
  const summaries={}, comparisons={}, primary={};
  for(const stage of ['watch','practice']){
    const games=[], full=[];
    const rows=summaries[stage]={};
    const command=stage==='watch'?'W':'P';
    for(const opponent of [...C.OPPONENTS,'practice']){
      const bot=B.player(opponentModel,opponent);
      const row=rows[opponent]={wins:0,draws:0,losses:0,points:0,plies:0,endings:{}};
      for(let k=0;k<=C.N;k++){
        const prefix=k===C.N?[]:selected[k].moves;
        for(const side of [1,-1]){
          const g=game(prefix,(p,legal,ply,last)=>{
            if(side!==p.turn) return bot(p,legal);
            const [line]=io.batch([command+' '+input(p,ply,last)+' '+options(legal)]);
            return parseRank(line,legal)[0];
          });
          if(k===C.N){
            full.push({opponent,k:0,side,...g});
            continue;
          }
          games.push({opponent,k,side,...g});
          const result=side*g.winner;
          row[result>0?'wins':result<0?'losses':'draws']++;
          row.points+=(1+result)/2;
          row.plies+=g.moves.length-prefix.length;
          row.endings[g.reason]=(row.endings[g.reason]||0)+1;
        }
      }
      console.log(stage,opponent,row);
    }
    rows.start=full.map(({moves,...g})=>({...g,plies:moves.length}));
    write(out,'games-'+stage,{arm:stage,modelHash,games,full});
    const old=read(original,'games-'+stage);
    assert.equal(old.modelHash,oldScores.modelHash);
    primary[stage]=games.filter(g=>C.OPPONENTS.includes(g.opponent));
    comparisons[stage]=C.paired(primary[stage],old.games,C.N);
    if(stage==='practice'){
      const direct=games.filter(g=>g.opponent==='practice');
      comparisons.direct=C.paired(direct,direct.map(g=>({...g,winner:0})),C.N);
    }
  }
  comparisons.primary=C.paired(primary.practice,primary.watch,C.N);
  const points=stage=>C.OPPONENTS.reduce((total,k)=>total+summaries[stage][k].points,0);
  const summary={trained:split.train.games,practice:practice.games,
    observations:human.byStage.watch.all.n,watchCorrect:human.byStage.watch.all.correct,
    practiceCorrect:human.byStage.practice.all.correct,scoredGames:C.N*4,
    watchPoints:points('watch'),practicePoints:points('practice')};
  io.close(()=>{
    assert.equal(hash(path.join(out,'model.json')),modelHash);
    assert.equal(hash(path.join(out,'watch.json')),practice.watchHash);
    write(out,'scores',{modelHash,opponentHash:oldScores.modelHash,split,summary,
                        starts:{selected,selfOverlap},...human,summaries,comparisons});
    console.log(summary);
  });
}

if(require.main===module){
  const [mode,...args]=process.argv.slice(2);
  if(mode==='export') exportTraining(...args);
  else if(mode==='self') self(...args);
  else if(mode==='score') score(...args);
  else throw Error('Use export DATA TRAIN.txt | self EXE OUT | score EXE DATA OUT');
}

module.exports={connect, input, options, game, parseRank, predict, data};
