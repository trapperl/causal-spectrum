// Freeze the policy before reading held-out game records or selecting the match suite.
'use strict';
const fs=require('node:fs'), path=require('node:path'), crypto=require('node:crypto');
const R=require('./board_rules.js'), M=require('./board_model.js'), B=require('./board_play.js');
const read=(root,file)=>JSON.parse(fs.readFileSync(path.join(root,file+'.json')));
const write=(root,file,obj)=>fs.writeFileSync(path.join(root,file+'.json'),JSON.stringify(obj)+'\n');
const hash=file=>crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
const ARMS=['watch','practice','watch+search','practice+search'];
const OPPONENTS=['watch','greedy'], N=128;

function prefix(game){
  let p=R.start();
  return game.san.split(' ').slice(0,8).map(s=>{
    const m=R.parse(p,s);p=R.play(p,m);return m;
  });
}
function position(moves){
  return R.key(moves.reduce(R.play,R.start()));
}

function openings(training,dev,held,practice){
  const train=new Set(training.map(g=>position(prefix(g))));
  const blocked=new Set([...train,...dev.map(g=>position(prefix(g))),
    ...practice.prefixes.filter(a=>a.length===8).map(position)]);
  const fresh=[],seen=new Set();
  let repeated=0;
  for(const g of held){
    const moves=prefix(g), key=position(moves);
    if(train.has(key)) repeated++;
    if(!blocked.has(key) && !seen.has(key)) fresh.push({id:g.id,moves});
    seen.add(key);
  }
  if(fresh.length<N) throw Error('Not enough distinct new openings: '+fresh.length);
  return {repeated,distinct:seen.size,eligible:fresh.length,selected:fresh.slice(0,N)};
}

function blank(){
  return {n:0,raw:0,illegal:0,correct:0,board:0,top3:0};
}

function prediction(model,games){
  const stages=['frequency','watch','practice'];
  const groups=['all','first8','later'];
  const byStage=Object.fromEntries(stages.map(s=>[s,Object.fromEntries(groups.map(g=>[g,blank()]))]));
  const demos=[],perGame=[];
  for(const game of games){
    const moves=[];
    const correct={frequency:0,watch:0,practice:0};
    let p=R.start();
    for(const san of game.san.split(' ')){
      const actual=R.parse(p,san), next=R.play(p,actual), truth=R.fen(next);
      const candidates=R.pseudo(p), mask=new Set(R.legal(p));
      const band=moves.length<8?'first8':'later';
      const list=candidates.map(move=>{
        const q=R.play(p,move);
        const watch=M.score(model,p,move,q,'watch');
        return {move,frequency:model.freq[M.fold(p,move)]||0,watch,
                practice:watch+model.scale*p.turn*M.value(model.value,q)};
      });
      for(const stage of stages){
        list.sort((a,b)=>b[stage]-a[stage]||a.move-b.move);
        const raw=list[0].move, legal=list.filter(x=>mask.has(x.move));
        const top=legal[0].move, board=R.fen(R.play(p,top));
        correct[stage]+= +(top===actual);
        for(const group of ['all',band]){
          const row=byStage[stage][group];
          row.n++;row.raw+= +(raw===actual);row.illegal+= +(!mask.has(raw));
          row.correct+= +(top===actual);row.board+= +(board===truth);
          row.top3+= +legal.slice(0,3).some(v=>v.move===actual);
        }
      }
      moves.push(R.uci(actual));
      p=next;
    }
    perGame.push({id:game.id,n:moves.length,...correct});
    if(demos.length<12) {
      const {id,whiteElo,blackElo,result}=game;
      demos.push({id,whiteElo,blackElo,result,moves});
    }
  }
  return {byStage,perGame,demos};
}

function matches(model,arm,starts){
  const games=[],rows={};
  for(const opponent of OPPONENTS){
    const a=B.player(model,arm), b=B.player(model,opponent);
    const row=rows[opponent]={wins:0,draws:0,losses:0,points:0,plies:0,endings:{}};
    for(let k=0;k<starts.length;k++){
      for(const side of [1,-1]){
        const g=B.play(starts[k].moves,side>0?a:b,side>0?b:a);
        const result=side*g.winner;
        row[result>0?'wins':result<0?'losses':'draws']++;
        row.points+=(1+result)/2;
        row.plies+=g.moves.length-starts[k].moves.length;
        row.endings[g.reason]=(row.endings[g.reason]||0)+1;
        games.push({opponent,k,side,...g});
      }
    }
  }
  return {games,rows};
}

// Do not count the four games from the same opening as independent.
function paired(a,b,n){
  const diff=Array(n).fill(0);
  for(const [games,sign] of [[a,1],[b,-1]]){
    for(const g of games) diff[g.k]+=sign*(1+g.side*g.winner)/2;
  }
  const wins=diff.filter(v=>v>0).length,losses=diff.filter(v=>v<0).length,m=wins+losses;
  let term=1,sum=1;
  for(let j=1;j<=Math.min(wins,losses);j++){term*=(m+1-j)/j;sum+=term;}
  return {wins,losses,ties:n-m,p:Math.min(1,2*sum/2**m),diff};
}

function score(data,out){
  const split=read(data,'split');
  for(const file of ['train','dev','test']){
    if(hash(path.join(data,file+'.json'))!==split[file].sha256) throw Error('Split digest mismatch');
  }
  const model=read(out,'model'), practice=read(out,'practice');
  const modelHash=hash(path.join(out,'model.json'));
  const train=read(data,'train'),dev=read(data,'dev'),held=read(data,'test');
  const starts=openings(train,dev,held,practice);
  console.log('Fresh openings',starts.eligible,'train overlap',starts.repeated);
  const {byStage,perGame,demos}=prediction(model,held);
  write(out,'watch',{games:demos});
  console.log('Human games',byStage);
  const summaries={},ledgers={};
  for(const arm of ARMS){
    const clock=process.cpuUsage();
    const scored=matches(model,arm,starts.selected);
    const whole=matches(model,arm,[{moves:[]}]);
    summaries[arm]={...scored.rows,start:whole.games.map(({moves,...g})=>({...g,plies:moves.length}))};
    ledgers[arm]=scored.games;
    write(out,'games-'+arm.replace('+','-'),{modelHash,arm, ...scored,full:whole.games});
    console.log('Played',arm,scored.rows,process.cpuUsage(clock));
  }
  const points=k=>OPPONENTS.reduce((s,o)=>s+summaries[k][o].points,0);
  const summary={trained:train.length, practice:practice.games,
    observations:byStage.watch.all.n, watchCorrect:byStage.watch.all.correct,
    practiceCorrect:byStage.practice.all.correct, scoredGames:N*4,
    watchPoints:points('watch'), practicePoints:points('practice')};
  const comparisons={};
  for(const k of ['','+search']) comparisons[k?'searched':'primary']=
    paired(ledgers['practice'+k],ledgers['watch'+k],N);
  if(hash(path.join(out,'model.json'))!==modelHash || JSON.stringify(model)!==JSON.stringify(read(out,'model')))
    throw Error('Scoring mutated checkpoint');
  write(out,'scores',{modelHash,split,summary,starts,byStage,perGame,summaries,comparisons});
  console.log(summary,comparisons, process.cpuUsage(),process.resourceUsage().maxRSS);
}
if(require.main===module) score(...process.argv.slice(2));
module.exports={prefix,position,openings,prediction,matches,paired,ARMS,OPPONENTS,N};
