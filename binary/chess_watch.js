// Record games against Stockfish with the player's own thoughts at each move.
//   node binary/chess_watch.js EXE WEIGHTS DEPTH STOCKFISH SKILL SIDE OUT
'use strict';
const path=require('node:path'),fs=require('node:fs'),{spawn}=require('node:child_process'),readline=require('node:readline');
const R=require('./board_rules.js');
const [exe,weights,depth,sf,skill,side0,out]=process.argv.slice(2),side=+side0;
function proc(cmd,args){ const c=spawn(cmd,args,{stdio:['pipe','pipe','inherit']}),q=[],w=[]; readline.createInterface({input:c.stdout}).on('line',l=>w.length?w.shift()(l):q.push(l));
  return {send:s=>c.stdin.write(s+'\n'),line:()=>q.length?Promise.resolve(q.shift()):new Promise(r=>w.push(r)),end:s=>c.stdin.end(s+'\n')}; }
async function until(p,start){ for(;;){ const l=await p.line(); if(l.startsWith(start)) return l; } }
// piece, taken piece, from, to, promotion, check (2 = mate), as in training
function about(p,m){ const i=m&63,j=(m>>6)&63,t=Math.abs(p.b[i]),q=R.play(p,m); let x=Math.abs(p.b[j]); if(t===1&&j===p.ep) x=1;
  return [t,x,i,j,m>>12,R.inCheck(q)?(R.legal(q).length?1:2):0]; }
(async()=>{
  const me=proc(path.resolve(exe),['serve',weights,depth]),fish=proc(sf,[]);
  fish.send('uci'); await until(fish,'uciok'); fish.send('setoption name Threads value 1'); fish.send('setoption name Skill Level value '+skill);
  const moves=[],plies=[],reps=new Map(); let p=R.start(),end;
  for(;;){ const key=R.key(p),c=(reps.get(key)||0)+1; reps.set(key,c); const legal=R.legal(p); end=R.status(p,c,legal); if(end) break;
    let m,note=null;
    if(p.turn===side){ me.send(moves.join(' ')); const a=(await me.line()).split(' ').map(Number); m=a[0];
      const line=[]; let q=p; for(const k of a.slice(4,7)){ line.push(about(q,k)); q=R.play(q,k); }
      note={score:a[1],other_score:a[3],other:a[2]?about(p,a[2]):null,line}; }
    else{ fish.send('position startpos moves '+moves.map(R.uci).join(' ')); fish.send('go movetime 50'); const u=(await until(fish,'bestmove')).split(' ')[1]; m=legal.find(x=>R.uci(x)===u); }
    const san=R.san(p,m); moves.push(m); p=R.play(p,m); plies.push({san,from:m&63,to:(m>>6)&63,board:[...p.b],note}); }
  me.end('Q'); fish.end('quit');
  fs.writeFileSync(out,JSON.stringify({side,skill:+skill,winner:end.winner,reason:end.reason,plies}));
  console.log('side',side,'skill',skill,'winner',end.winner,end.reason,plies.length);
})();
