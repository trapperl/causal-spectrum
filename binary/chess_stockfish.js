// Play the self-taught player against Stockfish at a chosen strength.
// Stockfish is only an opponent. None of its moves or scores reach training.
//   node binary/chess_stockfish.js EXE WEIGHTS DEPTH STOCKFISH SETTING FIRST COUNT
// SETTING is skill:N (0 to 20), elo:N (Stockfish's own scale) or full.
'use strict';
const path=require('node:path'),fs=require('node:fs'),{spawn}=require('node:child_process'),readline=require('node:readline');
const R=require('./board_rules.js');
const [exe,weights,depth,sf,setting,first,count]=process.argv.slice(2);
const starts=JSON.parse(fs.readFileSync(path.resolve(__dirname,'../results/spectrum/echo/fresh.json'))).starts.selected;
function proc(cmd,args){ const c=spawn(cmd,args,{stdio:['pipe','pipe','inherit']}),q=[],w=[]; readline.createInterface({input:c.stdout}).on('line',l=>w.length?w.shift()(l):q.push(l));
  return {send:s=>c.stdin.write(s+'\n'),line:()=>q.length?Promise.resolve(q.shift()):new Promise(r=>w.push(r)),end:s=>c.stdin.end(s+'\n')}; }
async function until(p,start){ for(;;){ const l=await p.line(); if(l.startsWith(start)) return l; } }
(async()=>{
  const me=proc(path.resolve(exe),['serve',weights,depth]),fish=proc(sf,[]);
  fish.send('uci'); await until(fish,'uciok'); fish.send('setoption name Threads value 1'); fish.send('setoption name Hash value 16');
  const [kind,n]=setting.split(':');
  if(kind==='skill') fish.send('setoption name Skill Level value '+n);
  else if(kind==='elo'){ fish.send('setoption name UCI_LimitStrength value true'); fish.send('setoption name UCI_Elo value '+n); }
  else if(kind!=='full') throw Error('unknown setting');
  const t={setting,wins:0,draws:0,losses:0,endings:{},plies:0,replies:0,foreseen:0},games=[];
  for(let k=+first;k<+first+(+count);k++) for(const side of [1,-1]){
    const moves=[...starts[k].moves],reps=new Map(); let p=R.start(),end,expect=0;
    fish.send('ucinewgame'); fish.send('isready'); await until(fish,'readyok');
    for(let i=0;;i++){ const key=R.key(p),c=(reps.get(key)||0)+1; reps.set(key,c); const legal=R.legal(p); end=R.status(p,c,legal); if(end) break;
      let m; if(i<moves.length) m=moves[i];
      else{ if(p.turn===side){ me.send(moves.join(' ')); const a=(await me.line()).split(' ').map(Number); m=a[0]; expect=a[5]||0; }
        else{ fish.send('position startpos moves '+moves.map(R.uci).join(' ')); fish.send('go movetime 50'); const u=(await until(fish,'bestmove')).split(' ')[1]; m=legal.find(x=>R.uci(x)===u);
          if(expect){ t.replies++; if(m===expect) t.foreseen++; expect=0; } } // did it see this reply coming?
        if(!legal.includes(m)) throw Error('illegal move'); moves.push(m); }
      p=R.play(p,m); }
    const r=side*end.winner; t[r>0?'wins':r<0?'losses':'draws']++; t.endings[end.reason]=(t.endings[end.reason]||0)+1; t.plies+=moves.length; games.push({k,side,winner:end.winner,moves}); }
  me.end('Q'); fish.end('quit'); if(process.env.SAVE) fs.writeFileSync(process.env.SAVE,JSON.stringify(games)); console.log(JSON.stringify(t));
})();
