// Play the self-taught player against the published frozen players.
// Same 128 openings, both colors and referee as results/spectrum/echo/fresh.json.
//   node binary/chess_match.js PRACTICE_EXE WEIGHTS DEPTH OPPONENT [ECHO_EXE]
'use strict';
const path=require('node:path'),fs=require('node:fs'),{execFileSync,spawn}=require('node:child_process');
const E=require('./echo_ref.js'),B=require('./board_play.js');
const at=p=>path.resolve(__dirname,'..',p);
const [exe,weights,depth,opponent,echoExe]=process.argv.slice(2);
const starts=JSON.parse(fs.readFileSync(at('results/spectrum/echo/fresh.json'))).starts.selected;
const prior=JSON.parse(fs.readFileSync(at('results/spectrum/board/model.json')));

function mind(){ // one request, one line back
  const c=spawn(path.resolve(exe),['serve',weights,depth],{stdio:['pipe','pipe','inherit']});
  for(const s of [c.stdin,c.stdout]) s._handle.setBlocking(true);
  const i=c.stdin._handle.fd,o=c.stdout._handle.fd,buf=Buffer.alloc(4096);
  return {ask(moves){ fs.writeSync(i,moves.join(' ')+'\n'); let s=''; while(!s.endsWith('\n')){ const n=fs.readSync(o,buf); if(!n) throw Error('player stopped'); s+=buf.toString('ascii',0,n); } return Number(s.split(' ')[0]); }, end(){ c.stdin.end('Q\n'); }};
}
const me=mind(); let echo=null,bot;
if(opponent==='spectrum'){ echo=E.connect(echoExe,'score',at('results/spectrum/echo'));
  bot=(p,legal,ply,last)=>E.parseRank(echo.batch(['P '+E.input(p,ply,last)+' '+E.options(legal)])[0],legal)[0];
}else{ const b=B.player(prior,opponent); bot=(p,legal)=>b(p,legal); }
const t={opponent,wins:0,draws:0,losses:0,endings:{}},lines=[];
for(const [k,start] of starts.entries()) for(const side of [1,-1]){
  const moves=[]; // the player needs the whole game to notice repetition
  const g=E.game(start.moves,(p,legal,ply,last)=>{
    if(!moves.length) moves.push(...start.moves); else moves.push(last);
    // The opponent's reply and our own move both arrive as `last`.
    return side===p.turn?me.ask(moves):bot(p,legal,ply,last);
  });
  const r=side*g.winner; t[r>0?'wins':r<0?'losses':'draws']++; t.endings[g.reason]=(t.endings[g.reason]||0)+1; lines.push({k,side,winner:g.winner,moves:g.moves});
}
me.end(); t.points=t.wins+t.draws/2; t.games=lines.length;
if(process.env.SAVE) fs.writeFileSync(process.env.SAVE,JSON.stringify(lines));
console.log(JSON.stringify(t));
if(echo) echo.close(()=>{});
