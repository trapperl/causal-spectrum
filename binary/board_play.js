// One referee for learning, frozen opponents, searched policies and head-to-heads.
'use strict';
const R=require('./board_rules.js'), M=require('./board_model.js');
function rollout(model,p,stage,moves,rng,temperature){
  const a=M.rank(model,p,stage,moves);
  let total=0;
  const best=a[0].score;
  for(const t of a) total+=t.weight=Math.exp((t.score-best)/temperature);
  let r=rng()*total;
  for(const t of a) if((r-=t.weight)<0) return t.move;
  return a.at(-1).move;
}

// A fixed independent opponent. It checks for mate and prefers safe captures.
// Only this opponent has supplied piece prices. It supplies no training labels.
function greedy(p,moves){
  const price=[0,1,3,3,5,9,100];
  let best=-Infinity, choice=null;
  for(const m of moves){
    const j=(m>>6)&63,q=R.play(p,m), check=R.inCheck(q);
    if(check && !R.legal(q).length) return m;
    const lost=R.attacked(q,j,-p.turn) ? price[Math.abs(q.b[j])] : 0;
    const ep=j===p.ep && p.b[m&63]===p.turn;
    const win=(ep?1:price[Math.abs(p.b[j])]) + ((m>>12)?price[m>>12]-1:0);
    const center=Math.abs(2*(j&7)-7)+Math.abs(2*(j>>3)-7);
    const v=win-lost+.3*check-.01*center;
    if(v>best || (v===best && m<choice)){best=v;choice=m;}
  }
  return choice;
}

function play(prefix,white,black,observe){
  const moves=[], counts=new Map();
  let p=R.start();
  for(;;){
    const key=R.key(p), reps=1+(counts.get(key)||0);
    counts.set(key,reps);
    const actions=R.legal(p), end=R.status(p,reps,actions);
    if(end){
      if(moves.length<prefix.length) throw Error('Game ended during opening');
      return {...end,moves};
    }
    if(moves.length>10000) throw Error('Unexpected game length');
    if(observe) observe(p,moves.length);
    const m=moves.length<prefix.length?prefix[moves.length]:(p.turn===1?white:black)(p,actions);
    if(!actions.includes(m)) throw Error('Illegal action');
    moves.push(m);
    p=R.play(p,m);
  }
}

function player(model,kind){
  if(kind==='greedy') return greedy;
  const [stage,search]=kind.split('+');
  if(!['watch','practice'].includes(stage)) throw Error('Unknown model stage');
  return (p,moves)=>M.choose(model,p,stage,!!search,moves);
}
module.exports={rollout,play,greedy,player};
