// Synthetic examples only. No PGN, published checkpoint or network is required.
'use strict';
const assert=require('node:assert/strict');
const R=require('./board_rules.js'), M=require('./board_model.js');
const {fit}=require('./board_fit.js'), {play,greedy,player}=require('./board_play.js');
const {learn,generate,describe}=require('./board_practice.js');
const start=R.start();
function line(tokens) {
  let p=start;
  const moves=tokens.split(' ').map(s=>{
    const m=R.parse(p,s);
    p=R.play(p,m);
    return m;
  });
  return {p,moves};
}

// Train on one observed opening. Altering ratings and the game result has
// no effect. Changing the move itself changes the learned preference.
function imitate(san,result='1-0'){
  return fit([{id:'toy',san,result,whiteElo:result==='1-0'?900:1800}],3,219);
}
const trained=imitate('e4 e5'), e4=R.parse(start,'e4');
assert.deepEqual(trained,imitate('e4 e5','0-1'));
assert.equal(trained.freq[e4],2);
assert.equal(M.choose(trained,start),e4);
assert.equal(M.choose(imitate('d4 d5'),start),R.parse(start,'d4'));
assert.ok(trained.policy.every(Number.isFinite));
assert.ok(trained.value.every(v=>v===0));
assert.throws(()=>imitate('e4 e4'));
assert.throws(()=>fit([]));
assert.throws(()=>fit([{san:'e4'}],0));
assert.throws(()=>player(trained,'missing'));

// Flip ranks and pieces while preserving files. Black sees the same
// imitation features and the opposite White-outcome feature vector.
function flip(p) {
  const b=new Int8Array(64);
  for(let i=0;i<64;i++) b[i^56]=-p.b[i];
  return {...p,b,turn:-p.turn,wk:p.bk^56,bk:p.wk^56,ep:p.ep<0?-1:p.ep^56,
    rights:((p.rights&3)<<2)|(p.rights>>2)};
}
const pinned=R.fromFen('k3r3/8/8/3pP3/8/8/8/4K3 w - d6 0 1');
const mate=line('f3 e5 g4').p;
const cases=[start,mate,pinned,line('e4 a6 e5 d5').p,
  R.fromFen('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1'),
  R.fromFen('1r5k/P7/8/8/8/8/8/4K3 w - - 0 1')];
for (const p of cases) {
  const mirror=flip(p), a=M.describe(p), b=M.describe(mirror);
  for(let j=0;j<a.length;j++) assert.equal(a[j]+b[j],0);
  for(const m of R.pseudo(p)){
    const rev=m^(56+64*56);
    assert.equal(M.fold(p,m),M.fold(mirror,rev));
    const f=M.features(p,m);
    assert.deepEqual(f,M.features(mirror,rev));
    assert.ok(f.length<36 && f.every(i=>Number.isInteger(i) && i>0 && i<M.DIM));
  }
}

// A deliberately bad policy puts maximum weight on exposing its king.
// Raw predictions may do this, but legal control must never do so.
const unsafe={...trained,policy:Array(M.DIM).fill(0)};
unsafe.policy[19]=100;
const bad=M.rank(unsafe,pinned,'watch',R.pseudo(pinned))[0].move;
assert.equal(R.uci(bad),'e5d6');
assert.ok(!R.legal(pinned).includes(bad));
assert.ok(R.legal(pinned).includes(M.choose(unsafe,pinned)));

// Isolate the outcome learner. A repeated frame has the same total game
// weight, and swapping winners reverses the sign of the learned value.
const extra=R.fromFen('4k3/8/8/8/8/8/4P3/4K3 w - - 0 1'), x=M.describe(extra);
const fitResult=(score,copies=1)=>learn([{frames:Array(copies).fill(x),score}],18);
assert.throws(()=>learn([],18));
for(const score of [NaN,Infinity,.7,-1]) assert.throws(()=>fitResult(score));
for(const frame of [[0],x.map(()=>NaN)]) assert.throws(()=>learn([{frames:[frame],score:1}],18));
const win=fitResult(1), loss=fitResult(0);
assert.deepEqual(win,fitResult(1,9));
assert.ok(win.every(Number.isFinite));
assert.ok(fitResult(.5).every(v=>v===0));
assert.ok(M.value(win,extra)>0 && M.value(loss,extra)<0);
const practiced={...trained,value:win,scale:1};
const mirror=flip(start), reverse=e4^(56+64*56);
const score=(model,p,m,stage)=>M.score(model,p,m,R.play(p,m),stage);
assert.equal(score(practiced,start,e4,'watch'),score(trained,start,e4,'watch'));
assert.notEqual(score(practiced,start,e4,'practice'),score(trained,start,e4,'practice'));
assert.equal(score(practiced,start,e4,'practice'),score(practiced,mirror,reverse,'practice'));

// Force the mate candidate into the shortlist. Search should take the mate.
const killer=R.parse(mate,'Qh4#'), matePolicy={...unsafe,policy:Array(M.DIM).fill(0)};
matePolicy.policy[1729]=1;
assert.equal(greedy(mate,R.legal(mate)),killer);
const ep=R.fromFen('4k3/8/8/3pP3/8/8/5N2/4K3 w - d6 0 1');
assert.equal(greedy(ep,R.legal(ep)),R.parse(ep,'exd6'));
assert.equal(M.choose(matePolicy,mate,'watch',true),killer);
assert.equal(M.choose(matePolicy,R.play(mate,killer)),null);
const impossible=()=>assert.fail('Unexpected player call');
const ending=play(line('f3 e5 g4').moves,impossible,greedy);
assert.equal(ending.winner,-1);
assert.equal(ending.reason,'checkmate');
assert.throws(()=>play([...ending.moves,e4],impossible,impossible),/ended during opening/);
assert.throws(()=>play([],()=>-1,impossible),/Illegal action/);
const repetition=line('Nf3 Nf6 Ng1 Ng8 Nf3 Nf6 Ng1 Ng8');
assert.equal(play(repetition.moves,impossible,impossible).reason,'threefold repetition');

// Regenerate the stochastic games, then replay every move under the rules
// and reconstruct the sampled training frames and terminal score independently.
const before=JSON.stringify(trained), a=generate(trained,3,142);
assert.deepEqual(a,generate(trained,3,142));
assert.equal(JSON.stringify(trained),before);
assert.equal(describe(a.games).games,3);
a.games.forEach((game,k)=>{
  const frames=[];
  const replay=play(game.moves,impossible,impossible,(p,t)=>{
    if(t>=8 && (t+k)%3===0) frames.push(M.describe(p));
  });
  assert.deepEqual(replay,game);
  assert.deepEqual(a.trajectories[k],{frames,score:game.winner===1?1:game.winner===-1?0:.5});
});
assert.ok(learn(a.trajectories,76).every(Number.isFinite));
console.log('Imitation, symmetry, rule filtering, play, search and outcome learning passed.');
