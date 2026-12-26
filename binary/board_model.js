// One policy shared by both colors. Orient the moving side towards rank eight.
const BoardModel = (() => {
  'use strict';
  const R = typeof module!=='undefined' && module.exports ? require('./board_rules.js') : globalThis.BoardRules;
  const DIM=6144;
  const center = sq => Math.max(Math.abs(2*(sq&7)-7),Math.abs(2*(sq>>3)-7))>>1;
  const distance = (a,b) => Math.max(Math.abs((a&7)-(b&7)),Math.abs((a>>3)-(b>>3)));
  const fold = (p,m) => p.turn>0 ? m : m^(56+64*56);

  // Every number emitted here selects a fitted logit coefficient. No material
  // values, move annotations, result labels or engine scores enter imitation.
  function features(p,m,q=R.play(p,m)) {
    const i=m&63, j=(m>>6)&63, side=p.turn, a=Math.abs(p.b[i]);
    const c=Math.abs(p.b[j]) || +(a===1 && j===p.ep), promotion=m>>12;
    const v=fold(p,m), from=v&63, to=(v>>6)&63;
    const danger=+R.attacked(q,j,-side), support=+R.attacked(q,j,side);
    const escaping=+R.attacked(p,i,-side), guarded=+R.attacked(p,i,side);
    const check=+R.inCheck(q), exposed=+R.attacked(q,side===1?q.wk:q.bk,-side);
    const target=side===1?p.bk:p.wk;
    const safety=2*danger+support;
    const phase=p.full<=10?0:p.full<=28?1:2;
    const f=[
      a, 8+c, 16+check, 18+exposed, 20+promotion, 26+safety, 30+escaping,
      32+8*a+c, 96+4*a+safety, 128+4*c+safety, 160+4*a+2*escaping+guarded,
      192+4*a+center(to), 224+4*a+center(from),
      256+8*a+(to>>3), 320+8*a+distance(i,j), 384+8*a+distance(j,target),
      448+8*a+distance(i,target), 512+8*a+(to&7),
      576+32*phase+4*a+center(to), 672+8*phase+a, 696+8*check+a,
      712+32*a+4*c+safety, 936+16*escaping+8*guarded+4*danger+2*support+ +(c>0),
      960+64*(a-1)+to, 1344+64*(a-1)+from, 2048+(v&4095)
    ];
    if (a===6 && Math.abs(i-j)===2) f.push(1728);
    if (check && !exposed && R.legal(q).length===0) f.push(1729);
    if (a===1 && Math.abs(i-j)===16) f.push(1730);
    if (escaping && !guarded) f.push(1731+a);
    if (c) f.push(1740+8*phase+c);
    if (danger) f.push(1764+8*phase+a);
    if (guarded && escaping && danger) f.push(1788+a);
    if (promotion) f.push(1800+promotion);
    return f;
  }

  function dot(w,f) {
    let s=0;
    for(let k=0;k<f.length;k++) s+=w[f[k]];
    return s;
  }

  // Relative counts and exposure measurements. The coefficients in this
  // afterstate evaluator come exclusively from the results of self-play.
  function describe(p) {
    const x=new Float64Array(34), b=p.b;
    x[0]=p.turn;
    for(let i=0;i<64;i++){
      if(!b[i]) continue;
      const s=Math.sign(b[i]), a=Math.abs(b[i]), r=s>0?i>>3:7-(i>>3);
      if(a===6) {
        x[19]+=s*center(i);
        x[20]+=s*r;
        continue;
      }
      x[a]+=s;
      if(R.attacked(p,i,-s)){
        x[5+a]+=s;
        if(s!==p.turn) x[23+a]+=s;
        if(!R.attacked(p,i,s)) {
          x[10+a]+=s;
          if(s!==p.turn) x[28+a]+=s;
        }
      }
      if(a===1) {
        x[16]+=s*r;
        if(r>=5) x[17]+=s;
        if(r===6) x[18]+=s;
      } else {
        x[21]+=s*center(i);
        x[22]+=s*distance(i,s>0?p.bk:p.wk);
      }
    }
    x[23]=+R.inCheck(p)*p.turn;
    return x;
  }

  function value(w,p) {
    const x=describe(p);
    let s=0;
    for(let i=0;i<x.length;i++) s+=w[i]*x[i];
    return s;
  }

  function score(model,p,m,q,stage) {
    const f=features(p,m,q);
    let s=dot(model.policy,f);
    if(stage==='practice') s+=model.scale*p.turn*value(model.value,q);
    return s;
  }

  function rank(model,p,stage='watch',moves=R.legal(p)){
    return moves.map(move=>({move,score:score(model,p,move,R.play(p,move),stage)}))
      .sort((a,b)=>b.score-a.score||a.move-b.move);
  }

  // Look at the opponent's best reply to each short-listed move. The
  // unsearched policy is also callable directly for both checkpoints.
  function choose(model,p,stage='watch',search=false,moves=R.legal(p)) {
    const list=rank(model,p,stage,moves);
    if(!list.length) return null;
    if(!search) return list[0].move;
    let best=-Infinity, answer=list[0].move;
    for(const item of list.slice(0,5)){
      const q=R.play(p,item.move), replies=R.legal(q), end=R.status(q,1,replies);
      if(end?.winner) return item.move;
      let reply=-Infinity;
      if(end) reply=0;
      for(const m of replies){
        const child=R.play(q,m);
        const cost=dot(model.policy,features(q,m,child));
        reply=Math.max(reply,cost);
      }
      const s=item.score-.75*reply;
      if(s>best) { best=s; answer=item.move; }
    }
    return answer;
  }
  return {features,fold,dot,DIM,describe,value,score,rank,choose};
})();
if(typeof module!=='undefined' && module.exports) module.exports=BoardModel;
if(typeof globalThis!=='undefined') globalThis.BoardModel=BoardModel;
