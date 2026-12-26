// Learn a board evaluator from terminal results of two copies of the human policy.
'use strict';
const fs=require('node:fs'), M=require('./board_model.js');
const {random,shuffle}=require('./board_fit.js'), {rollout,play}=require('./board_play.js');

function generate(model,n,seed){
  const trajectories=[], games=[];
  const started=process.cpuUsage();
  for(let k=0;k<n;k++){
    const rng=random(seed+Math.imul(k+1,2654435761));
    const bot=(p,moves)=>rollout(model,p,'watch',moves,rng,.93);
    const frames=[];
    const game=play([],bot,bot,(p,t)=>{if(t>=8 && (t+k)%3===0) frames.push(M.describe(p));});
    trajectories.push({frames,score:(1+game.winner)/2});
    games.push(game);
    if((k+1)%256===0) console.log('Finished games',k+1);
  }
  console.log('Self-play CPU',process.cpuUsage(started));
  return {games,trajectories};
}

// Logistic regression predicts final White score. A draw is half a point.
// Each game has equal total weight regardless of how long it lasted.
function learn(trajectories,seed){
  const rng=random(seed), dim=M.describe(require('./board_rules.js').start()).length;
  if(!trajectories.length || trajectories.some(t=>![0,.5,1].includes(t.score) ||
      t.frames.some(x=>x.length!==dim || !x.every(Number.isFinite)))) throw Error('Invalid self-play examples');
  const w=new Float64Array(dim), acc=new Float64Array(dim), order=trajectories.slice();
  for(let epoch=0;epoch<36;epoch++){
    for(const {frames,score} of shuffle(order,rng)){
      const grad=new Float64Array(dim);
      for(const x of frames){
        let raw=0;
        for(let j=0;j<dim;j++) raw+=w[j]*x[j];
        const err=score-1/(1+Math.exp(-raw));
        for(let j=0;j<dim;j++) grad[j]+=err*x[j];
      }
      for(let j=0;j<dim;j++){
        const g=grad[j]/Math.max(frames.length,1)-.001*w[j];
        acc[j]+=g*g;
        w[j]+=.09*g/Math.sqrt(.1+acc[j]);
      }
    }
  }
  return Array.from(w,v=>+v.toFixed(7));
}

function describe(games){
  const counts={};
  for(const g of games) counts[g.reason]=(counts[g.reason]||0)+1;
  return {games:games.length, plies:games.reduce((n,g)=>n+g.moves.length,0), endings:counts,
          white:games.filter(g=>g.winner>0).length, black:games.filter(g=>g.winner<0).length};
}

if(require.main===module) {
  const [file,out,number='2048']=process.argv.slice(2);
  const model=JSON.parse(fs.readFileSync(file)),seed=779231;
  const {games,trajectories}=generate(model,+number,seed);
  model.value=learn(trajectories,seed);
  // Choose the combination weight on development games only.
  model.scale=2;
  console.log(describe(games),model.value);
  fs.mkdirSync(out,{recursive:true});
  fs.writeFileSync(out+'/model.json',JSON.stringify(model)+'\n');
  const hash=require('node:crypto').createHash('sha256').update(JSON.stringify(games)).digest('hex');
  const prefixes=games.map(g=>g.moves.slice(0,8));
  const log={seed,...describe(games),frames:trajectories.reduce((n,g)=>n+g.frames.length,0),
    hash,sample:games.slice(0,3),prefixes};
  fs.writeFileSync(out+'/practice.json',JSON.stringify(log)+'\n');
  console.log(process.cpuUsage(),process.resourceUsage().maxRSS);
}
module.exports={generate,learn,describe};
