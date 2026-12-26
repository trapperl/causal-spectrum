// Fit a conditional log-linear move policy by maximum likelihood on human moves.
'use strict';
const fs=require('node:fs'), path=require('node:path');
const R=require('./board_rules.js'), M=require('./board_model.js');
function random(seed){
  let x=seed>>>0;
  return ()=>{ x^=x<<13; x^=x>>>17; x^=x<<5; return (x>>>0)/4294967296; };
}

function shuffle(a,rng){
  for(let i=a.length-1;i>0;i--){
    const j=Math.floor(rng()*(i+1));
    [a[i],a[j]]=[a[j],a[i]];
  }
  return a;
}

function gameRows(game,counts){
  let pos=R.start();
  const result=[];
  for(const san of game.san.split(' ')){
    const actual=R.parse(pos,san), moves=R.pseudo(pos);
    const target=moves.indexOf(actual);
    if(target<0) throw Error('Target missing in '+game.id);
    counts[M.fold(pos,actual)]++;
    // A zero feature index terminates each variable-length sparse vector.
    const buf=new Uint16Array(36*moves.length);
    let j=0;
    for(const m of moves){
      const f=M.features(pos,m);
      for(const index of f) buf[j++]=index;
      buf[j++]=0;
    }
    if(j>buf.length) throw Error('Feature buffer overflow');
    result.push({x:buf.slice(0,j),n:moves.length,target});
    pos=R.play(pos,actual);
  }
  return result;
}

function fit(games,epochs=5,seed=50839) {
  if(!games.length || !Number.isInteger(epochs) || epochs<1) throw Error('Need games and training epochs');
  const rng=random(seed), counts=new Uint32Array(24576);
  const rows=[];
  for(const g of games) rows.push(...gameRows(g,counts));
  console.log('Demonstrated plies',rows.length);
  const w=new Float64Array(M.DIM), acc=new Float64Array(w.length);
  const grads=new Float64Array(w.length), touched=new Uint8Array(w.length), keys=[];
  const z=new Float64Array(256);
  for(let e=0;e<epochs;e++){
    shuffle(rows,rng);
    let loss=0;
    for(const {x,n,target} of rows){
      let j=0,max=-Infinity,sum=0;
      for(let k=0;k<n;k++){
        let t=0;
        while(x[j]) t+=w[x[j++]];
        j++;
        z[k]=t; max=Math.max(max,t);
      }
      for(let k=0;k<n;k++) sum+=z[k]=Math.exp(z[k]-max);
      loss-=Math.log(z[target]/sum);
      j=0;
      for(let k=0;k<n;k++){
        const d= +(target===k)-z[k]/sum;
        while(x[j]){
          const i=x[j++];
          if(!touched[i]) { keys.push(i); touched[i]=1; }
          grads[i]+=d;
        }
        j++;
      }
      for(const i of keys){
        const g=grads[i];
        acc[i]+=g*g;
        w[i]+=(i>=960 ? .065 : .12)*(g-.0001*w[i])/Math.sqrt(1+acc[i]);
        grads[i]=0; touched[i]=0;
      }
      keys.length=0;
    }
    console.log('Epoch',e+1,'bits per move',(loss/rows.length/Math.LN2).toFixed(5));
  }
  const freq={};
  counts.forEach((v,i)=>{if(v) freq[i]=v;});
  return {policy:Array.from(w,v=>+v.toFixed(7)), freq, value:Array(34).fill(0),scale:0};
}

if(require.main===module) {
  const [source,out]=process.argv.slice(2);
  const games=JSON.parse(fs.readFileSync(path.join(source,'train.json')));
  const model=fit(games);
  fs.writeFileSync(out,JSON.stringify(model)+'\n');
  console.log(process.cpuUsage(),process.resourceUsage().maxRSS);
}
module.exports={fit,random,shuffle};
