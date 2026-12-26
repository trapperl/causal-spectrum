// Offline inference for the native Echo checkpoint. Decimal literals in the
// checkpoint go straight from text to BigInt. The UI and referee exchange
// small signed tile labels and action IDs at the boundary.
const Echo = (() => {
  'use strict';
  const abs=x=>x<0n?-x:x, min=(a,b)=>a<b?a:b, max=(a,b)=>a>b?a:b;
  const sign=x=>x<0n?-1n:x?1n:0n;
  const file=i=>i&7n, rankOf=i=>i>>3n, dest=m=>(m>>6n)&63n;
  const dist=(i,j)=>max(abs(file(i)-file(j)),abs(rankOf(i)-rankOf(j)));
  const center=i=>max(abs(2n*file(i)-7n),abs(2n*rankOf(i)-7n))>>1n;
  const files='abcdefgh',ranks='12345678',square=i=>files[file(i)]+ranks[rankOf(i)];
  const directions=[[1n,0n],[-1n,0n],[0n,1n],[0n,-1n],[1n,1n],[1n,-1n],[-1n,1n],[-1n,-1n],
                    [1n,2n],[1n,-2n],[-1n,2n],[-1n,-2n],[2n,1n],[2n,-1n],[-2n,1n],[-2n,-1n]];
  const inside=(x,y)=>x>=0n && y>=0n && x<8n && y<8n;
  let lastText,cache;
  function memory(text){
    if(typeof text!=='string') throw Error('Expected integer checkpoint text');
    if(text!==lastText){
      if(/[^\s,\[\]\d-]/.test(text)) throw Error('Invalid checkpoint');
      const db=JSON.parse(text.replace(/-?\d+/g,'"$&"'),(_,x)=>typeof x==='string'?BigInt(x):x);
      if(db[0n][0n][0n]!==1n) throw Error('Unknown checkpoint');
      const edits=new Map();
      for(const [key,c] of db[3n]) edits.set(key,db[1n][db[2n][c][0n]]);
      cache={edits,policy:db[4n],values:db[7n]};
      lastText=text;
    }
    return cache;
  }
  function king(b,t){
    for(let i=0n;i<64n;i++) if(b[i]===6n*t) return i;
    return 0n;
  }
  function attacks(b,sq,t,skip=-1n){
    let count=0n,least=7n,at=-1n;
    for(let d=0n;d<16n;d++){
      const [dx,dy]=directions[d];
      let x=file(sq)+dx,y=rankOf(sq)+dy;
      for(let n=1n;inside(x,y);n++,x+=dx,y+=dy){
        const j=x+8n*y,v=j===skip?0n:b[j]*t;
        if(!v && d<8n) continue;
        if(d>=8n ? v===2n :
          v===5n || v===(d<4n?4n:3n) || (n===1n && (v===6n || (d>=4n && v===1n && dy===-t)))){
          count++;least=min(least,v);at=j;
        }
        break;
      }
    }
    return {count,least,at};
  }
  function pressure(b,k,t,check){
    if(!check.count) return 0n;
    for(let d=0n;d<8n;d++){
      const [dx,dy]=directions[d],x=file(k)+dx,y=rankOf(k)+dy,j=x+8n*y;
      if(inside(x,y) && b[j]*t<=0n && !attacks(b,j,-t,k).count) return 1n;
    }
    if(check.count>1n) return 3n;
    let j=check.at;
    if(attacks(b,j,t,k).count) return 2n;
    if(abs(b[j])!==2n){
      const step=sign(file(k)-file(j))+8n*sign(rankOf(k)-rankOf(j));
      for(j+=step;j!==k;j+=step) if(attacks(b,j,t,k).count) return 2n;
    }
    return 3n;
  }
  function threat(b,i,t){
    const piece=b[i]*t;
    let best=0n;
    for(let d=0n;d<16n;d++){
      const [dx,dy]=directions[d];
      if(piece===1n && (d<4n || d>=8n || dy!==t)) continue;
      if((piece===2n)!==(d>=8n) || (piece===3n && d<4n) || (piece===4n && d>=4n)) continue;
      for(let x=file(i)+dx,y=rankOf(i)+dy;inside(x,y);x+=dx,y+=dy){
        const j=x+8n*y,v=-b[j]*t;
        if(v>0n && v<6n && (v>piece || !attacks(b,j,-t).count)) best=max(best,v);
        if(v || piece<3n || piece===6n) break;
      }
    }
    return best;
  }
  function value(b,side,values){
    let total=0n;
    for(let i=0n;i<64n;i++){
      const a=abs(b[i]),t=sign(b[i]);
      if(!a || a===6n) continue;
      total+=t*values[a][0n];
      if(t===side){
        const hit=attacks(b,i,-side);
        if(hit.count && (hit.least<a || !attacks(b,i,t).count)) total+=t*values[5n+a][0n];
      }
      if(a===1n){
        const y=rankOf(i^(t<0n?56n:0n));
        if(y>=5n) total+=t*values[11n][0n];
        if(y>=6n) total+=t*values[12n][0n];
      }
    }
    return total*side;
  }
  function logScore(n){
    n=max(1n,n);
    let k=0n;
    while((1n<<(k+1n))<=n) k++;
    return 256n*k+((n-(1n<<k))*256n>>k);
  }
  function evaluate(model,b,t,h,ply,m,practiced){
    const {edits,policy,values}=model;
    const flip=t<0n?56n:0n, i=m&63n,j=dest(m),u=i^flip,w=j^flip;
    const a=abs(b[i]),c=abs(b[j]),q=b.slice();
    const coarse=((a*2n+BigInt(c!==0n))*8n+(m>>12n))*64n;
    const bucket=x=>min(6n,max(0n,3n+x));
    const patch=edits.get(coarse+1n+bucket(file(j)-file(i))*7n+bucket((rankOf(j)-rankOf(i))*t))||edits.get(coarse);
    let san=patch?'':'?';
    if(patch){
      q[i]=patch[0n]*t;q[j]=patch[1n]*t;
      let s=3n;
      for(;s<3n+2n*patch[2n];s+=2n){
        const z=u+patch[s];
        if(z>=0n && z<64n) q[z^flip]=t*patch[s+1n];
      }
      for(;s<BigInt(patch.length);s++){
        const ch=patch[s];
        san+=ch===64n?square(j):ch===37n?files[file(i)]:String.fromCharCode(Number(ch));
      }
    }
    const v=abs(q[j]),k=king(q,-t),hit=attacks(q,j,-t),guard=attacks(q,j,t);
    const risk=attacks(b,i,-t),cover=attacks(b,i,t),check=attacks(q,k,t),force=pressure(q,k,-t,check);
    if(patch && check.count) san+=force===3n?'#':'+';
    const danger=hit.count>0n && (!guard.count || hit.least<v);
    const escape=risk.count>0n && (!cover.count || risk.least<a);
    const x=[h?dist(dest(h),j):8n,h?dist(dest(h),i):8n,h?dist(h&63n,j):8n,
      h?rankOf(dest(h)^flip):8n,h?file(dest(h)):8n,
      min(255n,ply),file(u),rankOf(u),file(w),rankOf(w),center(u),center(w),
      dist(u,w),m>>12n,abs(file(i)-file(j)),7n+rankOf(w)-rankOf(u),
      a,c,v,hit.count,hit.least,guard.count,guard.least,risk.count,risk.least,cover.count,cover.least,
      force,BigInt(attacks(q,king(q,t),-t).count>0n),dist(i,k),dist(j,k),BigInt(danger),BigInt(escape),
      7n+c-a,7n+c-(hit.count?v:0n),7n+c-(danger?v:0n),threat(q,j,t),patch?patch[2n]:0n,center(k),check.count];
    let ix=0n;
    for(;;){
      const [f,cut,right,rate]=policy[ix];
      if(f<0n) return {score:logScore(rate)+(practiced?2n*value(q,t,values):0n),q,san};
      ix=x[f]<=cut?ix+1n:right;
    }
  }
  // Move IDs and board labels leave integer inference only for presentation
  // and execution by the independent JavaScript referee.
  function rank(text,p,stage,moves,history){
    const model=memory(text),b=Array.from(p.b,BigInt),t=BigInt(p.turn);
    const h=BigInt(history.at(-1)||0n),ply=BigInt(history.length);
    const items=moves.map(move=>({move,...evaluate(model,b,t,h,ply,BigInt(move),stage==='practice')}));
    items.sort((a,b)=>a.score>b.score?-1:a.score<b.score?1:BigInt(a.move)<BigInt(b.move)?-1:a.move===b.move?0:1);
    return items.map(({score,q,san,move})=>({score,san,move,board:Int8Array.from(q,Number)}));
  }
  function choose(...args){return rank(...args)[0]?.move??null;}
  return {rank,choose};
})();
globalThis.Echo=Echo;
