// The policy has the learned checkpoint. Only the simulator owns the private tape.
const Bridge = (() => {
  const Q=4096,base=6561,simulator=new WeakMap();
  const bitCount=x=>(x&1)+((x>>1)&1)+((x>>2)&1)+((x>>3)&1);
  function random(seed) {
    let x=(seed|0)||1;
    return ()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)/4294967296};
  }
  function estimate(context,records){
    let p=Q/2;
    for(let n=1;n<=base;n*=3){
      let a=0,b=0;
      for(const record of records){
        const pair=record[n+context%n];
        if(pair){a+=pair[0];b+=pair[1]}
      }
      p=Math.floor((Q*b+2*p+Math.floor((2+a+b)/2))/(2+a+b));
    }
    return p;
  }
  function probability(s){
    if(s.mode==='none')return 0;
    if(s.mode==='persist')return s.clear;
    if(!s.adapting)return estimate(s.context,s.records)/Q;
    s.votes=[0,...s.bank.map(r=>estimate(s.context,[r]))];
    const total=s.weights.reduce((x,y)=>x+y,0);
    const numerator=s.votes.reduce((sum,p,i)=>sum+p*s.weights[i],0);
    const best=Math.max(...s.weights),winner=s.weights.indexOf(best);
    const label=s.mode==='restricted'?['Normal','Local 1','Local 2','Local 3','Local 4'][winner]:
        ['Normal','Motor 1','Lights 1','Motor 2','Lights 2'][winner];
    s.match=s.weights.filter(v=>v===best).length>1?'Undecided':label+' · '+Math.round(100*best/total)+'%';
    return Math.floor((numerator+Math.floor(total/2))/total)/Q;
  }
  function revise(s,bit){
    const scores=s.votes.map((v,i)=>{
      const p=Math.max(41,Math.min(Q-41,v));
      return s.weights[i]*(bit?p:Q-p);
    });
    const total=scores.reduce((x,y)=>x+y,0);
    s.weights=scores.map(x=>Math.floor(x*(65536-5*64)/total)+64);
  }
  function choose(cost,reverse,p){
    let selected=0,score=Infinity;
    for(let i=0;i<cost.length;i++){
      const v=cost[i]*(1-p)+cost[reverse(i)]*p;
      if(v<score){score=v;selected=i}
    }
    return selected;
  }
  function observe(s,errors,entry){
    const bit=errors[0]===errors[1]?null:Number(errors[1]<errors[0]);
    s.last={...entry,evidence:bit,p:s.p};
    if(bit!==null){
      s.clear=bit;
      if(s.adapting)revise(s,bit);
    }
    s.context=(s.context*3+(bit===null?2:bit))%base;
    s.t++;
    s.p=probability(s);
  }
  function start(data,kind,mode,seed,profile){
    if(profile==='peer')data=data.comparison;
    const env=data.fixture,net=data.model,rig=kind==='rig';
    const recorded=env.cases?.[seed-1];
    const mem=net.memory,source=mem[rig?'lamps':'rig'],local=mem[kind];
    const records={local:[local.first],other:[source.first],shared:[mem.shared],
        more:[local.first,local.second],none:[],persist:[],adapt:[],restricted:[]}[mode];
    if(!records)throw Error('Unknown mode');
    const s={kind,mode,model:net,t:0,records,context:base-1,clear:0,
             done:false,success:null,last:null,weights:[1,1,1,1,1]};
    s.adapting=mode==='adapt'||mode==='restricted';
    s.bank=mode==='restricted'?net.restricted[kind]:net.bank;
    const noise=random((seed*7919)^0x52ae6b90),draw=random((seed*1487)^0xe4aa20df);
    const clock=random((seed*9173)^(rig?0x1f349a87:0x32b6487d));
    const shape=env.shapes[profile==='shifted'?1:0],faults=new Uint8Array(260);
    if(profile!=='clean'){
      for(let i=4+Math.floor(clock()*25);i<faults.length;i+=shape.length+15+Math.floor(clock()*23)){
        for(let t=0;t<shape.length&&i+t<faults.length;t++)faults[i+t]=Number(shape[t]);
      }
    }
    const sim={faults:recorded?recorded[kind]:faults,truth:env.truth};simulator.set(s,sim);
    s.p=probability(s);
    if(rig){
      Object.assign(s,{z:[Math.PI,0,0,0],settled:true});
      const gaussian=()=>Math.sqrt(-2*Math.log(1-noise()))*Math.cos(2*Math.PI*noise());
      sim.noise=Array.from({length:261},()=>[.002,.002,.02,.02].map(k=>k*gaussian()));
      sim.impulse=[0,1].map(()=> (.2+.35*noise())*(noise()<.5?-1:1));
      if(recorded){sim.noise=recorded.noise;sim.impulse=recorded.impulse}
    }else{
      Object.assign(s,{switches:env.switches,round:0,wins:0,previous:null,attempt:0});
      const valid=[];
      for(const sw of s.switches)for(let x=0;x<16;x++){
        const one=env.truth[sw][x],two=one.flatMap(y=>env.truth[sw][y]);
        const goals=two.filter(g=>g!==x&&!one.includes(g));
        if(goals.length)valid.push([sw,x,goals]);
      }
      sim.tasks=Array.from({length:32},()=>{
        const [setting,lights,goals]=valid[Math.floor(draw()*valid.length)];
        return {setting,lights,goal:goals[Math.floor(draw()*goals.length)]};
      });
      if(recorded)sim.tasks=recorded.puzzles.map(([setting,lights,goal])=>({setting,lights,goal}));
      Object.assign(s,sim.tasks[0]);
    }
    return s;
  }
  function move(s){
    const sim=simulator.get(s),z=s.z,t=s.t;
    if(t===80){z[2]+=sim.impulse[0];z[3]+=sim.impulse[1]}
    const seen=z.map((v,i)=>v+sim.noise[t][i]);
    const wish=BridgeRig.desired(s.model.rig,seen,t);
    const target=Math.floor(Math.max(-5,Math.min(5,wish))*8192+.5);
    const loss=Array.from({length:41},(_,j)=>Math.abs((j-20)*2048-target));
    const command=(choose(loss,j=>40-j,s.p)-20)/4;
    const predictions=[command,-command].map(u=>BridgeRig.predict(s.model.rig,seen,u));
    const actual=sim.faults[t],applied=actual?-command:command;
    s.z=BridgeRig.plant(z,applied);
    const after=s.z.map((v,i)=>v+sim.noise[t+1][i]);
    const err=predictions.map(y=>(y[2]-after[2])**2+(y[3]-after[3])**2);
    observe(s,err,{actual,command,applied,seen,after});
    const [q,r,v,w]=s.z,angle=x=>Math.abs(Math.atan2(Math.sin(x),Math.cos(x)));
    const tilt=Math.max(angle(q),angle(q+r));
    if(s.t>210&&tilt>.08)s.settled=false;
    if(Math.max(Math.abs(v),Math.abs(w),Math.abs(v+w))>25 || (s.t>=160 && tilt>.35)){
      s.done=true;s.success=false;
    }else if(s.t===260){s.done=true;s.success=s.settled}
  }
  function press(s,button,setting=s.setting){
    if(s.done)return;
    const sim=simulator.get(s);
    const table=s.model.lamps.table[setting],before=s.lights,one=table[before];
    const cost=one.map(x=>s.attempt===0?Math.min(...table[x].map(v=>bitCount(v^s.goal))):bitCount(x^s.goal));
    const command=button??choose(cost,i=>i^1,s.p);
    const actual=sim.faults[s.t%sim.faults.length],applied=command^actual;
    const after=sim.truth[setting][before][applied];
    const errors=[command,command^1].map(k=>bitCount(one[k]^after));
    observe(s,errors,{actual,command,applied,switches:setting,seen:before,after,goal:s.goal,remaining:2-s.attempt});
    s.lights=after;
    if(++s.attempt===2){
      s.previous={lights:s.lights,goal:s.goal,success:s.goal===s.lights};
      s.wins+=Number(s.previous.success);
      s.round++;
      if(s.round===32){s.done=true;s.success=s.wins===32}
      else {Object.assign(s,sim.tasks[s.round]);s.attempt=0}
    }
  }
  function step(s){if(!s.done){if(s.kind==='rig')move(s);else press(s)}}
  function goal(s,mask){if(!s.done){s.goal=mask;s.attempt=0}}
  function shove(s,direction){if(!s.done){s.z[2]+=.38*direction;s.z[3]+=.21*direction}}
  return {start,step,press,goal,shove};
})();
