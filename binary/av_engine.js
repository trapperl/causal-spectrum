// Controller and judge use separate state. Angles are clockwise from upright.
const AV = (() => {
    const dt=.02, tau=2*Math.PI;
    const wrap=x=>x-tau*Math.floor((x+Math.PI)/tau);
    const tilt=([q,r])=>Math.max(Math.abs(wrap(q)),Math.abs(wrap(q+r)));
    const bands=[650,1350].map(hz=>Array.from({length:160},(_,i)=>
        [Math.cos(tau*hz*i/8000),Math.sin(tau*hz*i/8000)]));

    function listen(packet) {
        return bands.map(filter=>{
            const level=channel=>{
                let a=0,b=0;
                for(let i=0;i<160;i++){
                    a+=channel[i]*filter[i][0];
                    b+=channel[i]*filter[i][1];
                }
                return Math.hypot(a,b)/160;
            };
            const delta=level(packet[0])-level(packet[1]);
            return Math.abs(delta)>1?delta:0;
        });
    }

    function controller(model){
        let tick=0, predicted=null, hidden=false;
        return function act(frame,audio){
            const contrast=listen(audio);
            let z;
            if(!predicted){
                if(!frame) throw Error('Initial image required');
                const [a,b]=AVCamera.observe(model.camera,frame);
                z=[a,wrap(b-a),0,0];
            }else{
                z=predicted.slice();
                const weights=model.ear.weights;
                for(let i=0;i<2;i++){
                    const impulse=contrast[0]*weights[0][i]+contrast[1]*weights[1][i];
                    z[i]+=dt*impulse;
                    z[i+2]+=impulse;
                }
                if(frame){
                    const [a,b]=AVCamera.observe(model.camera,frame);
                    const diff=[wrap(a-z[0]),wrap(b-a-z[1])];
                    const beta=hidden ? .12 : Math.max(...diff.map(Math.abs))>.003 ? .88 : .25;
                    for(let i=0;i<2;i++){
                        z[i]+=.82*diff[i];
                        z[i+2]+=beta/dt*diff[i];
                    }
                }
            }
            hidden=!frame;
            const wish=BridgeRig.desired(model.rig,z,tick++);
            const wanted=Math.floor(Math.min(5,Math.max(-5,wish))*8192+.5);
            let best=-20;
            for(let j=-19;j<=20;j++){
                if(Math.abs(2048*j-wanted)<Math.abs(2048*best-wanted)) best=j;
            }
            const u=best/4;
            predicted=BridgeRig.predict(model.rig,z,u);
            return {estimate:z,command:u,heard:contrast.some(x=>x!==0)};
        };
    }

    // Reproducible browser trials with independent randomness for each sensor.
    function stream(seed){
        let value=seed>>>0;
        function draw(){
            value=(value+0x6D2B79F5)>>>0;
            let t=Math.imul(value^(value>>>15),1|value);
            t^=t+Math.imul(t^(t>>>7),61|t);
            return ((t^(t>>>14))>>>0)/4294967296;
        }
        draw.normal=()=>Math.sqrt(-2*Math.log(1-draw()))*Math.cos(tau*draw());
        return draw;
    }
    const amount=s=>s.side*(s.site==='tip' ? .045+.085*s.strength : .09+.15*s.strength);
    function strike(s){
        const [q,r,v,w]=s.z, force=amount(s);
        const d=.3**2*(.65/3+.45), u=.4**2*(1/3+.65+.45), k=.4*.3*.775*Math.cos(r);
        const a=.4*Math.cos(q)*force, b=s.site==='tip' ? .3*Math.cos(q+r)*force : 0;
        const det=u*d-k*k;
        return [q,r,v+(d*a-k*b)/det,w+((u+k)*b-(d+k)*a)/det];
    }

    function sound(s){
        const rng=s.ear;
        const channels=[new Int8Array(160),new Int8Array(160)];
        const hit=s.t===s.impact, tip=s.site==='tip';
        const amp=hit?100*Math.abs(amount(s))/(tip ? .13 : .24)*(.95+.1*rng()):0;
        const hz=hit?(tip?1350:650)+14*rng()-7:0;
        const phase=hit?(rng()-.5)*tau:0;
        const weak=hit ? .3+.07*rng() : 0;
        for(let i=0;i<160;i++){
            const pulse=hit?amp*Math.exp(-i/56)*Math.sin(tau/8000*hz*i+phase):0;
            for(let c=0;c<2;c++){
                const gain=s.side===(1-2*c)?1:weak;
                const sample=Math.round(2*rng.normal())+gain*pulse;
                channels[c][i]=Math.max(-127,Math.min(127,Math.round(sample)));
            }
        }
        if(s.hearing==='muted') channels.forEach(x=>x.fill(0));
        if(s.hearing==='swapped') channels.reverse();
        return channels;
    }

    function sense(s){
        const [q,r]=s.z;
        const hidden=s.cover||(s.blankStart<=s.t&&s.t<s.blankStart+s.gap);
        const a=q+.0003*s.video.normal(), b=q+r+.0003*s.video.normal();
        s.frame=hidden?null:AVCamera.frame([a,b]);
        s.audio=sound(s);
        const result=s.act(s.frame,s.audio);
        s.estimate=result.estimate;
        s.heard=result.heard;
        s.nextCommand=result.command;
        s.error=tilt([q-s.estimate[0],r-s.estimate[1]]);
        if(s.gap&&s.t+1===s.blankStart+s.gap) s.atReturn=s.error;
    }

    function start(model,options={}){
        const {seed=1,gap=20,site='tip',side=1,strength=.65,hearing='stereo'}=options;
        const rng=stream(seed), blankStart=200+Math.floor(rng()*20);
        const s={seed,gap,site,side,strength,hearing,blankStart,impact:blankStart+Math.floor(rng()*5),
            video:stream(seed^0x67ab5d83),ear:stream(seed^0x47b2a139),act:controller(model),
            z:[Math.PI+.006*(rng()-.5),.006*(rng()-.5),0,0],t:0,cover:false,done:false,
            peak:0,lastCommand:0,atReturn:null,success:null};
        sense(s);
        return s;
    }

    function step(s){
        if(s.done) return s;
        s.t++;
        s.lastCommand=s.nextCommand;
        s.z=BridgeRig.plant(s.t===s.impact?strike(s):s.z,s.lastCommand);
        sense(s);
        const [,,v,w]=s.z;
        const angle=s.t>=160?tilt(s.z):0;
        s.peak=Math.max(s.peak,angle);
        const fail=Math.max(Math.abs(v),Math.abs(w),Math.abs(v+w))>25 ||
            angle>.35 || (s.t>310 && angle>.08);
        if(fail||s.t===360){s.done=true;s.success=!fail}
        return s;
    }
    function compare(model,options={}){
        const out={};
        for(const name of ['stereo','muted','swapped','visible']){
            const s=start(model,name==='visible'?{...options,hearing:'stereo',gap:0}:{...options,hearing:name});
            while(!s.done) step(s);
            const {success,peak,atReturn,t}=s;
            out[name]={success,peak,atReturn,t};
        }
        return out;
    }
    return {start,step,compare,controller};
})();
