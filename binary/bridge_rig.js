// Local browser version of bridge_rig.py. Only plant() knows the real body.
const BridgeRig = (() => {
    const dt = .02;
    function step(q,r,v,w) {
        return [q+dt*v,r+dt*w,v,w];
    }

    function plant([q,r,v,w], torque) {
        const a=.4, b=.3, payload=.45, shoulder=.28, elbow=.1, gravity=9.81;
        const h=a*b*(.325+payload), k=h*Math.cos(r);
        const d=b*b*(.65/3+payload), u=a*a*(1/3+.65+payload);
        const y=gravity*b*(.325+payload)*Math.sin(q+r);
        const s=torque+gravity*a*(1.15+payload)*Math.sin(q)+y
            -shoulder*v+h*Math.sin(r)*w*(2*v+w);
        const t=y-elbow*w-h*Math.sin(r)*v*v;
        const factor=dt/(u*d-k*k);
        return step(q,r,v+factor*(d*s-(d+k)*t),w+factor*((u+d+2*k)*t-(d+k)*s));
    }

    function predict(rig,[q,r,v,w],torque) {
        const law=rig.law;
        let dv=0, dw=0, denominator=1;
        function add(x, pair) {
            dv+=x*pair[0];
            dw+=x*pair[1];
        }
        add(v,law.linear[0]);
        add(w,law.linear[1]);
        add(torque,law.linear[2]);
        for(let j=0;j<law.freq.length;j++){
            const [i,k]=law.freq[j], phase=q*i+r*k;
            const s=Math.sin(phase), c=Math.cos(phase);
            const terms=[s,s*(v*v),s*(v*w),s*(w*w),c*v,c*w,c*torque];
            for(let t=0;t<7;t++) add(terms[t],law.weights[7*j+t]);
            if(j===law.position) denominator+=law.factor*c;
        }
        return step(q,r,v+dt*(dv/denominator),w+dt*(dw/denominator));
    }

    function desired(rig,state,tick) {
        if(!Number.isInteger(tick)||tick<0) throw Error('Invalid controller tick');
        const k=Math.min(160,tick), pi=Math.PI, tau=2*pi;
        let feedback=0;
        for(let i=0;i<4;i++){
            let x=state[i]-rig.path[k][i];
            if(i<2){
                x=(x+pi)%tau;
                if(x<0) x+=tau;
                x-=pi;
            }
            feedback+=x*rig.gain[k][i];
        }
        return feedback+rig.bias[k];
    }
    return {plant,predict,desired};
})();
