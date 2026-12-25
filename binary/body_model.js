// Same integer transition, interpolated cost and tie break as body_model.py.
// All learned quantities and intermediate costs are exact integers below 2**53.
const residualAngle = x => ((x+2048) & 4095)-2048;

function predict(m, p, v, a) {
    const index = 3*(p>>4)+a+1, r = p%16;
    const col = Math.max(0, Math.min(1023, v+512)), j = col>>3, t = col%8;
    const total = (16-r)*m.base[index]+r*m.base[(index+3)%768]
        +2*((8-t)*m.residual[j]+t*m.residual[j+1]);
    const next = v+Math.floor((total+2048)/4096);
    return [(p+next)&4095, next];
}

function terms(m, p, v, a, goal) {
    const [pose, speed] = predict(m,p,v,a);
    const col = Math.max(0, Math.min(1023,speed+512));
    const j = (pose>>4)*129+(col>>3), k = (j+129)%33024;
    const loss = residualAngle(pose-goal)**2+6*speed**2;
    return [j,k,pose%16,col%8,Math.min(1024,Math.floor(loss/64))+3*Math.abs(a)];
}

function backup(values, [j,k,r,t,cost]) {
    const left = (8-t)*values[j]+t*values[j+1];
    const right = (8-t)*values[k]+t*values[k+1];
    return cost+Math.floor((((16-r)*left+r*right)*63+4096)/8192);
}

function plan(m, goal=0) {
    const grid = [];
    for (let p=0; p<4096; p+=16)
        for (let v=-512; v<=512; v+=8)
            for (let a=-1; a<=1; a++) grid.push(terms(m,p,v,a,goal));
    let value = new Int32Array(33024), next = new Int32Array(33024);
    for (let step=0; step<120; step++) {
        for (let i=0; i<next.length; i++) {
            next[i] = Math.min(backup(value,grid[3*i]),backup(value,grid[3*i+1]),
                               backup(value,grid[3*i+2]));
        }
        [value,next] = [next,value];
    }
    return value;
}

function choose(m, values, p, v, goal=0) {
    const costs = [-1,0,1].map(a => backup(values,terms(m,p,v,a,goal)));
    return costs.indexOf(Math.min(...costs))-1;
}

function hear(effects, samples) {
    const [l,r] = samples.map(w => w.reduce((s,x) => s+x*x,0));
    return Math.abs(l-r)*3<l+r || l+r===0 ? 0 : effects[Number(l>r)];
}
