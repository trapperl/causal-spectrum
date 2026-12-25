// Browser counterpart of opponent_model.py and opponent_game.py.
// The selected opponent is used by the environment. The detector sees moves.
function createOpponentLab(saved) {
    "use strict";
    const {stream,trainingStart,pack,coord,dist,near,edge,key,checked,
           examine,choose,reply,third,rows} = rookRules(0);
    const format="rook-switch-v1", limit=14, seed=11173000;
    const capacity=8, freeze=512, threshold=2, confirm=9, maxGames=4000000000, neutral=new Map();

    function check(ok) {
        if (!ok) throw new Error("Invalid opponent memory");
    }
    const uint=(n,max)=>Number.isSafeInteger(n) && n>=0 && n<=max;
    check(saved?.format===format && uint(saved.games,maxGames) &&
          Array.isArray(saved.profiles) && saved.profiles.length>0 && saved.profiles.length<=capacity &&
          uint(saved.active,saved.profiles.length-1) && Array.isArray(saved.doubts) &&
          saved.doubts.length===saved.profiles.length && saved.doubts.every(n=>uint(n,confirm)));
    let {games,active}=saved;
    let doubts=saved.doubts.slice();
    const profiles=saved.profiles.map(p=>{
        check(uint(p?.games,freeze) && Array.isArray(p.counts) && p.counts.length===81 &&
              p.counts.every(n=>uint(n,p.games*limit)) &&
              Array.isArray(p.costs) && p.costs.length<=p.games*limit);
        const costs=new Map();
        for (const pair of p.costs) {
            check(Array.isArray(pair) && pair.length===2);
            const [id,cost]=pair;
            check(uint(id,64**3-1) && uint(cost,limit-1) && !costs.has(id));
            costs.set(id,cost);
        }
        return {games:p.games,counts:p.counts.slice(),costs};
    });

    function snapshot() {
        return {format,active,games,doubts:doubts.slice(),profiles:profiles.map(p=>({
            counts:p.counts.slice(),costs:rows(p.costs),games:p.games
        }))};
    }
    function report() {
        return {games,active,doubts:doubts.slice(),bytes:JSON.stringify(snapshot()).length,
                profiles:profiles.map(p=>({games:p.games,positions:p.costs.size}))};
    }

    // The move generator contains all legal destinations in ascending order.
    function options(w,r,b) {
        return near[b].filter(j=>dist(w,j)>1 && (j===r || !checked(w,r,j)));
    }
    function defend(name,w,r,b) {
        if (name!=="C") return reply(w,r,b,name==="B");
        const moves=options(w,r,b);
        if (moves.includes(r)) return r;
        let best=-Infinity, dest;
        for (const j of moves) {
            const score=(16*edge[j]+dist(j,r))*262144-key(w,r,j);
            if (score>best) {best=score; dest=j;}
        }
        return dest;
    }

    // Encode each preference as four signs in base three. Reversing the
    // comparison flips all four trits, taking index i to 80-i.
    function signature(w,r,b,j) {
        const indices=new Map();
        if (j===r) return indices;
        const dw=dist(j,w), dr=dist(j,r), k=key(w,r,j);
        for (const other of options(w,r,b)) {
            if (other===j) continue;
            let i=Math.sign(edge[j]-edge[other])+1;
            i=3*i+Math.sign(dw-dist(other,w))+1;
            i=3*i+Math.sign(dr-dist(other,r))+1;
            i=3*i+Math.sign(k-key(w,r,other))+1;
            if (i!==40 && !indices.has(i)) indices.set(i,other);
        }
        return indices;
    }

    // One game, one provisional decision. A pending new memory and an
    // undecided game both use the neutral policy until the game is over.
    function detector() {
        const strikes=profiles.map(()=>0), evidence=[], seen=new Set();
        let choice=active;
        function observe(w,r,b,dest) {
            const event=64*pack(w,r,b)+dest;
            if (seen.has(event)) return;
            seen.add(event);
            const alternatives=signature(w,r,b,dest);
            const codes=Array.from(alternatives.keys());
            evidence.push(codes);
            let surprise;
            profiles.forEach(({counts},id)=>{
                const code=codes.find(i=>counts[80-i]+1>=4*(counts[i]+1));
                if (code===undefined) return;
                strikes[id]++;
                // Record one concrete counterfactual using the pre-game counts.
                if (id===active) surprise={played:coord(dest),other:coord(alternatives.get(code)),
                    support:counts[code],opposite:counts[80-code]};
            });
            if (!strikes[active]) return;
            choice=null;
            const survivors=strikes.filter(n=>n<threshold);
            if (!survivors.length && profiles.length<capacity) choice=profiles.length;
            else if (survivors.length===1 && survivors[0]===0) choice=strikes.indexOf(0);
            return surprise;
        }
        function finish(history,outcome) {
            games++;
            if (outcome==="reserved" || (doubts[active] && !evidence.some(row=>row.length))) {
                return {doubts:doubts.slice(),confirmed:false};
            }
            // Carry bounded evidence between games. A provisional decision
            // only changes White's moves. Consolidation requires confirmation.
            doubts=strikes.map((n,i)=>{
                const change=n===0 ? -2 : n===1 ? 1 : 3;
                return Math.max(0,Math.min(confirm,doubts[i]+change));
            });
            const scores=doubts.slice();
            if (doubts[active]) {
                const plausible=doubts.filter(d=>d<confirm);
                if (!plausible.length && profiles.length<capacity) {
                    active=profiles.length;
                    profiles.push({games:0,counts:Array(81).fill(0),costs:new Map()});
                } else if (plausible.length===1 && plausible[0]===0) {
                    active=doubts.indexOf(0);
                } else {
                    return {doubts:scores,confirmed:false};
                }
            }
            doubts=profiles.map(()=>0);
            const profile=profiles[active];
            if (profile.games<freeze) {
                profile.games++;
                for (const codes of evidence) for (const i of codes) profile.counts[i]++;
                if (outcome==="mate") {
                    history.reverse().forEach((id,cost)=>{
                        profile.costs.set(id,Math.min(profile.costs.get(id)??limit,cost));
                    });
                }
            }
            return {doubts:scores,confirmed:true};
        }
        return {observe,finish,strikes,get choice(){return choice;},
                get memory(){return profiles[choice]?choice:-1;}};
    }

    function episode(start,name,rng) {
        const game=detector(), before=active, size=profiles.length;
        const wVisits=new Map(), bVisits=new Map(), history=[];
        const moves=[], trace=[], used=[], examples=[];
        let [w,r,b]=start, outcome="limit", pause=null;
        for (let n=0;n<limit;n++) {
            if (rng && key(w,r,b)%71===0) {outcome="reserved";break;}
            if (third(wVisits,pack(w,r,b))) {outcome="repetition";break;}
            const costs=profiles[game.memory]?.costs??neutral;
            used.push(game.memory);
            const next=choose(w,r,b,costs,bVisits,rng);
            const a=next>>12, c=(next>>6)&63;
            moves.push(w!==a ? coord(w)+coord(a) : coord(r)+coord(c));
            w=a; r=c;
            history.push(key(w,r,b));
            if (third(bVisits,next)) {outcome="repetition";break;}
            const result=examine(w,r,b);
            if (result===-1) {outcome="mate";break;}
            if (result===-2) {outcome="stalemate";break;}
            const dest=defend(name,w,r,b);
            moves.push(coord(b)+coord(dest));
            const example=game.observe(w,r,b,dest);
            if (example) examples.push({ply:moves.length,...example});
            if (pause===null && game.choice===null) pause=n+1;
            trace.push({ply:moves.length,conflicts:game.strikes.slice(),
                        choice:game.choice,active:game.memory});
            b=dest;
            if (b===r) {outcome="capture";break;}
        }
        const decision=rng ? game.finish(history,outcome) : null;
        return {start,moves,outcome,before,after:active,created:profiles.length>size,
                used,choice:game.choice,pause,trace,examples,...decision};
    }

    function play(name) {
        if (!["A","B","C"].includes(name)) throw new Error("Unknown defender");
        if (games>=maxGames) throw new Error("Episode limit reached");
        const rng=stream(seed+games);
        return episode(trainingStart(rng),name,rng);
    }
    function test(starts) {
        const wins={A:[],B:[],C:[]};
        for (const name of Object.keys(wins)) {
            starts.forEach((start,i)=>{
                if (episode(start,name,null).outcome==="mate") wins[name].push(i);
            });
        }
        return {A:wins.A.length,B:wins.B.length,C:wins.C.length,wins};
    }
    return {play,test,snapshot,report};
}
