// Browser counterparts of practice_chess.py and rook_selfplay.py. Both modes
// use the same chess rules and random stream, with separate training memories.
function createPractice(record, saved) {
    return rookEngine(record,saved,false);
}
function createSelfPlay(record, saved) {
    return rookEngine(record,saved,true);
}
// The practice and hidden-opponent demos share rules and sampling, not memories.
function rookRules(learnedRepeat) {
    "use strict";
    // Match random.Random(int) for 32-bit integer episode seeds. Use the same
    // MT19937 integer draws, rejection sampling, and 53-bit exploration draw.
    function stream(seed) {
        const words = new Uint32Array(624);
        words[0] = 19650218;
        for (let k=1; k<624; k++) {
            const v=words[k-1];
            words[k]=Math.imul(1812433253, v^(v>>>30))+k;
        }
        let i=1;
        for (let k=0; k<1247; k++) {
            const v=words[i-1], first=k<624;
            words[i]=(words[i] ^ Math.imul(v^(v>>>30), first?1664525:1566083941)) + (first?seed:-i);
            if (++i===624) {words[0]=words[623]; i=1;}
        }
        words[0]=2147483648;
        i=624;
        function draw() {
            if (i===624) {
                for (let k=0; k<624; k++) {
                    const a=(words[k]&0x80000000) | (words[(k+1)%624]&0x7fffffff);
                    words[k]=words[(k+397)%624] ^ (a>>>1) ^ ((a&1)?0x9908b0df:0);
                }
                i=0;
            }
            let v=words[i++];
            v^=v>>>11;
            v^=(v<<7)&0x9d2c5680;
            v^=(v<<15)&0xefc60000;
            return (v^(v>>>18))>>>0;
        }
        return {
            below(n) {
                let x;
                do { x=draw()>>>Math.clz32(n); } while (x>=n);
                return x;
            },
            random() {return ((draw()>>>5)*67108864+(draw()>>>6))/9007199254740992;}
        };
    }

    const squares = Array.from({length:64}, (_,i)=>i);
    const pack = (w,r,b) => (w<<12)|(r<<6)|b;
    const coord = s => "abcdefgh"[s&7]+String((s>>3)+1);
    const dist = (a,b) => Math.max(Math.abs((a&7)-(b&7)),Math.abs((a>>3)-(b>>3)));
    const near = squares.map(s=>squares.filter(t=>dist(s,t)===1));
    const edge = squares.map(s=>Math.min(s&7,7-(s&7),s>>3,7-(s>>3)));
    const rays = squares.map(s=>[8,-8,1,-1].map(d=>{
        const ray=[];
        for(let t=s+d; t>=0 && t<64 && dist(t,t-d)===1; t+=d) ray.push(t);
        return ray;
    }));
    const sym = Array.from({length:8}, (_,n)=>squares.map(s=>{
        let x=s&7, y=s>>3;
        if(n&1) [x,y]=[y,x];
        return ((n&2)?7-x:x)+8*((n&4)?7-y:y);
    }));
    const keys = new Int32Array(64**3).fill(-1);
    const escapes = new Int8Array(64**3).fill(-4);
    function key(w,r,b) {
        const id=pack(w,r,b);
        if (keys[id]!==-1) return keys[id];
        let best=id;
        for(const t of sym) best=Math.min(best,pack(t[w],t[r],t[b]));
        return keys[id]=best;
    }
    function checked(w,r,b) {
        const between=w>Math.min(r,b) && w<Math.max(r,b);
        if ((r&7)===(b&7)) return !(between && (w&7)===(b&7));
        if ((r>>3)===(b>>3)) return !(between && (w>>3)===(b>>3));
        return false;
    }
    function examine(w,r,b) {
        const id=pack(w,r,b);
        if (escapes[id]!==-4) return escapes[id];
        let best=-1;
        for (const j of near[b]) {
            if (dist(w,j)<=1) continue;
            if (j===r) return escapes[id]=-3;
            if (!checked(w,r,j)) best=Math.max(best,edge[j]);
        }
        if (best<0 && !checked(w,r,b)) best=-2;
        return escapes[id]=best;
    }
    function reply(w,r,b,other,defense) {
        let choice=-1, score=-Infinity;
        for (const j of near[b]) {
            if (dist(w,j)<=1) continue;
            if (j===r) return r;
            if (checked(w,r,j)) continue;
            const id=key(w,r,j);
            let value=16*edge[j]+(other?-dist(j,r):dist(j,w));
            if (defense) {
                const [safe,mates]=defense.get(id)??[0,0];
                value+=Math.floor(28*(safe-mates)/(safe+mates+1));
            }
            // Break ties by the smallest symmetry key, then legal move order.
            const val=value*262144-id;
            if (val>score) {score=val; choice=j;}
        }
        return choice;
    }

    function choose(w,r,b,costs,visits,rng) {
        const candidates=[];
        let best=-1, bestCost=Infinity, fallback=-1;
        function consider(a,c) {
            const id=pack(a,c,b), escape=examine(a,c,b);
            if (fallback<0) fallback=id;
            if (escape===-1) {best=id; return true;}
            if (escape<0) return false;
            const learned=costs.get(key(a,c,b)), repeats=visits.get(id)||0;
            const cost=learned===undefined ?
                50+5*dist(a,b)+8*escape+Number(checked(a,c,b))+30*repeats :
                learned+learnedRepeat*repeats;
            if (cost<bestCost || (cost===bestCost && id<best)) {best=id; bestCost=cost;}
            if (rng) candidates.push(id);
            return false;
        }
        for (const j of near[w]) if (j!==r && dist(j,b)>1 && consider(j,r)) return best;
        for (const ray of rays[r]) {
            for (const j of ray) {
                if (j===w || j===b) break;
                if (consider(w,j)) return best;
            }
        }
        if (rng && candidates.length>1 && rng.random()<.18)
            return candidates[rng.below(candidates.length)];
        return best<0?fallback:best;
    }
    function third(map,id) {
        const count=(map.get(id)||0)+1;
        map.set(id,count);
        return count===3;
    }
    function trainingStart(rng) {
        while (true) {
            const w=rng.below(64);
            let r,b;
            do {r=rng.below(64);} while(r===w);
            do {b=rng.below(64);} while(b===w || b===r);
            if (dist(w,b)>1 && !checked(w,r,b) && key(w,r,b)%71!==0) return [w,r,b];
        }
    }
    const rows=m=>Array.from(m).sort((a,b)=>a[0]-b[0]);
    return {stream,pack,coord,dist,near,edge,key,checked,examine,reply,
            choose,third,trainingStart,rows};
}
function rookEngine(record, saved, selfPlay) {
    "use strict";
    const {tests, start, limit} = record;
    if (!Array.isArray(tests) || tests.length !== record.starts || limit !== 14)
        throw new Error("Expected rook practice starts and a 14-move limit");

    const {stream,pack,coord,key,examine,reply,choose,third,trainingStart,rows} =
        rookRules(selfPlay ? 120 : 0);
    function episode(board,costs,other,rng=null,moves=null,defense=null,blackHistory=null) {
        let [w,r,b]=board;
        const wVisits=new Map(), bVisits=new Map(), history=[];
        for(let n=0; n<limit; n++) {
            if (rng && key(w,r,b)%71===0) return "reserved";
            if (third(wVisits,pack(w,r,b))) return "repetition";
            const next=choose(w,r,b,costs,bVisits,rng);
            const a=next>>12, c=(next>>6)&63;
            if (moves) moves.push(w!==a ? coord(w)+coord(a) : coord(r)+coord(c));
            w=a; r=c;
            if (rng) history.push(key(w,r,b));
            if (third(bVisits,next)) return "repetition";
            const result=examine(w,r,b);
            if (result===-1) {
                // Only the practice path can write. Consolidate a winning line
                // in reverse order using the shortest observed mate distance.
                if (rng) for(let j=0; j<history.length; j++) {
                    const id=history[history.length-1-j];
                    costs.set(id,Math.min(costs.get(id)??limit,j));
                }
                return "mate";
            }
            if (result===-2) return "stalemate";
            const dest=reply(w,r,b,other,defense);
            if (moves) moves.push(coord(b)+coord(dest));
            b=dest;
            if (b===r) return "capture";
            if (blackHistory) {
                const k=key(w,r,b);
                if (k%71!==0) blackHistory.push(k);
            }
        }
        return "limit";
    }
    if (selfPlay) {
        if (saved && saved.format!=="rook-self-v1") throw new Error("Unknown self-play memory");
        const white=new Map(saved?.white), black=new Map(), initial=new Map();
        for (const [k,pair] of saved?.black??[]) black.set(k,pair.slice());
        let games=saved?.games??0, discarded=saved?.discarded??0;
        function train(count) {
            if (!Number.isSafeInteger(count) || count<0) throw new Error("Invalid episode count");
            for (let n=0; n<count; n++) {
                const rng=stream(9739100+games++), history=[];
                const result=episode(trainingStart(rng),white,false,rng,null,black,history);
                if (result==="reserved") {discarded++;continue;}
                // White consolidates mates in episode(). Update Black only
                // after the outcome is known, once per recorded appearance.
                const lost=result==="mate";
                for (const k of history) {
                    const [safe,mates]=black.get(k)??[0,0];
                    black.set(k,[safe+Number(!lost),mates+Number(lost)]);
                }
            }
            return games;
        }
        function play(board=start,whiteLearning=true,blackLearning=true) {
            const moves=[];
            const outcome=episode(board,whiteLearning?white:initial,false,null,moves,
                                  blackLearning?black:null);
            return {moves,outcome};
        }
        function report() {
            let white_wins=0, black_defenses=0, joint_wins=0;
            for (const board of tests) {
                if (episode(board,white,false)==="mate") white_wins++;
                if (episode(board,initial,false,null,null,black)!=="mate") black_defenses++;
                if (episode(board,white,false,null,null,black)==="mate") joint_wins++;
            }
            return {games,discarded,white_positions:white.size,black_positions:black.size,
                    white_wins,black_defenses,joint_wins};
        }
        function snapshot() {
            return {format:"rook-self-v1",games,discarded,white:rows(white),
                    black:rows(black).map(([k,pair])=>[k,pair.slice()])};
        }
        return {train,play,report,snapshot};
    }
    if (saved && saved.format!=="rook-v1") throw new Error("Unknown rook memory");
    const first=new Map(saved?.costs), second=new Map(saved?.other_costs);
    let games=saved?.games??0, otherGames=saved?.other_games??0;
    let discarded=saved?.discarded??0, otherDiscarded=saved?.other_discarded??0;
    const initial=tests.map(board=>episode(board,new Map(),false)==="mate");
    function train(count,other=false) {
        if (!Number.isSafeInteger(count) || count<0) throw new Error("Invalid episode count");
        for(let n=0; n<count; n++) {
            const rng=stream(other?9172400+otherGames++:8817200+games++);
            const result=episode(trainingStart(rng),other?second:first,other,rng);
            if (result==="reserved") {if (other) otherDiscarded++; else discarded++;}
        }
        return other?otherGames:games;
    }
    function play(board=start,other=false,misroute=false) {
        const moves=[];
        const outcome=episode(board,other&&!misroute?second:first,other,null,moves);
        return {moves,outcome};
    }
    function report() {
        let wins=0, gained=0, lost=0, transferred=0, practiced=0;
        tests.forEach((board,i)=>{
            const win=episode(board,first,false)==="mate";
            if (win) wins++;
            if (win && !initial[i]) gained++;
            if (!win && initial[i]) lost++;
            if (episode(board,first,true)==="mate") transferred++;
            if (episode(board,second,true)==="mate") practiced++;
        });
        return {games, other_games:otherGames, positions:first.size, other_positions:second.size,
            discarded, other_discarded:otherDiscarded, wins, gained, lost, other_wins:transferred,
            practiced_other_wins:practiced, retained_wins:wins, ...play()};
    }
    function snapshot() {
        return {format:"rook-v1",games,discarded,costs:rows(first),other_games:otherGames,
            other_discarded:otherDiscarded,other_costs:rows(second)};
    }
    return {train,report,play,snapshot};
}
