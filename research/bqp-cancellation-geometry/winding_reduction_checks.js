// Run with node winding_reduction_checks.js. The sparse simulator is test-only.
'use strict'
const {reduceCircuit,trial,candidate,sweep,bit,foldFair}=require('./winding_reduction.js')
function check(b) { if (!b) throw Error('check failed') }
function state(gates) {
    let s=new Map([[0n,1n]])
    for (const [op,...w] of gates) {
        const t=1n<<BigInt(w.pop())
        const m=w.reduce((a,i)=>a|(1n<<BigInt(i)),0n)
        const next=new Map()
        function add(k,v) { next.set(k,(next.get(k)||0n)+v) }
        for (const [k,v] of s) {
            if (op==='H') { add(k&~t,v); add(k|t,k&t?-v:v) }
            else add((k&m)===m?k^t:k,v)
        }
        s=next
    }
    return s
}
function sign(s,p) {
    let x=0n,z=0n
    for (let i=1n;p;i<<=1n,p>>=2n) {
        if (p&1n) x|=i
        if (p&2n) z|=i
    }
    let a=0n,d=0n
    for (const [k,v] of s) {
        let t=v
        for (let b=z&k;b;b&=b-1n) t=-t
        a+=t*(s.get(k^x)||0n)
        d+=v*v
    }
    return [a,d]
}
function read(g,o) { return sign(state(g),2n*bit(o)) }
function sector(a,d) { return 3n*a>=d?1:3n*a<=-d?-1:0 }
let cuts=0
function inspect(g,o) {
    const [a,d]=read(g,o)
    for (const {cut,terms,den} of sweep(g,o,128)) {
        const s=state(g.slice(0,cut))
        let sum=0n
        for (const [p,b] of terms) sum+=b*sign(s,p)[0]
        check(sum*d===den*a*sign(s,0n)[1])
        cuts++
    }
    const r=reduceCircuit(g,o,128,false)
    const [b,e]=read(r.gates,r.output)
    for (const m of r.moves) check(m.from>m.to)
    if (sector(a,d)) check(sector(a,d)===sector(b,e))
    const exact=r.moves.every(m=>!m.err && m.words.length===1)
    if (exact) check(a*e===b*d)
    return {a,d,b,e,r,exact}
}
function selector(flip=false) {
    const g=[['H',0],['CX',0,1],...([3,4,5,6].map(i=>['H',i])),
             ['CX',0,1],['CCX',3,1,0],['CX',0,1],['X',7]]
    // Enable on five of the eight addresses. Disable on three disjoint minterms.
    for (const zero of [[4,6],[5],[4]]) {
        for (const i of zero) g.push(['X',i])
        g.push(['CCX',4,5,8],['CCX',8,6,7],['CCX',4,5,8])
        for (const i of zero.slice().reverse()) g.push(['X',i])
    }
    g.push(['CCX',7,0,2])
    if (flip) g.push(['X',2])
    return g
}

// Reproduce Random(42997) with one 32-bit seed word and Python's small-pool sample.
function randomPanel() {
    const s=new Uint32Array(624)
    s[0]=19650218
    for (let i=1;i<624;i++)
        s[i]=Math.imul(s[i-1]^(s[i-1]>>>30),1812433253)+i
    let i=1
    for (const [n,f] of [[624,1664525],[623,1566083941]]) {
        for (let j=0;j<n;j++) {
            s[i]=(s[i]^Math.imul(s[i-1]^(s[i-1]>>>30),f))+(n===624?42997:-i)
            if (++i===624) { s[0]=s[623]; i=1 }
        }
    }
    s[0]=0x80000000
    i=0
    function uint() {
        const y=(s[i]&0x80000000)|(s[(i+1)%624]&0x7fffffff)
        let x=s[i]=s[(i+397)%624]^(y>>>1)^((y&1)?0x9908b0df:0)
        i=(i+1)%624
        x^=x>>>11
        x^=(x<<7)&0x9d2c5680
        x^=(x<<15)&0xefc60000
        return (x^(x>>>18))>>>0
    }
    function below(n) {
        let x
        do { x=uint()>>>Math.clz32(n) } while (x>=n)
        return x
    }
    return Array.from({length:200},()=>{
        const n=3+below(5), o=below(n), g=[]
        for (let left=8+below(22);left;left--) {
            const op=['H','H','X','CX','CCX','CCX'][below(6)]
            const pool=Array.from({length:n},(_,q)=>q), gate=[op]
            for (let j=0;j<({H:1,X:1,CX:2,CCX:3})[op];j++) {
                const k=below(n-j)
                gate.push(pool[k])
                pool[k]=pool[n-j-1]
            }
            g.push(gate)
        }
        return [g,o]
    })
}
for (const flip of [false,true]) {
    const g=selector(flip)
    const {a,d,b,e,r}=inspect(g,2)
    const m=r.moves[0]
    check(m.cut===1 && m.err*12n===m.scale && r.moves.length===1)
    check(8n*a===(flip?-3n:3n)*d && 2n*b===(flip?-1n:1n)*e)
    check(r.gates.length===(flip?8:5))
    console.log(g.length+' -> '+r.gates.length+' gates, p '+(flip?'11/16 -> 3/4':'5/16 -> 1/4')+', cut 1, sign error bound 1/12')
}
check(read([['H',0],['CX',0,1],['CCX',0,1,2]],2)[0]===0n)
console.log('Correlated reuse gives p = 1/2')
const count=[0,0,0,0]
for (const [g,o] of randomPanel()) {
    const {a,d,r,exact}=inspect(g,o)
    count[!sector(a,d)?0:!r.moves.length?1:exact?2:3]++
}
console.log('Seed 42997, outside promise / unchanged / exact only / other reductions = '+count.join(' / '))
console.log('Reached cuts checked against direct simulation, panel and selectors = '+cuts)
check(count.join(',')==='117,2,81,0')
// Compare synthesized measurements of all signed real Hermitian words on three wires.
let words=0
for (let k=0;k<64;k++) {
    let odd=0
    for (let j=k;j;j>>=2) if ((j&3)===3) odd^=1
    if (odd) continue
    for (const neg of [false,true]) {
        for (let i=0;i<8;i++) {
            const g=[0,1,2].filter(q=>(i>>q)&1).map(q=>['X',q])
            g.push(['H',0],['CX',0,1],['H',2],['CCX',2,0,1])
            const t=trial(g,[BigInt(k),neg],0)
            const [a,d]=sign(state(g),BigInt(k)), [b,e]=read(t.gates,t.output)
            check((neg?-a:a)*e===b*d)
            words++
        }
    }
}
console.log('Signed Pauli readout comparisons = '+words)
// Check the exact acceptance boundaries for three identical and mixed words.
const z=2n
check(candidate(new Map([[z,916n]]),1024n)?.words.length===3)
check(!candidate(new Map([[z,914n]]),1024n))
check(candidate(new Map([[z,308n],[0n,716n]]),1024n)?.words.length===3)
check(!candidate(new Map([[z,288n],[0n,736n]]),1024n))
check(candidate(new Map([[z,1n]]),3n)?.words.length===1)
check(!candidate(new Map([[z,1n]]),2n))
let triples=0
for (let x=0;x<=96;x++) for (let y=0;y<=96;y++) for (let z=0;z<=96;z++) {
    const m=96*(x*y+y*z+x*z)-2*x*y*z
    if (3*(x+y+z)**2<=4*96**2) check(3*m<=96**3)
    if (3*(288-x-y-z)**2<=4*96**2) check(3*m>=2*96**3)
    triples++
}
check(3*592**2>1024**2 && 3*592<2*1024)
console.log('Candidate boundary checks passed. Independent triples on the 1/96 grid = '+triples)

// A family with an easy exact answer but no proper admissible cut.
for (let n=2;n<=96;n++) {
    const g=Array.from({length:n+1},(_,q)=>['H',q])
    for (let i=1;i<=n;i++) g.push(['CCX',0,i,n+1])
    check(!reduceCircuit(g,n+1,128,false).moves.length)
    const reduced=reduceCircuit(g,n+1)
    check(reduced.gates.length===3 && reduced.moves[0].rank===1)
    const [v,w]=read(reduced.gates,reduced.output)
    check(2n*v===w)
    if (n<=9) {
        const [a,d]=read(g,n+1)
        check(2n*a===d)
    }
}
console.log('Without folding no change, with folding 2n+1 -> 3 for shared-control parity family, n = 2 through 96')
// Compare the exact fold in isolation and both search modes on the same panel.
let proposed=0, cheaper=0, changed=0, shorter=0, improved=0, approx=0
for (const [g,o] of randomPanel()) {
    const [a,d]=read(g,o), f=foldFair(g,o)
    if (f) {
        proposed++
        const [b,e]=read(f.gates,f.output)
        check(a*e===b*d)
        if (f.gates.length<g.length) cheaper++
    }
    if (!sector(a,d)) continue
    const base=reduceCircuit(g,o,128,false), r=reduceCircuit(g,o)
    const [b,e]=read(r.gates,r.output)
    check(sector(a,d)===sector(b,e))
    if (r.moves.some(m=>m.err || m.words.length>1)) approx++
    else check(a*e===b*d)
    if (r.moves.length) shorter++
    if (r.moves.some(m=>m.cut===null)) changed++
    if (r.gates.length<base.gates.length) improved++
}
console.log('Fold alone, all 200, proposed / strictly shorter = '+proposed+' / '+cheaper)
console.log('Combined, 83 promised, shortened / used fold / beat baseline / used nonexact rule = '+[shorter,changed,improved,approx].join(' / '))
// Multiple targets and correlated rows interleaved with arbitrary data gates.
let seed=775
function draw(n) {
    seed=(Math.imul(seed,1664525)+1013904223)>>>0
    return Math.floor(seed*n/2**32)
}
let lower=0
for (let k=0;k<250;k++) {
    const g=[['H',0],['H',1],['H',2],['H',3],['H',4],['H',5]]
    for (let j=0;j<5;j++) {
        const t=4+draw(2), c=9-t
        g.push(['H',c])
        for (let i=0;i<4;i++) {
            const q=draw(4)
            g.push(draw(2)?['CCX',q,c,t]:['CX',q,t])
        }
        g.push(['H',t])
    }
    const f=foldFair(g,4)
    const [a,d]=read(g,4), [b,e]=read(f.gates,4)
    check(a*e===b*d)
    if (f.gates.length<g.length) lower++
}
console.log('250 interleaved tests preserved p, strictly shorter = '+lower)
for (let n=2;n<=48;n++) {
    const g=Array.from({length:n+1},(_,q)=>['H',q])
    for (let i=1;i<=n;i++) g.push(['CCX',0,i,n+i])
    for (let i=2;i<=n;i++) g.push(['CX',n+i,n+1])
    check(!reduceCircuit(g,n+1).moves.length)
}
console.log('Separate product targets, neither rule shortens, n = 2 through 48')
