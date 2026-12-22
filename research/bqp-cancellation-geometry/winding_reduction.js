// Exact, bounded backward sweep for all-zero real H/X/CX/CCX circuits.
// Gate tuples use distinct nonnegative safe-integer wire labels, output is a wire.
// Pauli keys pack x in even bits, z in odd bits. Coefficients share a denominator.
'use strict'
const bit = q => 1n << BigInt(2*q)
const abs = x => x < 0n ? -x : x
function compact(gates, output, offset=0) {
    const ids = new Map()
    function index(q) {
        if (!Number.isSafeInteger(q) || q<0) throw Error('invalid wire')
        if (!ids.has(q)) ids.set(q,offset+ids.size)
        return ids.get(q)
    }
    const o=index(output)
    const g=gates.map(([op,...w])=>{
        if (new Map([['H',1],['X',1],['CX',2],['CCX',3]]).get(op)!==w.length ||
            new Set(w).size!==w.length) throw Error('invalid gate')
        return [op,...w.map(index)]
    })
    return {gates:g,output:o,next:offset+ids.size}
}
function add(m,k,v) {
    const a=(m.get(k)||0n)+v
    if (a) m.set(k,a)
    else m.delete(k)
}
function phase(a) {
    let v=1n
    while (a) { a &= a-1; v=-v }
    return v
}
// Local expansion by normalized trace, at most three wires. All terms scaled by 2^k.
const cache=new Map()
function rotateLocal(op,k,x,z) {
    const name=[op,x,z].join(',')
    if (cache.has(name)) return cache.get(name)
    const d=1<<k, result=[]
    if (op==='H') result.push([z,x,(x&z)?-2n:2n])
    else {
        const mask=(d>>1)-1
        const perm=b=>(b&mask)===mask ? b^(d>>1) : b
        const coeff=new Map()
        for (let b=0;b<d;b++) {
            const u=perm(b), dx=b^perm(u^x)
            for (let dz=0;dz<d;dz++) add(coeff,dx*d+dz,phase((z&u)^(dz&b)))
        }
        for (const [j,a] of coeff) result.push([Math.floor(j/d),j%d,a])
    }
    cache.set(name,result)
    return result
}
function* sweep(gates,output,cap) {
    let seen=0n
    const first=gates.map(([op,...w])=>{
        const mask=w.reduce((v,q)=>v|bit(q),0n), fresh=mask & ~seen
        seen |= mask
        return fresh
    })
    let den=1n, terms=new Map([[(bit(output)&seen)<<1n,1n]])
    yield {cut:gates.length,terms,den}
    for (let cut=gates.length-1;cut>=1;cut--) {
        const [op,...w]=gates[cut], k=w.length, fresh=first[cut]
        const pos=w.map(bit), mask=pos.reduce((a,b)=>a|b,0n)
        const pack=a=>pos.reduce((r,p,i)=>r|((a>>i)&1?p:0n),0n)
        const pull=p=>pos.reduce((r,b,i)=>r|(p&b?1<<i:0),0)
        const next=new Map()
        for (const [p,a] of terms) {
            const base=p & ~(mask | (mask<<1n))
            for (const [x,z,c] of rotateLocal(op,k,pull(p),pull(p>>1n))) {
                if (pack(x)&fresh) continue
                add(next,base|pack(x)|((pack(z)&~fresh)<<1n),a*c)
            }
        }
        if (next.size>cap) return
        terms=next
        den <<= BigInt(k)
        yield {cut,terms,den}
    }
}
// The sign error is err / (3 den). Use only integer comparisons.
function candidate(terms,den) {
    let err=0n
    const words=[]
    for (const [p,a] of terms) {
        const b=(a<0n?-1n:1n)*((6n*abs(a)+den)/(2n*den))
        err+=abs(3n*a-b*den)
        for (let i=0n;i<abs(b);i++) words.push([p,b<0n])
        if (words.length>3) return null
    }
    if (2n*err>=den || ![1,3].includes(words.length) || words.every(([p])=>p===0n)) return null
    const same=words.length===3 && words.every(([p])=>p===words[0][0])
    const u=2n*den+err, v=6n*den // 1/3 + sign error / 2
    if (same ? 3n*u*u*(3n*v-2n*u)>v**3n : 27n*u*u>4n*v*v) return null
    if (same && !err) words.length=1
    return {words,err,scale:3n*den}
}
// Measure a real signed Hermitian word by a linear change of basis.
function trial(prefix,[p,negative],offset) {
    let x=[],z=new Set()
    for (let i=0;p;i++,p>>=2n) {
        if (p&1n) x.push(i)
        if (p&2n) z.add(i)
    }
    const read=[]
    if (x.length) {
        const [q,...rest]=x
        for (const r of rest) {
            read.push(['CX',q,r])
            if (z.has(r)) { if (z.has(q)) z.delete(q); else z.add(q) }
        }
        if (z.has(q)) throw Error('word is not Hermitian')
        read.push(['H',q])
        z.add(q)
    }
    if (!z.size) return compact(negative?[['X',0]]:[],0,offset)
    const [o,...rest]=z
    for (const q of rest) read.push(['CX',q,o])
    if (negative) read.push(['X',o])
    let gates=prefix.concat(read)
    while (true) {
        const live=new Set([o]), stack=[]
        for (const g of gates.slice().reverse()) {
            if (!g.slice(1).some(q=>live.has(q))) continue
            for (const q of g.slice(1)) live.add(q)
            if (stack.length && stack[stack.length-1].join(',')===g.join(',')) stack.pop()
            else stack.push(g)
        }
        if (stack.length===gates.length) return compact(gates,o,offset)
        gates=stack.reverse()
    }
}
function rebuild(prefix,words) {
    let gates=[], out=[], next=0
    for (const w of words) {
        const t=trial(prefix,w,next)
        for (const g of t.gates) gates.push(g)
        out.push(t.output)
        next=t.next
    }
    if (out.length===1) return {gates,output:out[0]}
    for (const [i,j] of [[0,1],[0,2],[1,2]]) gates.push(['CCX',out[i],out[j],next])
    return {gates,output:next}
}
// A wire is eligible if it starts with H, then appears only as a control,
// and is never measured. Select an independent set so every gate is linear
// in the selected fair bits. Each run has one common XOR target.
function foldFair(gates,output) {
    const first=new Set(), eligible=new Map(), edges=[]
    for (const [op,...w] of gates) {
        const t=w[w.length-1]
        if (op==='H' && t!==output && !first.has(t)) eligible.set(t,new Set())
        else eligible.delete(t)
        for (const q of w) first.add(q)
        if (op==='CCX') edges.push([w[0],w[1]])
    }
    for (const [a,b] of edges) if (eligible.has(a) && eligible.has(b)) {
        eligible.get(a).add(b)
        eligible.get(b).add(a)
    }
    const labels=[...eligible.keys()].sort((a,b)=>eligible.get(a).size-eligible.get(b).size||a-b)
    const pos=new Map()
    for (const q of labels) {
        if (![...eligible.get(q)].some(p=>pos.has(p))) pos.set(q,pos.size)
    }
    if (!pos.size) return null
    const blocks=[]
    for (const g of gates) {
        const [op,...w]=g, t=w.pop()
        if (op==='H' && pos.has(t)) continue
        if (op==='H') { blocks.push({keep:[g]}); continue }
        let run=blocks[blocks.length-1]
        if (!run || run.target!==t) {
            run={target:t,keep:[],rows:new Map()}
            blocks.push(run)
        }
        const y=w.find(q=>pos.has(q))
        if (y===undefined) { run.keep.push(g); continue }
        const c=w.find(q=>q!==y)
        run.rows.set(c,(run.rows.get(c)||0n)^(1n<<BigInt(pos.get(y))))
    }
    // Express rows in a basis of original independent rows. One fresh H per pivot.
    const basis=new Map(), coins=[], body=[], vacant=[...pos.keys()]
    for (const {keep,rows,target} of blocks) {
        for (const g of keep) body.push(g)
        if (!rows) continue
        for (const [c,row] of rows) {
            let r=row, code=0n
            while (r) {
                const pivot=r & -r, prior=basis.get(pivot)
                if (!prior) {
                    const unit=1n<<BigInt(coins.length)
                    basis.set(pivot,{r,code:code^unit})
                    coins.push(vacant[coins.length])
                    code=unit
                    break
                }
                r^=prior.r
                code^=prior.code
            }
            for (let i=0;code;i++,code>>=1n) if (code&1n) {
                const q=coins[i]
                body.push(c===undefined?['CX',q,target]:['CCX',q,c,target])
            }
        }
    }
    // Reuse the now vacant labels, disjoint from every retained target and control.
    return {gates:coins.map(q=>['H',q]).concat(body),output,rank:coins.length,fair:pos.size}
}
function reduceCircuit(input,wire=0,cap=128,fold=true) {
    if (!Number.isSafeInteger(cap) || cap<1) throw Error('positive term cap required')
    let {gates,output}=compact(input,wire)
    const moves=[]
    while (gates.length) {
        // Always try ordinary cone cleanup, even when the output is untouched.
        const plain=trial(gates,[bit(output)<<1n,false],0)
        let best=plain.gates.length<gates.length ?
            {...plain,cut:gates.length,words:[[bit(output)<<1n,false]],err:0n,scale:1n} : null
        const combined=fold && foldFair(gates,output)
        if (combined && combined.gates.length<(best?best.gates.length:gates.length))
            best={...combined,cut:null,words:[],err:0n,scale:1n}
        for (const {cut,terms,den} of sweep(gates,output,cap)) {
            const plan=candidate(terms,den)
            if (!plan) continue
            const c=rebuild(gates.slice(0,cut),plan.words)
            if (c.gates.length<(best?best.gates.length:gates.length))
                best={...c,cut,...plan}
        }
        if (!best) break
        moves.push({from:gates.length,to:best.gates.length,cut:best.cut,
                    rank:best.rank,fair:best.fair,words:best.words,err:best.err,scale:best.scale})
        gates=best.gates
        output=best.output
    }
    return {gates,output,moves}
}
module.exports={reduceCircuit,trial,candidate,sweep,bit,foldFair}
