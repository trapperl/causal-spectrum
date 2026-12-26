// Orthodox chess referee. a1 = 0, north = +8. Positive pieces are White.
// Bits 0..5 = source, 6..11 = destination, 12..14 = promoted piece type.
const BoardRules = (() => {
  'use strict';
  const FILE = 'abcdefgh', PIECE = ' PNBRQK';
  const square = i => FILE[i & 7] + (1 + (i >> 3));
  const index = s => /^[a-h][1-8]$/.test(s) ? FILE.indexOf(s[0]) + 8*(+s[1]-1) : -1;
  const on = (x,y) => (x | y) >= 0 && x < 8 && y < 8;
  const dirs = [[1,0],[-1,0],[0,1],[0,-1],[1,1],[1,-1],[-1,1],[-1,-1]];
  const jumps = [[1,2],[2,1],[-1,2],[-2,1],[1,-2],[2,-1],[-1,-2],[-2,-1]];
  const rays = [], kings = [], knights = [];
  for (let i=0; i<64; i++) {
    const x=i&7, y=i>>3;
    rays.push(dirs.map(([dx,dy]) => {
      const line = [];
      for (let a=x+dx, b=y+dy; on(a,b); a+=dx,b+=dy) line.push(a+8*b);
      return line;
    }));
    kings.push(rays[i].filter(r=>r.length).map(r=>r[0]));
    knights.push(jumps.filter(([dx,dy])=>on(x+dx,y+dy)).map(([dx,dy])=>i+dx+8*dy));
  }

  function fromFen(str) {
    const [board, side, castle, target, half='0', full='1'] = str.trim().split(/\s+/);
    const rows = board.split('/');
    if (rows.length!==8 || !['w','b'].includes(side) || !/^(?:-|[KQkq]+)$/.test(castle) ||
        !/^(?:-|[a-h][36])$/.test(target) || !/^\d+$/.test(half) || !/^[1-9]\d*$/.test(full))
      throw Error('Invalid FEN fields');
    const b = new Int8Array(64);
    let wk=-1, bk=-1, rights=0;
    for (let r=0; r<8; r++) {
      let x=0;
      for (const ch of rows[r]) {
        if (/[1-8]/.test(ch)) { x+=+ch; continue; }
        const piece=PIECE.indexOf(ch.toUpperCase());
        if (piece<1 || x>=8) throw Error('Invalid FEN piece');
        const sq=8*(7-r)+x++;
        b[sq]=ch===ch.toUpperCase()?piece:-piece;
        if (piece===6) {
          if (b[sq]>0) {
            if (wk!==-1) throw Error('Extra white king');
            wk=sq;
          } else {
            if (bk!==-1) throw Error('Extra black king');
            bk=sq;
          }
        }
      }
      if (x!==8) throw Error('Invalid FEN rank');
    }
    if (wk===-1 || bk===-1) throw Error('Missing king');
    for (let k=0; k<4; k++) if (castle.includes('KQkq'[k])) rights|=1<<k;
    return {b,turn:side==='w'?1:-1,wk,bk,rights,ep:index(target),half:+half,full:+full};
  }
  const start = () => fromFen('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1');

  function attackedOn(b,i,side) {
    const p=i-8*side;
    if (((i&7)>0 && b[p-1]===side) || ((i&7)<7 && b[p+1]===side)) return true;
    const jump=knights[i], dirs=rays[i];
    for (let j=0; j<jump.length; j++) if (b[jump[j]]===2*side) return true;
    for (let k=0; k<8; k++) {
      const line=dirs[k];
      for (let j=0; j<line.length; j++) {
        const v=b[line[j]]*side;
        if (v===0) continue;
        if (v===5 || v===(k<4?4:3) || (v===6 && j===0)) return true;
        break;
      }
    }
    return false;
  }
  const attacked = (p,i,side) => attackedOn(p.b,i,side);
  const inCheck = p => attackedOn(p.b,p.turn===1?p.wk:p.bk,-p.turn);

  function pawnMove(a,i,j) {
    const m=i+64*j;
    if (j>=8 && j<56) a.push(m);
    else for (let piece=5; piece>=2; piece--) a.push(m+4096*piece);
  }

  // Pseudo moves obey piece geometry, occupancy, history and castling
  // rights. Only legal() rejects attacks on the moving side's king.
  function pseudo(p) {
    const b=p.b, side=p.turn, a=[];
    for (let i=0; i<64; i++) {
      const t=b[i]*side;
      if (t<=0) continue;
      if (t===1) {
        const one=i+8*side;
        if (b[one]===0) {
          pawnMove(a,i,one);
          if ((i>>3)===(side===1?1:6) && b[one+8*side]===0) a.push(i+64*(one+8*side));
        }
        for (let j=one-1; j<=one+1; j+=2) {
          if (Math.abs((j&7)-(i&7))!==1) continue;
          if (b[j]*side<0 || (j===p.ep && b[j]===0 && b[j-8*side]===-side))
            pawnMove(a,i,j);
        }
      } else if (t===2 || t===6) {
        const dest=t===2?knights[i]:kings[i];
        for (let k=0; k<dest.length; k++) {
          const j=dest[k];
          if (b[j]*side<=0) a.push(i+64*j);
        }
        if (t===6 && i===(side===1?4:60)) {
          const cr=side===1?p.rights:p.rights>>2;
          if ((cr&1) && !b[i+1] && !b[i+2] && b[i+3]===4*side) a.push(i+64*(i+2));
          if ((cr&2) && !b[i-1] && !b[i-2] && !b[i-3] && b[i-4]===4*side) a.push(i+64*(i-2));
        }
      } else {
        const dirs=rays[i];
        for (let k=t===3?4:0, end=t===4?4:8; k<end; k++) {
          const line=dirs[k];
          for (let z=0; z<line.length; z++) {
            const j=line[z];
            if (b[j]*side<=0) a.push(i+64*j);
            if (b[j]) break;
          }
        }
      }
    }
    return a;
  }

  function legal(p) {
    const side=p.turn, king=side===1?p.wk:p.bk, a=pseudo(p);
    // Use a single scratch copy, leaving the input and its board untouched.
    const b=new Int8Array(p.b);
    const checked=attackedOn(b,king,-side);
    let n=0;
    for (let k=0; k<a.length; k++) {
      const m=a[k], i=m&63, j=(m>>6)&63, old=b[i], dst=b[j];
      const ep=j===p.ep && old===side;
      if (i===king && Math.abs(j-i)===2 &&
          (checked || attackedOn(b,(i+j)>>1,-side))) continue;
      // Removing a piece off every ray through the king cannot uncover a
      // slider. En passant is special because two different squares empty.
      const dx=(i&7)-(king&7), dy=(i>>3)-(king>>3);
      if (!checked && !ep && dx && dy && Math.abs(dx)!==Math.abs(dy)) {
        a[n++]=m;
        continue;
      }
      b[i]=0;
      b[j]=old;
      if (ep) b[j-8*side]=0;
      if (!attackedOn(b,i===king?j:king,-side)) a[n++]=m;
      if (ep) b[j-8*side]=-side;
      b[i]=old;
      b[j]=dst;
    }
    a.length=n;
    return a;
  }

  // Precondition: m is a legal move. No board is shared with the result.
  function play(p,m) {
    const i=m&63, j=(m>>6)&63, side=p.turn, b=new Int8Array(p.b);
    const src=b[i], dst=b[j], promo=m>>12;
    let {wk,bk,rights}=p, ep=-1;
    b[i]=0;
    b[j]=promo?promo*side:src;
    if (src===6*side) {
      if (side===1) { wk=j; rights&=12; } else { bk=j; rights&=3; }
      if (Math.abs(i-j)===2) {
        b[j>i?i+3:i-4]=0;
        b[(i+j)>>1]=4*side;
      }
    } else if (src===side) {
      if (j===p.ep) b[j-8*side]=0;
      if (Math.abs(i-j)===16) ep=(i+j)>>1;
    }
    if (i===7 || j===7) rights&=14;
    if (i===0 || j===0) rights&=13;
    if (i===63 || j===63) rights&=11;
    if (i===56 || j===56) rights&=7;
    return {b,turn:-side,wk,bk,rights,ep,half:src===side || dst?0:p.half+1,full:p.full+(side<0?1:0)};
  }

  function placement(p) {
    let out='';
    for (let y=7; y>=0; y--) {
      let blank=0;
      for (let x=0; x<8; x++) {
        const t=p.b[8*y+x];
        if (!t) { blank++; continue; }
        if (blank) out+=blank;
        blank=0;
        out+=t>0?PIECE[t]:PIECE[-t].toLowerCase();
      }
      if (blank) out+=blank;
      if (y) out+='/';
    }
    let rights='';
    for (let k=0;k<4;k++) if (p.rights&(1<<k)) rights+='KQkq'[k];
    return out+(p.turn>0?' w ':' b ')+(rights||'-')+' ';
  }
  const fen = p => placement(p)+(p.ep<0?'-':square(p.ep))+' '+p.half+' '+p.full;
  function key(p) {
    // Record an en passant file only if the move is actually legal.
    const can=p.ep>=0 && legal(p).some(m=>p.b[m&63]===p.turn && ((m>>6)&63)===p.ep);
    return placement(p)+(can?square(p.ep):'-');
  }
  function uci(m) {
    return square(m&63)+square((m>>6)&63)+(m>>12?PIECE[m>>12].toLowerCase():'');
  }
  function parse(p,s) {
    const str=s.trim().replace(/[+#?!]+$/,'').replace(/0/g,'O');
    const moves=legal(p), king=p.turn>0?p.wk:p.bk;
    if (str==='O-O' || str==='O-O-O') {
      const move=king+64*(king+(str==='O-O'?2:-2));
      if (moves.includes(move)) return move;
    } else if (/^[a-h][1-8][a-h][1-8][qrbn]?$/.test(str)) {
      const move=index(str.slice(0,2))+64*index(str.slice(2,4))+
        (str.length===5?4096*PIECE.indexOf(str[4].toUpperCase()):0);
      if (moves.includes(move)) return move;
    } else {
      const match=/^([KQRBN]?)([a-h]?)([1-8]?)(x?)([a-h][1-8])(?:=?([QRBN]))?$/.exec(str);
      if (match) {
        const [,letter,file,rank,takes,to,promote]=match;
        const type=PIECE.indexOf(letter||'P'), j=index(to), promo=promote?PIECE.indexOf(promote):0;
        const candidates=moves.filter(m=>{
          const i=m&63;
          return (m>>6)===j+64*promo && p.b[i]===p.turn*type &&
            (!file || FILE[i&7]===file) && (!rank || (i>>3)===+rank-1) &&
            Boolean(takes)===Boolean(p.b[j] || (type===1 && j===p.ep));
        });
        if (candidates.length===1) return candidates[0];
      }
    }
    throw Error('Illegal or ambiguous move '+s+' in '+fen(p));
  }
  function san(p,m) {
    const i=m&63, j=(m>>6)&63, t=Math.abs(p.b[i]), promo=m>>12;
    let text='';
    if (t===6 && Math.abs(j-i)===2) text=j>i?'O-O':'O-O-O';
    else {
      const take=p.b[j]!==0 || (t===1 && j===p.ep);
      if (t===1) text=take?FILE[i&7]:'';
      else {
        text=PIECE[t];
        const alt=legal(p).filter(x=>x!==m && (x>>6)===j && p.b[x&63]===p.b[i]);
        if (alt.length) {
          if (!alt.some(x=>(x&7)===(i&7))) text+=FILE[i&7];
          else if (!alt.some(x=>(x&56)===(i&56))) text+=(i>>3)+1;
          else text+=square(i);
        }
      }
      text+=(take?'x':'')+square(j)+(promo?'='+PIECE[promo]:'');
    }
    const after=play(p,m);
    if (inCheck(after)) text+=legal(after).length?'+':'#';
    return text;
  }

  function insufficient(p) {
    let minors=0, knight=false, colors=0;
    for (let i=0; i<64; i++) {
      const kind=Math.abs(p.b[i]);
      if (!kind || kind===6) continue;
      if (kind===1 || kind===4 || kind===5) return false;
      minors++;
      if (kind===2) knight=true;
      else colors|=1<<((i^(i>>3))&1);
    }
    return minors<=1 || (!knight && colors!==3);
  }
  function status(p,reps=1,moves=legal(p)) {
    if (moves.length===0) return inCheck(p)?{winner:-p.turn,reason:'checkmate'}:
      {winner:0,reason:'stalemate'};
    if (insufficient(p)) return {winner:0,reason:'insufficient material'};
    if (reps>=3) return {winner:0,reason:'threefold repetition'};
    if (p.half>=100) return {winner:0,reason:'fifty-move rule'};
    return null;
  }
  return {start,fromFen,fen,key,square,index,inCheck,attacked,pseudo,legal,play,uci,parse,san,status};
})();
if (typeof module!=='undefined' && module.exports) module.exports=BoardRules;
if (typeof globalThis!=='undefined') globalThis.BoardRules=BoardRules;
