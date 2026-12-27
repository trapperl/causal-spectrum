"""Does remembering which named facts were already said repair chess-only commentary?

  python binary/words_said.py WORDS.json
"""
import json,sys
from collections import Counter,defaultdict
from words import Words,END,join
import lessons
class Said(Words):
    # Same learner. One extra yes/no question per kind of named fact: said yet?
    def _q(self,done): return {"said "+k:"yes" for k in done}
    def learn(self):
        self._find_names();self._find_cover();clear=defaultdict(Counter)
        for (facts,words),n in self.lessons.items():
            f,last=dict(facts),""
            for w in words:
                k=self._kinds(f,w)
                if len(k)==1: clear[last][k[0]]+=n
                last=w
        rows=defaultdict(Counter)
        for (facts,words),n in self.lessons.items():
            f,last,out=dict(facts),"",[]
            for w in words:
                k=self._kinds(f,w);out.append("<"+max(k,key=lambda k:(clear[last][k],k))+">" if k else w);last=w
            past,said,done=["","","",""],set(),set()
            for w,heard in zip(out+[END],words+("",)):
                asked=facts+(("word 3 back",past[-3]),("word 4 back",past[-4]),("left to say",self._left(f,said)))+tuple(sorted(self._q(done).items()))
                rows[past[-2],past[-1]][asked,w]+=n;past.append(w);said|=self.cover.get(heard,set())
                if w.startswith("<") and w!=END: done.add(w[1:-1])
        self.trees={k:self._grow([(dict(f),w,n) for (f,w),n in c.items()],self.depth) for k,c in rows.items()}
    def say(self,facts,rng=None,limit=40):
        past,out,said,done=["","","",""],[],set(),set()
        while len(out)<limit:
            nxt,_=self.options(past,dict(facts,**self._q(done)),said)
            use={w:c for w,c in nxt.items() if not w.startswith("<") or w==END or facts.get(w[1:-1]) in self.names.get(w[1:-1],{})} or {END:1}
            w=next(iter(use))
            if w==END: break
            past.append(w);out.append(self.names[w[1:-1]][facts[w[1:-1]]] if w.startswith("<") else w);said|=self.cover.get(out[-1],set())
            if w.startswith("<"): done.add(w[1:-1])
        return join(out)
full=Words.from_dict(json.load(open(sys.argv[1])));G=('chess','doom')
F={g:sorted({f for f,_ in full.lessons if dict(f)['game']==g}) for g in G}
def ok(M,g): return sum(M.say(dict(f)) in lessons.phrases(dict(f)) for f in F[g])
for name,C in(('published learner',Words),('with memory of named facts said',Said)):
    for src in(('chess',),('doom',),G):
        m=C()
        for (f,w),n in full.lessons.items():
            if dict(f)['game'] in src: m.lessons[f,w]+=n
        m.learn();print(name,'| taught',' + '.join(src),'|',{g:f'{ok(m,g)}/{len(F[g])}' for g in src})
