import zipfile,io,sys,re,numpy as np
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
Z='afhq.zip';O='./'  # run inside afhq/
def names():
    z=zipfile.ZipFile(Z);n=[i for i in z.namelist() if re.fullmatch(r'(?:afhq/)?(train|val)/(cat|dog|wild)/[^/]+\.(jpg|png)',i)];return sorted(n),Counter(i.split('.')[-1].lower() for i in z.namelist())
def load(ns):
    z=zipfile.ZipFile(Z);r=[]
    for n in ns:
        im=Image.open(io.BytesIO(z.read(n))).convert('L').resize((64,64),Image.LANCZOS);r.append(np.asarray(im))
    return np.stack(r)
if __name__=='__main__':
    ns,c=names();print('file kinds',c);k=[ns[i:i+150] for i in range(0,len(ns),150)]
    with ProcessPoolExecutor(16) as p:x=np.concatenate(list(p.map(load,k)))
    s=np.array([0 if '/val/' not in '/'+n else 1 for n in ns]);y=np.array([('cat','dog','wild').index(n.split('/')[-2]) for n in ns])
    np.savez(O+'gray64.npz',x=x,y=y,s=s);print(x.shape,'train',np.bincount(y[s==0]),'held back',np.bincount(y[s==1]))
    g=np.random.default_rng(3);o=Image.new('L',(12*98,6*98+10),255)
    for a in range(3):
        for i,j in enumerate(g.choice(np.where((y==a)&(s==0))[0],24,False)):o.paste(Image.fromarray(x[j]).resize((94,94),1),((i%12)*98,(2*a+i//12)*98+a*5))
    o.save(O+'photos.png')
