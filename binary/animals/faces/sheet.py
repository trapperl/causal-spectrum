import numpy as np,sys
from PIL import Image,ImageDraw,ImageFont
f,out,E,mode=sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4];a=np.fromfile(f,np.uint8).reshape(3,E,4,64,64);F=ImageFont.load_default(size=20)
if mode=='steps':
    o=Image.new('L',(70+2*4*122+20,40+6*122),255);d=ImageDraw.Draw(o)
    for r in range(6):
        d.text((6,90+r*122),('cat','dog','wild')[r//2],fill=0,font=F)
        for s in range(2):
            d.text((72+s*508,8),'blurry  ->  sharp',fill=0,font=F)
            for t in range(4):o.paste(Image.fromarray(a[r//2,r%2*2+s,t]).resize((118,118),1),(70+s*508+t*122,40+r*122))
else:
    W=8;R=E//W;o=Image.new('L',(70+W*132,3*R*132),255);d=ImageDraw.Draw(o)
    for k in range(3):
        d.text((6,k*R*132+55),('cat','dog','wild')[k],fill=0,font=F)
        for i in range(E):o.paste(Image.fromarray(a[k,i,3]).resize((128,128),1),(70+i%W*132,(k*R+i//W)*132))
o.save(out)
