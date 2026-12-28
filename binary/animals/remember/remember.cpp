// A memory made only of "what can happen next here". Whole numbers, no gradients, no stored photos.
// Two situations are the same state when swapping one for the other does not change what happens next.
//   conflict seen  -> split the state by a question about the picture so far
//   no conflict    -> merge the states, so what is learned in one place is known in the other
// A picture is told from one gray dot to 2x2, 4x4 ... 64x64. Every decision may look at the whole blurrier picture and all finer dots decided so far.
//   ./remember learn MEM TREES SAMPLES SCRAMBLE      ./remember name MEM FILE N      ./remember imagine MEM EACH SHARP OUT
#include <bits/stdc++.h>
#include <omp.h>
using namespace std;typedef uint8_t u8;typedef uint32_t U;typedef int64_t I;typedef uint64_t u64;typedef int16_t s16;
const int L=6,Q=15,C=3,OFF[7]={0,1,5,21,85,341,1365},PY=5461;
const int EDGE[14]={-58,-38,-25,-16,-10,-5,-2,2,5,10,16,25,38,58};
U lgr(u64 n){int e=63-__builtin_clzll(n);unsigned __int128 m=((unsigned __int128)n<<62)>>e;U r=e<<10;for(int b=9;b>=0;b--){m=(m*m)>>62;if(m>>63){m>>=1;r|=1u<<b;}}return r;}
struct Rng{u64 s;u64 operator()(){u64 z=(s+=0x9E3779B97F4A7C15ull);z=(z^(z>>30))*0xBF58476D1CE4E5B9ull;z=(z^(z>>27))*0x94D049BB133111EBull;return z^(z>>31);}};
vector<I> H1,HQ; // running sums of logs: exact evidence for "one shared behaviour"
void tables(size_t n){H1.assign(n+2,0);HQ.assign(n+2,0);for(size_t i=0;i<=n;i++){H1[i+1]=H1[i]+lgr(2*i+1);HQ[i+1]=HQ[i]+lgr(2*i+Q);}}
typedef array<U,C*Q> Cnt;
I ev(const Cnt&n){I sep=0,all=0;U T=0;U s[Q]={};for(int c=0;c<C;c++){U t=0;for(int q=0;q<Q;q++){U v=n[c*Q+q];sep+=H1[v];t+=v;s[q]+=v;}sep-=HQ[t];T+=t;}for(int q=0;q<Q;q++)all+=H1[s[q]];all-=HQ[T];return max(sep,all)-1024;}
struct Ref{int8_t kind,lev,dy,dx;};struct Ask{Ref a,b;s16 t;};
struct Node{Ask q;int l,r;}; // l<0 : state ~l
struct Tree{vector<Node> n;vector<array<uint16_t,C*Q>> st;int root;};
// what is known at a fine dot right now: the dot if decided, otherwise its blurrier parent
inline int known(const u8*p,int l,int py,int px,int k,int y,int x){int n=1<<l;y=y<0?0:y>=n?n-1:y;x=x<0?0:x>=n?n-1:x;int a=y>>1,b=x>>1,j=(y&1)*2+(x&1);return a<py||(a==py&&(b<px||(b==px&&j<k)))?p[OFF[l]+y*n+x]:p[OFF[l-1]+a*(n/2)+b];}
inline int look(const u8*p,int l,int py,int px,int k,const Ref&r,int pr){int y=2*py+(k>>1),x=2*px+(k&1),n=1<<l;switch(r.kind){
 case 0:return pr; case 1:return known(p,l,py,px,k,y+r.dy,x+r.dx); case 2:return known(p,l,py,px,k,y+r.dy,n-1-x+r.dx);
 case 3:{int m=1<<r.lev,s=l-r.lev;int a=min(m-1,max(0,(y>>s)+r.dy)),b=min(m-1,max(0,(x>>s)+r.dx));return p[OFF[r.lev]+a*m+b];}
 case 4:return p[OFF[r.lev]+(r.dy<<r.lev)+r.dx]; case 5:return y*4; case 6:return x*4;} return 0;}
inline int guess(const u8*p,int l,int py,int px,int k){int m=1<<(l-1);const u8*c=p+OFF[l-1];int a=min(m-1,max(0,py+(k>>1?1:-1))),b=min(m-1,max(0,px+(k&1?1:-1)));return(9*c[py*m+px]+3*c[a*m+px]+3*c[py*m+b]+c[a*m+b]+8)>>4;}
inline int val(const u8*p,int l,int py,int px,int k,const Ask&q,int pr){return look(p,l,py,px,k,q.a,pr)-((q.a.kind>=5)?0:look(p,l,py,px,k,q.b,pr));}
inline int sym(int d){int s=0;while(s<14&&d>=EDGE[s])s++;return s;}
Ask ask(Rng&z,int l){auto ref=[&](bool first){Ref r{0,0,0,0};int u=z()%16;if(u<1&&first){r.kind=5+z()%2;return r;}if(u<3&&!first)return r;int R=z()%3==0?6:2;
  if(u<8){r.kind=1;r.dy=(int)(z()%(2*R+1))-R;r.dx=(int)(z()%(2*R+1))-R;}else if(u<10){r.kind=2;r.dy=(int)(z()%5)-2;r.dx=(int)(z()%5)-2;}
  else if(u<13||l<2){r.kind=3;r.lev=z()%l;r.dy=(int)(z()%5)-2;r.dx=(int)(z()%5)-2;}else{r.kind=4;r.lev=min<int>(l-1,1+z()%3);r.dy=z()%(1<<r.lev);r.dx=z()%(1<<r.lev);}return r;};return Ask{ref(true),ref(false),0};}
struct Smp{U i;uint16_t c;u8 s,y;}; // photo, cell, what happened, name
void pyr(const u8*im,u8*p,bool flip){for(int y=0;y<64;y++)for(int x=0;x<64;x++)p[OFF[6]+y*64+x]=im[y*64+(flip?63-x:x)];for(int l=5;l>=0;l--){int n=1<<l;for(int y=0;y<n;y++)for(int x=0;x<n;x++){const u8*q=p+OFF[l+1]+2*y*2*n+2*x;p[OFF[l]+y*n+x]=(q[0]+q[1]+q[2*n]+q[2*n+1]+2)>>2;}}}
vector<u8> rd(const string&f){FILE*h=fopen(f.c_str(),"rb");if(!h){printf("cannot open %s\n",f.c_str());exit(1);}fseek(h,0,2);long n=ftell(h);rewind(h);vector<u8>b(n);if(fread(b.data(),1,n,h)!=(size_t)n)exit(1);fclose(h);return b;}
Tree grow(const vector<u8>&P,const vector<u8>&nm,int l,int k,size_t want,int SC,u64 seed,long&splits,long&merges){Rng z{seed};size_t N=nm.size();int m=1<<(l-1);size_t all=N*m*m;vector<Smp> S;
 auto add=[&](size_t e){U i=e/(m*m),c=e%(m*m);const u8*p=&P[(size_t)i*PY];int py=c/m,px=c%m;S.push_back({i,(uint16_t)c,(u8)sym(p[OFF[l]+(2*py+(k>>1))*2*m+2*px+(k&1)]-guess(p,l,py,px,k)),nm[i]});};
 if(all<=want)for(size_t e=0;e<all;e++)add(e);else for(size_t e=0;e<want;e++)add(z()%all);
 Tree T;struct F{vector<U> v;Cnt n;vector<int*> dummy;};struct Fr{vector<U> v;Cnt n;vector<pair<int,int>> in;};vector<Fr> fr(1),nx;fr[0].n.fill(0);for(U i=0;i<S.size();i++)fr[0].v.push_back(i),fr[0].n[S[i].y*Q+S[i].s]++;fr[0].in={{-1,0}};
 vector<Fr> done;auto V=[&](const Smp&s,const Ask&q){const u8*p=&P[(size_t)s.i*PY];int py=s.c/m,px=s.c%m;return val(p,l,py,px,k,q,guess(p,l,py,px,k));};
 // merge every pair of states that evidence says are swappable
 auto merge=[&](vector<Fr>&f,int W,int rounds){for(int rd=0;rd<rounds&&f.size()>1;rd++){int K=f.size();vector<pair<I,int>> o(K);for(int i=0;i<K;i++){I a=0,b=0;for(int c=0;c<C*Q;c++)a+=(I)f[i].n[c]*(c%Q),b+=f[i].n[c];o[i]={a*4096/max<I>(1,b),i};}sort(o.begin(),o.end());vector<I> e(K);for(int i=0;i<K;i++)e[i]=ev(f[i].n);
   vector<array<I,3>> pr;for(int a=0;a<K;a++){I bg=0;int bj=-1;for(int b=a+1;b<min(K,a+W);b++){Cnt t;auto&A=f[o[a].second].n;auto&B=f[o[b].second].n;for(int c=0;c<C*Q;c++)t[c]=A[c]+B[c];I g=ev(t)-e[o[a].second]-e[o[b].second];if(g>bg)bg=g,bj=o[b].second;}if(bj>=0)pr.push_back({-bg,o[a].second,bj});}
   if(pr.empty())break;sort(pr.begin(),pr.end());vector<char> us(K,0),gone(K,0);long mg=0;for(auto&q:pr){int a=q[1],b=q[2];if(us[a]||us[b])continue;if(SC){for(int t=0;t<50;t++){b=z()%K;if(b!=a&&!us[b])break;}if(b==a||us[b])continue;}us[a]=us[b]=1;gone[b]=1;auto&A=f[a];auto&B=f[b];A.v.insert(A.v.end(),B.v.begin(),B.v.end());for(int c=0;c<C*Q;c++)A.n[c]+=B.n[c];A.in.insert(A.in.end(),B.in.begin(),B.in.end());B=Fr();mg++;}
   merges+=mg;vector<Fr> g;for(int i=0;i<K;i++)if(!gone[i])g.push_back(move(f[i]));f.swap(g);if(mg*50<K)break;}};
 auto link=[&](Fr&f,int id){for(auto&p:f.in){if(p.first<0)T.root=id;else if(p.second)T.n[p.first].r=id;else T.n[p.first].l=id;}};
 for(int dep=0;dep<48&&!fr.empty();dep++){nx.clear();for(auto&f:fr){size_t n=f.v.size();bool ok=false;Ask bq{};if(n>=24){size_t M=min<size_t>(n,3000);for(size_t i=0;i<M;i++)swap(f.v[i],f.v[i+z()%(n-i)]);Cnt all;all.fill(0);for(size_t i=0;i<M;i++)all[S[f.v[i]].y*Q+S[f.v[i]].s]++;I base=ev(all),bg=INT64_MIN;s16 vs[3000];
    for(int t=0;t<96;t++){Ask q=ask(z,l);for(size_t i=0;i<M;i++)vs[i]=V(S[f.v[i]],q);for(int h=0;h<3;h++){int th=vs[z()%M];Cnt a;a.fill(0);U na=0;for(size_t i=0;i<M;i++)if(vs[i]>th){auto&s=S[f.v[i]];a[s.y*Q+s.s]++;na++;}if(na<8||na+8>M)continue;Cnt b;for(int c=0;c<C*Q;c++)b[c]=all[c]-a[c];I g=ev(a)+ev(b)-base;if(g>bg)bg=g,bq=q,bq.t=th;}}
    if(bg>INT64_MIN){Fr a,b;a.n.fill(0);b.n.fill(0);for(U i:f.v){auto&s=S[i];Fr&w=V(s,bq)>bq.t?b:a;w.v.push_back(i);w.n[s.y*Q+s.s]++;}if(ev(a.n)+ev(b.n)-ev(f.n)>8*1024){ok=true;splits++;int id=T.n.size();T.n.push_back({bq,0,0});link(f,id);a.in={{id,0}};b.in={{id,1}};nx.push_back(move(a));nx.push_back(move(b));}}}
   if(!ok)done.push_back(move(f));}
  merge(nx,64,4);fr.swap(nx);}
 for(auto&f:fr)done.push_back(move(f));merge(done,200,12);
 for(auto&f:done){array<uint16_t,C*Q> r;U s[Q]={},tt=0;for(int c=0;c<C*Q;c++)s[c%Q]+=f.n[c],tt+=f.n[c];for(int c=0;c<C;c++){U t=0;for(int q=0;q<Q;q++)t+=f.n[c*Q+q];for(int q=0;q<Q;q++){u64 D=(u64)(4*tt+Q);u64 num=(u64)f.n[c*Q+q]*D+8*(u64)(4*s[q]+1),den=(u64)(t+8)*D;r[c*Q+q]=min<U>(65535,lgr(den)-lgr(num));}}link(f,~(int)T.st.size());T.st.push_back(r);}
 return T;}
struct Mem{int T;U base[C][64];int mid[L+1][3][Q];vector<Tree> t;Tree&at(int l,int k,int j){return t[((l-1)*3+k)*T+j];}};
void save(Mem&M,const char*f){FILE*h=fopen(f,"wb");fwrite(&M.T,4,1,h);fwrite(M.base,1,sizeof M.base,h);fwrite(M.mid,1,sizeof M.mid,h);for(auto&t:M.t){int a[3]={(int)t.n.size(),(int)t.st.size(),t.root};fwrite(a,4,3,h);fwrite(t.n.data(),sizeof(Node),a[0],h);fwrite(t.st.data(),2*C*Q,a[1],h);}fclose(h);}
#define R(p,n) if(fread(p,1,n,h)!=(size_t)(n))exit(2)
void load(Mem&M,const char*f){FILE*h=fopen(f,"rb");if(!h)exit(3);R(&M.T,4);R(M.base,sizeof M.base);R(M.mid,sizeof M.mid);M.t.resize(L*3*M.T);for(auto&t:M.t){int a[3];R(a,12);t.n.resize(a[0]);t.st.resize(a[1]);t.root=a[2];R(t.n.data(),sizeof(Node)*a[0]);R(t.st.data(),2*C*Q*(size_t)a[1]);}fclose(h);}
// what the memory expects next: the trees' answers averaged
inline void expect(Mem&M,const u8*p,int l,int py,int px,int k,int pr,I*o){for(int c=0;c<C*Q;c++)o[c]=0;for(int j=0;j<M.T;j++){Tree&t=M.at(l,k,j);int i=t.root;while(i>=0){Node&n=t.n[i];i=val(p,l,py,px,k,n.q,pr)>n.q.t?n.r:n.l;}auto&s=t.st[~i];for(int c=0;c<C*Q;c++)o[c]+=s[c];}}
int main(int c,char**w){string mode=w[1];double t0=omp_get_wtime();
 if(mode=="learn"){int T=atoi(w[3]);size_t want=atol(w[4]);int SC=atoi(w[5]);auto x=rd("../faces/train.x"),y=rd("../faces/train.y");size_t N=y.size();vector<u8> P(2*N*PY),nm(2*N);
  #pragma omp parallel for
  for(size_t i=0;i<2*N;i++){pyr(&x[(i/2)*4096],&P[i*PY],i&1);nm[i]=y[i/2];}
  tables(max(want,2*N*4)+10);Mem M;M.T=T;memset(M.base,0,sizeof M.base);for(size_t i=0;i<2*N;i++)M.base[nm[i]][P[i*PY]>>2]++;M.t.resize(L*3*T);
  for(int l=1;l<=L;l++)for(int k=0;k<3;k++){I s[Q]={},n[Q]={};int m=1<<(l-1);for(size_t i=0;i<2*N;i+=(l>4?7:1))for(int a=0;a<m*m;a++){const u8*p=&P[i*PY];int g=guess(p,l,a/m,a%m,k),d=p[OFF[l]+(2*(a/m)+(k>>1))*2*m+2*(a%m)+(k&1)]-g;s[sym(d)]+=d;n[sym(d)]++;}for(int q=0;q<Q;q++)M.mid[l][k][q]=n[q]?s[q]/n[q]:q<7?EDGE[q]:EDGE[q-1];}
  long sp=0,mg=0;
  #pragma omp parallel for schedule(dynamic,1) reduction(+:sp,mg)
  for(int e=L*3*T-1;e>=0;e--){int l=e/T/3+1,k=e/T%3;long a=0,b=0;M.t[e]=grow(P,nm,l,k,want,SC,e*7919+31,a,b);sp+=a;mg+=b;}
  save(M,w[2]);long st=0;for(auto&t:M.t)st+=t.st.size();printf("learned from %zu photos (and mirrors): %ld splits on conflict, %ld merges of swappable states, %ld states kept, scrambled=%d, memory %.1f MB, photos %.1f MB, %.0fs\n",N,sp,mg,st,SC,filesystem::file_size(w[2])/1e6,N*4096/1e6,omp_get_wtime()-t0);}
 if(mode=="name"){Mem M;load(M,w[2]);string f=w[3];auto x=rd(f+".x"),y=rd(f+".y");int N=min<int>(atoi(w[4]),y.size());vector<array<I,(L+1)*C>> s(N);
  #pragma omp parallel for schedule(dynamic,4)
  for(int i=0;i<N;i++){vector<u8> p(PY);pyr(&x[(size_t)i*4096],p.data(),false);s[i].fill(0);for(int l=1;l<=L;l++){int m=1<<(l-1);for(int a=0;a<m*m;a++)for(int k=0;k<3;k++){I o[C*Q];int pr=guess(p.data(),l,a/m,a%m,k);expect(M,p.data(),l,a/m,a%m,k,pr,o);int q=sym(p[OFF[l]+(2*(a/m)+(k>>1))*2*m+2*(a%m)+(k&1)]-pr);for(int c=0;c<C;c++)s[i][l*C+c]+=o[c*Q+q]/M.T;}}}
  for(int l=1;l<=L;l++){int ok=0,al=0,cc[C]={},n[C]={};I bits=0;for(int i=0;i<N;i++){int b=0,d=0;I cu[C]={};for(int c=0;c<C;c++)for(int j=1;j<=l;j++)cu[c]+=s[i][j*C+c];for(int c=1;c<C;c++){if(s[i][l*C+c]<s[i][l*C+b])b=c;if(cu[c]<cu[d])d=c;}al+=b==y[i];ok+=d==y[i];n[y[i]]++;cc[y[i]]+=d==y[i];bits+=s[i][l*C+y[i]];}
   printf("up to %2dx%-2d: named %d of %d (cat %d/%d dog %d/%d wild %d/%d), this size alone %d, surprise %.3f bits a dot\n",1<<l,1<<l,ok,N,cc[0],n[0],cc[1],n[1],cc[2],n[2],al,bits/1024./N/(3<<(2*l-2)));}printf("%.0fs\n",omp_get_wtime()-t0);}
 if(mode=="imagine"){Mem M;load(M,w[2]);int E=atoi(w[3]),SH=atoi(w[4]);vector<u8> out((size_t)C*E*4*4096);vector<u64> ex(16*1024);for(int x=0;x<16*1024;x++){u64 lo=0,hi=1ull<<32;while(lo<hi){u64 m=(lo+hi+1)/2;if((I)lgr(m)<=32*1024-x)lo=m;else hi=m-1;}ex[x]=lo;}
  #pragma omp parallel for schedule(dynamic) collapse(2)
  for(int a=0;a<C;a++)for(int e=0;e<E;e++){Rng z{(u64)a*100003+e*17+777};vector<u8> p(PY,0);U tt=0;for(int i=0;i<64;i++)tt+=M.base[a][i];U h=z()%tt;int i=0;while(h>=M.base[a][i])h-=M.base[a][i++];p[0]=i*4+2;
   for(int l=1;l<=L;l++){int m=1<<(l-1);for(int g=0;g<m*m;g++){int py=g/m,px=g%m,mean=p[OFF[l-1]+g],left=4*mean;for(int k=0;k<4;k++){int v;if(k<3){I o[C*Q];int pr=guess(p.data(),l,py,px,k);expect(M,p.data(),l,py,px,k,pr,o);I mn=INT64_MAX;for(int q=0;q<Q;q++){o[a*Q+q]=o[a*Q+q]*SH/(16*M.T);mn=min(mn,o[a*Q+q]);}u64 t=0;for(int q=0;q<Q;q++)t+=ex[min<I>(16*1024-1,o[a*Q+q]-mn)];u64 r=z()%t;int q=0;for(;;q++){u64 u=ex[min<I>(16*1024-1,o[a*Q+q]-mn)];if(r<u)break;r-=u;}v=pr+M.mid[l][k][q];}else v=left;v=min(255,max(0,v));left-=v;p[OFF[l]+(2*py+(k>>1))*2*m+2*px+(k&1)]=v;}}
    if(l>=3){int n=1<<l;u8*o=&out[((size_t)(a*E+e)*4+l-3)*4096];for(int y=0;y<64;y++)for(int x=0;x<64;x++)o[y*64+x]=p[OFF[l]+(y*n/64)*n+x*n/64];}}}
  FILE*f=fopen(w[5],"wb");fwrite(out.data(),1,out.size(),f);fclose(f);printf("imagined %d from memory alone, %.1fs\n",C*E,omp_get_wtime()-t0);}}
