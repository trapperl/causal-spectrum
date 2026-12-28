// Pieces that can stand in for each other. Whole numbers only.
// Recognize: which animal's pieces could stand in at every place? Imagine: swap pieces, blurry to sharp, until neighbours agree.
// ./faces name NDEV | ./faces imagine EACH ROUNDS SCRAMBLE OUT
#include <bits/stdc++.h>
#include <immintrin.h>
#include <omp.h>
using namespace std;typedef uint8_t u8;typedef uint64_t u64;typedef uint32_t U;
struct Rng{u64 s;u64 operator()(){u64 z=(s+=0x9E3779B97F4A7C15ull);z=(z^(z>>30))*0xBF58476D1CE4E5B9ull;z=(z^(z>>27))*0x94D049BB133111EBull;return z^(z>>31);}};
vector<u8> rd(string f){ifstream h(f,ios::binary);return vector<u8>((istreambuf_iterator<char>(h)),{});}
typedef vector<u8> Im;Im half(const u8*a,int n){Im b(n*n/4);for(int y=0;y<n/2;y++)for(int x=0;x<n/2;x++)b[y*n/2+x]=(a[2*y*n+2*x]+a[2*y*n+2*x+1]+a[2*y*n+n+2*x]+a[2*y*n+n+2*x+1]+2)/4;return b;}
Im twice(const Im&a,int n){Im b(4*n*n);auto at=[&](int y,int x){return (int)a[min(n-1,max(0,y))*n+min(n-1,max(0,x))];};for(int y=0;y<2*n;y++)for(int x=0;x<2*n;x++){int Y=y/2,X=x/2,dy=y&1?1:-1,dx=x&1?1:-1;b[y*2*n+x]=(9*at(Y,X)+3*at(Y+dy,X)+3*at(Y,X+dx)+at(Y+dy,X+dx)+8)/16;}return b;}
const int S[4]={8,16,32,64};const int P=8; // a piece is 8x8, in rows of 8 bytes
inline U sad(const u8*a,const u8*b,int n,U stop){U t=0;for(int y=0;y<P;y+=4){__m256i p=_mm256_set_epi64x(*(long long*)(a+(y+3)*n),*(long long*)(a+(y+2)*n),*(long long*)(a+(y+1)*n),*(long long*)(a+y*n)),q=_mm256_set_epi64x(*(long long*)(b+(y+3)*n),*(long long*)(b+(y+2)*n),*(long long*)(b+(y+1)*n),*(long long*)(b+y*n));__m256i z=_mm256_sad_epu8(p,q);t+=_mm256_extract_epi64(z,0)+_mm256_extract_epi64(z,1)+_mm256_extract_epi64(z,2)+_mm256_extract_epi64(z,3);if(t>=stop)return t;}return t;}
int main(int c,char**w){auto X=rd("train.x"),y=rd("train.y"),dx=rd("dev.x"),dy=rd("dev.y");int N=y.size(),M=dy.size();auto pyr=[&](const Im&x,int n){vector<Im> r(4);r[3]=x;for(int l=2;l>=0;l--){int s=S[l+1];r[l].resize((size_t)n*S[l]*S[l]);
  #pragma omp parallel for
  for(int i=0;i<n;i++){auto h=half(&r[l+1][(size_t)i*s*s],s);copy(h.begin(),h.end(),&r[l][(size_t)i*h.size()]);}}return r;};auto T=pyr(X,N),Q=pyr(dx,M);double t0=omp_get_wtime();string mode=w[1];
 if(mode=="name"){M=min(M,atoi(w[2]));for(int l=1;l<4;l++){int n=S[l],st=l==3?8:4,R=1;vector<array<long,3>> sc(M);int right=0,cm[3][3]={};
  #pragma omp parallel for schedule(dynamic) reduction(+:right)
  for(int i=0;i<M;i++){const u8*q=&Q[l][(size_t)i*n*n];array<long,3> t{0,0,0};for(int py=0;py+P<=n;py+=st)for(int px=0;px+P<=n;px+=st){U b[3]={99999,99999,99999};for(int j=0;j<N;j++){int a=y[j];const u8*r=&T[l][(size_t)j*n*n];for(int v=max(0,py-R);v<=min(n-P,py+R);v++)for(int u=max(0,px-R);u<=min(n-P,px+R);u++)b[a]=min(b[a],sad(q+py*n+px,r+v*n+u,n,b[a]));}for(int a=0;a<3;a++)t[a]+=b[a];}int m=min_element(t.begin(),t.end())-t.begin();right+=m==dy[i];
   #pragma omp atomic
   cm[dy[i]][m]++;}
  printf("size %d: named %d of %d  (cat %d/%d dog %d/%d wild %d/%d) %.0fs\n",n,right,M,cm[0][0],cm[0][0]+cm[0][1]+cm[0][2],cm[1][1],cm[1][0]+cm[1][1]+cm[1][2],cm[2][2],cm[2][0]+cm[2][1]+cm[2][2],omp_get_wtime()-t0);fflush(stdout);}return 0;}
 int E=atoi(w[2]),RD=atoi(w[3]),SC=atoi(w[4]);vector<int> by[3];for(int i=0;i<N;i++)by[y[i]].push_back(i);vector<u8> out((size_t)3*E*4*4096);long srcs=0,most=0;
 #pragma omp parallel for collapse(2) schedule(dynamic) reduction(+:srcs,most)
 for(int a=0;a<3;a++)for(int e=0;e<E;e++){Rng z{(u64)a*1000+e+77};auto&B=by[a];
  // the vaguest idea, 8x8: four quarters from different animals, each chosen because it fits what is already there
  Im g(64,0);vector<u8> have(64,0);int qx[4]={0,3,0,3},qy[4]={0,0,3,3};for(int k=0;k<4;k++){vector<pair<U,int>> f;for(int j:B){const u8*r=&T[0][(size_t)j*64];U d=0;for(int v=0;v<5;v++)for(int u=0;u<5;u++){int p=(qy[k]+v)*8+qx[k]+u;if(have[p])d+=abs(r[p]-g[p]);}f.push_back({d,j});}size_t top=k?12:f.size();if(k)partial_sort(f.begin(),f.begin()+top,f.end());int j=f[z()%top].second;if(SC)j=B[z()%B.size()];const u8*r=&T[0][(size_t)j*64];for(int v=0;v<5;v++)for(int u=0;u<5;u++){int p=(qy[k]+v)*8+qx[k]+u;g[p]=have[p]?(g[p]+r[p]+1)/2:r[p];have[p]=1;}}
  auto keep=[&](const Im&g,int n,int st){for(int v=0;v<64;v++)for(int u=0;u<64;u++)out[((size_t)(a*E+e)*4+st)*4096+v*64+u]=g[(v*n/64)*n+u*n/64];};keep(g,8,0);
  map<int,int> from;for(int l=1;l<4;l++){int n=S[l],st=l==3?2:2,R=l;g=twice(g,S[l-1]);for(int rd=0;rd<RD;rd++){vector<int> s(n*n,0),m(n*n,0);from.clear();for(int py=0;py+P<=n;py+=st)for(int px=0;px+P<=n;px+=st){U b=~0u;const u8*bp=0;int bj=0;int stepj=1;for(size_t q=0;q<B.size();q+=stepj){int j=B[q];const u8*r=&T[l][(size_t)j*n*n];for(int v=max(0,py-R);v<=min(n-P,py+R);v++)for(int u=max(0,px-R);u<=min(n-P,px+R);u++){U d=sad(&g[py*n+px],r+v*n+u,n,b);if(d<b)b=d,bp=r+v*n+u,bj=j;}}
      if(SC){bj=B[z()%B.size()];bp=&T[l][(size_t)bj*n*n]+py*n+px;b=1000;}from[bj]++;for(int v=0;v<P;v++)for(int u=0;u<P;u++){int wt=min({v+1,P-v,u+1,P-u});s[(py+v)*n+px+u]+=wt*bp[v*n+u];m[(py+v)*n+px+u]+=wt;}}
     for(int i=0;i<n*n;i++)g[i]=(s[i]+m[i]/2)/m[i];}keep(g,n,l);}
  srcs+=from.size();int mm=0,al=0;for(auto&p:from)mm=max(mm,p.second),al+=p.second;most+=100*mm/al;}
 ofstream(w[5],ios::binary).write((char*)out.data(),out.size());printf("imagined %d: pieces came from %ld different animals each on average, biggest share from one animal %ld%%, %.0fs\n",3*E,srcs/(3*E),most/(3*E),omp_get_wtime()-t0);}
