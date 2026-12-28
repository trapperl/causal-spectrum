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
  for(int i=0;i<n;i++){auto h=half(&r[l+1][(size_t)i*s*s],s);copy(h.begin(),h.end(),&r[l][(size_t)i*h.size()]);}}return r;};auto T=pyr(X,N),Q=pyr(dx,M);auto BL=T;for(int l=1;l<4;l++){int m=S[l-1],n=S[l];
#pragma omp parallel for
for(int i=0;i<N;i++){auto b=twice(Im(&T[l-1][(size_t)i*m*m],&T[l-1][(size_t)i*m*m]+m*m),m);copy(b.begin(),b.end(),&BL[l][(size_t)i*n*n]);}}int CAP=getenv("CAP")?atoi(getenv("CAP")):12,WB=getenv("WB")?atoi(getenv("WB")):1,WE=getenv("WE")?atoi(getenv("WE")):2;double t0=omp_get_wtime();string mode=w[1];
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
  map<int,int> from;for(int l=1;l<4;l++){int n=S[l],R=l==1?1:l==2?2:3;Im bl=twice(g,S[l-1]);Im f(n*n,0),h(n*n,0);from.clear();vector<int> own(n*n,-1);auto usedpix=[&](){map<int,int> m;for(int p:own)if(p>=0)m[p]++;return m;};vector<int> ps;for(int p=0;;p+=5){if(p+P>=n){ps.push_back(n-P);break;}ps.push_back(p);}
   vector<u8> src(1);auto place=[&](int py,int px,bool redo){ // choose a piece: its blur must match the idea, its edges must match what is already there
     u8 a1[64],mk[64],b1[64];int any=0;for(int v=0;v<P;v++)for(int u=0;u<P;u++){int p=(py+v)*n+px+u;bool edge=!redo||v<2||u<2||v>=P-2||u>=P-2;mk[v*8+u]=(h[p]&&edge)?255:0;a1[v*8+u]=f[p]&mk[v*8+u];b1[v*8+u]=bl[p];any+=mk[v*8+u]>0;}
     __m256i A0=_mm256_loadu_si256((__m256i*)a1),A1=_mm256_loadu_si256((__m256i*)(a1+32)),M0=_mm256_loadu_si256((__m256i*)mk),M1=_mm256_loadu_si256((__m256i*)(mk+32)),B0=_mm256_loadu_si256((__m256i*)b1),B1=_mm256_loadu_si256((__m256i*)(b1+32));
     auto rows=[&](const u8*b){return _mm256_set_epi64x(*(long long*)(b+3*n),*(long long*)(b+2*n),*(long long*)(b+n),*(long long*)b);};auto sum=[](__m256i z){return (U)(_mm256_extract_epi64(z,0)+_mm256_extract_epi64(z,1)+_mm256_extract_epi64(z,2)+_mm256_extract_epi64(z,3));};
     static thread_local vector<array<U,3>> cd;cd.clear();U best=~0u;auto up=usedpix();for(int j:B){auto it=up.find(j);if(it!=up.end()&&it->second*100>=CAP*n*n)continue;const u8*r=&T[l][(size_t)j*n*n],*rb=&BL[l][(size_t)j*n*n];U jb=~0u,jo=0;for(int v=max(0,py-R);v<=min(n-P,py+R);v++)for(int u=max(0,px-R);u<=min(n-P,px+R);u++){int o=v*n+u;U d=WB*sum(_mm256_add_epi64(_mm256_sad_epu8(rows(rb+o),B0),_mm256_sad_epu8(rows(rb+o+4*n),B1)));if(d>=jb)continue;d+=WE*sum(_mm256_add_epi64(_mm256_sad_epu8(_mm256_and_si256(rows(r+o),M0),A0),_mm256_sad_epu8(_mm256_and_si256(rows(r+o+4*n),M1),A1)));if(d<jb)jb=d,jo=o;}best=min(best,jb);cd.push_back({jb,(U)j,jo});}
     vector<array<U,3>> ok;for(auto&q:cd)if(q[0]<=best+best/12)ok.push_back(q);auto q=ok[z()%ok.size()];if(SC){int j=B[z()%B.size()];q={0,(U)j,(U)(py*n+px)};}const u8*r=&T[l][(size_t)q[1]*n*n+q[2]];from[q[1]]++;
     // join along the line where the two pieces agree best
     u8 take[64];memset(take,1,64);if(any&&!redo){for(int side=0;side<2;side++){int ov=0;while(ov<P&&(side?mk[ov*8+(px?P-1:0)]:mk[(P-1)*8+ov]))ov++;if(ov>=P)ov=P-1;if(ov<1)continue;int co[8][8];for(int k=0;k<P;k++)for(int o=0;o<ov;o++){int v=side?o:k,u=side?k:o;int e=abs((int)f[(py+v)*n+px+u]-r[v*n+u]);co[k][o]=e*e+(k?min({co[k-1][o],o?co[k-1][o-1]:INT_MAX,o+1<ov?co[k-1][o+1]:INT_MAX}):0);}int o=min_element(co[P-1],co[P-1]+ov)-co[P-1];for(int k=P-1;k>=0;k--){for(int t=0;t<o;t++)take[side?t*8+k:k*8+t]=0;if(k){int b=o;for(int t=max(0,o-1);t<=min(ov-1,o+1);t++)if(co[k-1][t]<co[k-1][b])b=t;o=b;}}}}
     for(int v=0;v<P;v++)for(int u=0;u<P;u++){int p=(py+v)*n+px+u;if(redo){int w4=min({v,P-1-v,u,P-1-u})+1;if(w4>=2)f[p]=r[v*n+u],own[p]=q[1];else f[p]=(f[p]+r[v*n+u]+1)/2;}else if(take[v*8+u]||!h[p])f[p]=r[v*n+u],own[p]=q[1];h[p]=1;}};
   for(int py:ps)for(int px:ps)place(py,px,false);
   // look again: erase the piece that fits worst with the idea and swap in another
   for(int rd=0;rd<RD*(int)ps.size();rd++){int py=z()%(n-P+1),px=z()%(n-P+1);U wd=0;for(int t=0;t<6;t++){int a=z()%(n-P+1),b=z()%(n-P+1);U d=0;for(int v=0;v<P;v++)for(int u=0;u<P;u++){int p=(a+v)*n+b+u;d+=abs((int)f[p]-bl[p]);}if(d>wd)wd=d,py=a,px=b;}place(py,px,true);}
   g=f;keep(g,n,l);from=usedpix();}
  srcs+=from.size();int mm=0,al=0;for(auto&p:from)mm=max(mm,p.second),al+=p.second;most+=100*mm/al;}
 ofstream(w[5],ios::binary).write((char*)out.data(),out.size());printf("imagined %d: pieces came from %ld different animals each on average, biggest share from one animal %ld%%, %.0fs\n",3*E,srcs/(3*E),most/(3*E),omp_get_wtime()-t0);}
