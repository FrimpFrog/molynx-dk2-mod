#include "lobby_pool.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <map>
int main(int n,char**a){ // order of the lobby's rows: every type a Portal can bring
 const uint8_t T[]={3,4,5,6,7,10,11,12,22,23,24,45,48,49,51,52,53,54,55}; const int N=sizeof T; std::map<int,int> hist; int bad=0,maps=0,empty=0,oldNone=0;
 for(int k=1;k<n;++k){ std::ifstream f(a[k],std::ios::binary); std::string b((std::istreambuf_iterator<char>(f)),{});
  uint8_t rows[5*N]{}; std::vector<bool> m(N,false);
  for(size_t p=40;p+16<=b.size();p+=16){int e[4];memcpy(e,&b[p],16); if(e[0]==1&&e[3]==3) for(int i=0;i<N;++i) if(T[i]==(uint8_t)e[1]){rows[5*i+1]=(uint8_t)e[2];m[i]=true;}}
  uint8_t before[5*N]; memcpy(before,rows,sizeof rows); int old=0; for(int i=13;i<N;++i) old+=before[5*i+1]!=0; oldNone+=old==0;
  int got=soles_pool::fill(T,rows,N,m); ++maps; if(!got) {++empty;}
  for(int i=0;i<N;++i){ if(m[i]&&rows[5*i+1]!=before[5*i+1]) ++bad; if(T[i]<47&&rows[5*i+1]!=before[5*i+1])++bad; if(!m[i]&&T[i]>=47&&got&&!rows[5*i+1])++bad; if(rows[5*i]||rows[5*i+2])++bad;}
  if(got) hist[rows[5*13+1]]++; }
 printf("%d maps, %d had none of the six newer creatures, %d left as they are, wrong rows: %d\n",maps,oldNone,empty,bad); for(auto&h:hist)printf("  %d each: %d maps\n",h.first,h.second);
 // a map that says 0 on purpose
 uint8_t t[]={7,5,48,49},r[20]{}; r[1]=30;r[6]=10; std::vector<bool> m{true,true,true,false}; soles_pool::fill(t,r,4,m); printf("explicit 0 stays %d, unmentioned becomes %d\n",r[11],r[16]);
}
