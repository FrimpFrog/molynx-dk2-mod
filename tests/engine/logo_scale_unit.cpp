#include "patches/logo_scale.h"
#include <cassert>
#include <cstdio>
int main(){ using namespace soles_logo; std::vector<uint32_t> s(327*190),d;
 for(auto H:{480,600,720,768,1024,1080,1200,1440,2160}){int h=H*22/100,w=h*327/190; d.assign(w*h+2,0xDEADBEEF);
  for(auto&p:s)p=0xFF336699; resample((uint8_t*)s.data(),327,190,327*4,d.data(),w,h);
  assert(d[w*h]==0xDEADBEEF); uint32_t m=d[(size_t)(h/2)*w+w/2]; assert(m==0xFF336699);
  for(auto&p:s)p=0; resample((uint8_t*)s.data(),327,190,327*4,d.data(),w,h); for(int i=0;i<w*h;i++)assert(d[i]==0);
  int box=472*H/1920; printf("%4d: logo %dx%d, box %d, spare %d\n",H,w,h,box,box-h); assert(h<=box);}
 puts("ok"); }
