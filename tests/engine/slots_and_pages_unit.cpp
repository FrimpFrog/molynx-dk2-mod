#include <cstdio>
#include <cstring>
#include <string>
// clang++ -std=c++20 -I flame_patch/src tests/engine/slots_and_pages_unit.cpp flame_patch/src/patches/encyclopedia_core.cpp -o t && ./t
#include "patches/portal_slots.h"
#include "patches/portal_lures_text.h"
#include "patches/encyclopedia_core.h"
namespace lt=portal_lures_text; using namespace soles_ency;
int fails=0;
#define CHECK(c) do{ if(!(c)){++fails; printf("FAIL %d: %s\n",__LINE__,#c);} }while(0)
int main(){
  // types by table index as the running game reports them: 32..44 are the Unique ones
  auto typeAt=[](uint32_t i)->uint8_t{ int t=i+1; static const int u[]={12,7,5,10,6,9,4,11,24,3,8,22,23}; return t>=32&&t<=44?u[t-32]:t; };
  auto never=[](uint8_t t){ static const int p[]={3,4,5,6,7,10,11,12,22,23,24,45,48,49,51,52,53,54,55}; for(int x:p) if(x==t) return false; return true; };
  auto s=soles_slots::build(66,46,typeAt,never); int n[256]={}; for(auto i:s) n[typeAt(i)]++;
  CHECK(s.size()==46); for(int t:{3,4,5,6,7,10,11,12,22,23,24}) CHECK(n[t]==2); CHECK(n[45]==1);
  for(int t:{48,49,51,52,53,54,55}) CHECK(n[t]==2);
  printf("slots:"); for(auto i:s) printf(" %d",typeAt(i)); puts("");
  // the slots before the reused ones are what the installed build has
  const int was[]={1,2,3,4,5,6,7,8,10,11,12,22,23,24,12,7,5,10,6,4,11,24,3,22,23,45,47,48,49,50,51,52,53,54,55,56,57,58,59};
  for(int i=0;i<39;i++) CHECK(typeAt(s[i])==was[i]);
  CHECK(soles_slots::build(46,46,typeAt,never).empty());          // vanilla game: untouched
  auto one=soles_slots::build(47,46,typeAt,[&](uint8_t t){return t!=47&&never(t);}); int k=0; for(auto i:one) k+=typeAt(i)==47; CHECK(k==2&&one.size()==46);
  // page text
  lt::Keeper K; memset(&K,0,sizeof K); K.tiles[2]=9; K.lure[2]=9; K.tiles[6]=9; K.lure[6]=3; K.owned[7]=4; K.owned[5]=1; K.portalCreatures=5; K.portalLimit=15;
  lt::Names N; memset(&N,0,sizeof N); N.creature[7]=L"Goblin"; N.creature[5]=L"Warlock"; N.creature[49]=L"Orc"; N.room[7]=L"Training Room"; N.room[9]=L"Guard Room";
  auto e=[](int room,int need){ return lt::Entry{(uint16_t)(room|need<<8),lt::KIND_ROOM}; };
  lt::Entry g[]={e(2,0)}, w[]={e(6,0)}, o[]={e(7,25),e(9,25)};
  lt::Result r[]={lt::evaluate(7,g,1,K),lt::evaluate(5,w,1,K),lt::evaluate(49,o,2,K)};
  auto L=lt::pageLines(r,3,N,true); for(auto&l:L) printf("%d %ls\n",l.group,l.text.c_str());
  CHECK(L.size()==3); CHECK(L[0].text==L"Goblin: 4 here"); CHECK(L[1].text==L"Warlock: 1 here, room for 2 more"); CHECK(L[2].text==L"Orc: Training Room 0/25, Guard Room 0/25");
  CHECK(lt::pageTitle(K)==L"Portal Lures: 5 of 15 creatures"); K.portalCreatures=15; printf("%ls\n",lt::pageTitle(K).c_str());
  // side by side
  Entry E[20]; for(int i=0;i<20;i++){E[i].group=i>=4; strcpy(E[i].text,"x");} Row R[MAX_ROWS]; int pg;
  int nr=layout(E,19,R,MAX_ROWS,17,&pg,2,true); CHECK(pg==1); CHECK(R[17].group==1&&R[17].entry==-1); CHECK(nr==34);
  nr=layout(E,20,R,MAX_ROWS,17,&pg,2,true); CHECK(R[17].entry!=-1||R[17].group!=1||pg>=1); int seen=0; for(int i=0;i<nr;i++) seen+=R[i].entry>=0; CHECK(seen==20);
  printf("%s\n",fails?"FAILED":"all unit checks passed"); return fails;
}
