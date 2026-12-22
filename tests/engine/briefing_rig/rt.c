typedef unsigned int u32;
static unsigned char heap[24<<20]; static u32 top;
void *op_new(u32 n) __asm__("__Znwj"); void op_del(void*,u32) __asm__("__ZdlPvj");
void *op_new(u32 n){ u32 a=(top+15)&~15u; top=a+n; if(top>sizeof heap) *(volatile int*)0=0; return heap+a; }
void op_del(void*p,u32 n){ if((unsigned char*)p+n==heap+top) top=(unsigned char*)p-heap; }
void thr(const char*) __asm__("__ZSt20__throw_length_errorPKc"); void thr(const char*s){*(volatile int*)4=0;}
int atexit(void(*f)(void)){return 0;}
void _Unwind_Resume(void*p){*(volatile int*)8=0;} int pers(void) __asm__("___gxx_personality_v0"); int pers(void){return 0;}
void *memset(void*d,int c,u32 n){unsigned char*p=d;while(n--)*p++=c;return d;}
void *memmove(void*d,const void*s,u32 n){unsigned char*a=d;const unsigned char*b=s;if(a<b)while(n--)*a++=*b++;else while(n--)a[n]=b[n];return d;}
long lroundf(float x){return (long)(x<0?x-0.5f:x+0.5f);}
void mlog(const char*f,...) __asm__("__ZN5patch16molynx_creatures3logEPKcz"); char lastlog[256]; void mlog(const char*f,...){int i;for(i=0;f[i]&&i<255;i++)lastlog[i]=f[i];lastlog[i]=0;}
extern void (*__CTOR_LIST__[])(void); void ctors(void){for(int i=1;__CTOR_LIST__[i];i++)__CTOR_LIST__[i]();}
void *__stdcall fVA(void*a,u32 n,u32 t,u32 p){return op_new(n);} int __stdcall fVP(void*a,u32 n,u32 p,u32*o){*o=0;return 1;} int __stdcall fFI(void*a,void*b,u32 n){return 1;} void*__stdcall fGP(void){return (void*)-1;}
void*memcpy(void*d,const void*s,unsigned n){char*a=d;const char*b=s;while(n--)*a++=*b++;return d;}
