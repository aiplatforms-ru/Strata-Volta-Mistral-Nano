#include "ncx_vision_cpu.hpp"
#include "gemm.cuh"
#include "narrow.cuh"
#include "math.cuh"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <cstring>
static thread_local void* offered=nullptr;
static thread_local size_t offered_bytes=0;
void vision70_offer(void* data,size_t n){offered=data;offered_bytes=n;}
namespace cold {
using namespace ncxv;
constexpr int Mi=1024*1024;
#define CK(x) do{int r_=(int)(x);if(r_){fprintf(stderr,"[vision70] error %d at %d\n",r_,__LINE__);return false;}}while(0)
struct Gpu {
 float* mem=nullptr;
 int bytes=0;
 std::unique_ptr<unsigned char[]> saved;
 ~Gpu(){
   if(!mem)return;
   if(!saved){cudaFree(mem);return;}
   // Restore even on early return or exception. Never continue with a stale expert.
   if(cudaDeviceSynchronize()!=cudaSuccess ||
      cudaMemcpy(mem,saved.get(),bytes,cudaMemcpyHostToDevice)!=cudaSuccess ||
      cudaDeviceSynchronize()!=cudaSuccess){
     fprintf(stderr,"[vision70] fatal: staging restore failed\n");std::abort();
   }
   if(getenv("NCXV_CHECK_RESTORE")){
     unsigned char block[65536];
     for(int off=0;off<bytes;off+=sizeof block)
       if(cudaMemcpy(block,(unsigned char*)mem+off,sizeof block,cudaMemcpyDeviceToHost)!=cudaSuccess ||
          memcmp(block,saved.get()+off,sizeof block)!=0)std::abort();
     fprintf(stderr,"[vision70] verified staging restore %d MiB\n",bytes/Mi);
   }
 }
 bool init(){
   int dev=0;CK(cudaGetDevice(&dev));cudaDeviceProp p{};CK(cudaGetDeviceProperties(&p,dev));
   if(p.major!=7||p.minor!=0)return false;
   size_t avail=0,total=0;CK(cudaMemGetInfo(&avail,&total));
   int cap=260;
   if(auto env=getenv("NCXV_GPU_MIB"))cap=std::min(cap,atoi(env));
   if(cap<128)return false;
   int lim=std::min(cap,int(avail/Mi)-32);
   // Normal cudaMalloc when there is headroom. Otherwise save and restore
   // the exact staging bytes, without permanently evicting any experts.
   if(lim<cap && offered && offered_bytes>=size_t(cap)*Mi){
     std::unique_ptr<unsigned char[]> tmp(new(std::nothrow) unsigned char[size_t(cap)*Mi]);
     if(tmp){
       CK(cudaDeviceSynchronize());
       CK(cudaMemcpy(tmp.get(),offered,size_t(cap)*Mi,cudaMemcpyDeviceToHost));
       saved=std::move(tmp);mem=(float*)offered;lim=cap;
     }
   }
   if(!mem){
   if(auto env=getenv("NCXV_GPU_MIB"))lim=std::min(lim,atoi(env));
   if(lim<128)return false;
   CK(cudaMemGetInfo(&avail,&total));lim=std::min(lim,int(avail/Mi)-24);
   for(;lim>=128;lim-=16){
     cudaError_t r=cudaMalloc(&mem,size_t(lim)*Mi);
     if(!r)break;
     cudaGetLastError();
     if(r!=cudaErrorMemoryAllocation)return false;
   }
   if(!mem)return false;
   }
   bytes=lim*Mi;
   double t[32];for(int i=0;i<32;i++)t[i]=exp2(i/32.);
   CK(cudaMemcpyToSymbol(lut,t,sizeof(t)));
   fprintf(stderr,"[vision70] scratch %d MiB, free before %zu MiB, source=%s\n",lim,avail/Mi,saved?"expert-staging":"cudaMalloc");
   return true;
 }
 static int rawsize(int k,int n){return (k*n/4)+(k*n/64);}
 static void tr(const float *a,float*b,int n,int d,const float* add=nullptr){
   trans<false><<<dim3((d+31)/32,(n+31)/32),dim3(32,8)>>>(a,b,n,d,add);
 }
 bool raw(const CpuMat& w,float* buf,int start,int count){
   const int k=w.K;
   CK(cudaMemcpy(buf,w.q.data()+start*k,count*k,cudaMemcpyHostToDevice));
   CK(cudaMemcpy(buf+count*k/4,w.s.data()+start*k/64,count*k/16,cudaMemcpyHostToDevice));
   return true;
 }
 void expand(float* buf,float* w,int k,int n){
    wexpand<<<n*k/256,256>>>((signed char*)buf,buf+n*k/4,w,k,n*k);
 }
 bool mm(const float*a,const float*b,float*c,int m,int k,int n,int lda,int ldb,int ldc,bool tb=false,int rep=1,int sa=0,int sb=0,int sc=0){
   if((k|n|lda|ldb|ldc)&3)return false;
   dim3 grid((n+127)/128,(m+127)/128,rep);
   if(tb)ordered<true><<<grid,256>>>(a,b,c,m,k,n,lda,ldb,ldc,sa,sb,sc);
   else ordered<false><<<grid,256>>>(a,b,c,m,k,n,lda,ldb,ldc,sa,sb,sc);
   CK(cudaGetLastError());
   return true;
 }
 bool run(const CpuVision& cpu, int n,const float*rc,const float*rs,float* hid){
   const int t=n*D;
   if(size_t(bytes)/4 < 2ull*n*64+5*D+2ull*t)return false;
   float *end=mem+bytes/4;
   float *co=mem,*si=co+n*64,*nw=si+n*64;
   float *H=nw+D,*X=H+t,*Y=X+t;
   const int rawFF=rawsize(D,6144);
   int room=end-X;
   const int ffrows=std::min(n,(room-3*rawFF-D*6144)/(D*7)/128*128);
   if(ffrows<128||Y+D*4>end)return false;
   const bool spill=(end-Y-t<n*(3*128+128)+D*128*2);
   float *scratch=spill?Y:Y+t;
   int heads=8;
   while(heads>0 && end-scratch < (3*128+256)*heads*n+rawsize(D,128*heads)+D*128*heads)heads/=2;
   if(heads==0)return false;
   int mode=getenv("NARROW")?atoi(getenv("NARROW")):1;
   if(heads>=4 && n>=6000 && mode!=2)heads=2;
   const int width=heads*128;
   float *q=scratch,*k=q+n*width,*v=k+n*width,*packed=v+n*width,*dw=packed+rawsize(D,width);
   int tile=std::min(n,int((end-packed)/(heads*n)/128)*128);
   if(tile<128)return false;
   int oct=std::min(2048,int((end-Y)/(D*1.265625)/128)*128);
   if(oct<128)return false;
   while(2048%oct)oct-=128;
   fprintf(stderr,"[vision70] n=%d heads=%d tile=%d FF=%d spill=%d\n",n,heads,tile,ffrows,int(spill));
   CK(cudaMemcpy(co,rc,n*64*4,cudaMemcpyHostToDevice));
   CK(cudaMemcpy(si,rs,n*64*4,cudaMemcpyHostToDevice));
   CK(cudaMemcpy(H,hid,t*4,cudaMemcpyHostToDevice));
   std::vector<float> spillbuf;
   if(spill)spillbuf.resize(t);
   for(auto& L:cpu.layers){
     CK(cudaMemcpy(nw,L.attn_norm.data(),D*4,cudaMemcpyHostToDevice));
     // All hidden states are row major. The normalization sums remain in FP64, left to right.
     if(spill){
       CK(cudaMemcpy(spillbuf.data(),H,t*4,cudaMemcpyDeviceToHost));
       tr(H,X,n,D);
       norm<<<(n+127)/128,128>>>(X,nw,X,n);
       tr(X,H,D,n);
     }else{
       tr(H,Y,n,D);
       norm<<<(n+127)/128,128>>>(Y,nw,Y,n);
       tr(Y,X,D,n);
     }
     float* input=spill?H:X;
     float* output=spill?X:Y;
     had<<<t/512,128>>>(input,t);
     for(int h=0;h<D;h+=width){
       const CpuMat *abc[]={&L.wq,&L.wk,&L.wv};
       float* dest[]={q,k,v};
       for(int a=0;a<3;++a){
          if(!raw(*abc[a],packed,h,width))return false;
          expand(packed,dw,D,width);
          if(!mm(input,dw,dest[a],n,D,width,D,width,width))return false;
       }
       rotate<<<(n*width/2+255)/256,256>>>(q,k,co,si,n,width);
       for(int y=0;y<n;y+=tile){
          int rows=std::min(tile,n-y);
          if(!mm(q+y*width,k,packed,rows,128,n,width,width,n,true,heads,128,128,rows*n))return false;
          prob<<<rows*heads,256>>>(packed,n);
          if(mode!=0 && heads*rows<6400){
             narrow<<<dim3(2,(rows+31)/32,heads),128>>>(packed,v,output+y*D+h,rows,n,width,D,rows*n);
          }else if(!mm(packed,v,output+y*D+h,rows,n,128,n,width,D,false,heads,rows*n,128,128))return false;
       }
     }
     had<<<t/512,128>>>(output,t);
     float* temp=spill?Y:Y+t;
     int nc=spill?oct:width;
     for(int s=0;s<D;s+=nc){
       float* wt=temp+rawsize(D,nc);
       if(!raw(L.wo,temp,s,nc))return false;
       expand(temp,wt,D,nc);
       if(!mm(output,wt,input+s,n,D,nc,D,nc,D))return false;
     }
     if(spill){
       CK(cudaMemcpy(X,spillbuf.data(),t*4,cudaMemcpyHostToDevice));
       add<<<t/256,256>>>(H,X,t);
     }else add<<<t/256,256>>>(H,X,t);
     // Three packed S8_K weights are transferred once per layer. Stream activations by row.
     CK(cudaMemcpy(nw,L.ffn_norm.data(),D*4,cudaMemcpyHostToDevice));
     float *p1=X,*p3=p1+rawFF,*p2=p3+rawFF,*wt=p2+rawFF,*z=wt+6144*D;
     float *u=z+ffrows*D,*g=u+ffrows*6144;
     if(!raw(L.w1,p1,0,6144)||!raw(L.w3,p3,0,6144)||!raw(L.w2,p2,0,D))return false;
     for(int y=0;y<n;y+=ffrows){
       int b=std::min(n-y,ffrows);
       tr(H+y*D,u,b,D);
       norm<<<(b+127)/128,128>>>(u,nw,u,b);
       tr(u,z,D,b);
       had<<<b*D/512,128>>>(z,b*D);
       expand(p1,wt,D,6144);
       if(!mm(z,wt,u,b,D,6144,D,6144,6144))return false;
       expand(p3,wt,D,6144);
       if(!mm(z,wt,g,b,D,6144,D,6144,6144))return false;
       act<<<b*6144/256,256>>>(u,g,b*6144);
       had<<<b*6144/512,128>>>(u,b*6144);
       expand(p2,wt,6144,D);
       if(!mm(u,wt,z,b,6144,D,6144,D,D))return false;
       add<<<b*D/256,256>>>(H+y*D,z,b*D);
     }
     CK(cudaGetLastError());
   }
   CK(cudaMemcpy(hid,H,t*4,cudaMemcpyDeviceToHost));
   return true;
 }
};
}
bool volta_layers(const ncxv::CpuVision& cpu,int n,const float*rc,const float*rs,float* hid){
 if(n%4 || cpu.round_bf16 || n<cpu.attn_gemm_min_n || n<1024 || n>12100 || getenv("V70_IMG_CPU"))return false;
 for(auto& L:cpu.layers)
   for(auto* w:{&L.wq,&L.wk,&L.wv,&L.wo,&L.w1,&L.w2,&L.w3})
     if(!w->q8||!w->fwht)return false;
 cold::Gpu gpu;
 if(!gpu.init())return false;
 return gpu.run(cpu,n,rc,rs,hid);
}
