#pragma once
#include <cuda_runtime.h>
#include <cmath>
#include "exp.h"
namespace cold {
constexpr int D=2048;
__global__ void wexpand(const signed char* q,const float* s,float *w,int k,int size){
 int i=blockDim.x*blockIdx.x+threadIdx.x;
 if(i>=size)return;
 // 16-lane panels into contiguous [K,N] for SGEMM.
 int n=size/k, r=(i>>4)%k, c=(i/(16*k))*16+(i&15);
 w[r*n+c]=float(q[i])*s[(i>>10)*16+(i&15)];
}
__global__ void norm(const float* x,const float* w,float* o,int m){
 int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=m)return;
 // One thread per token with the reference accumulation order.
 double a=0;
 for(int k=0;k<D;++k){double v=x[k*m+i];a=__dadd_rn(a,v*v);}
 float f=__frcp_rn(__fsqrt_rn(__fadd_rn(float(a/D),1e-5f)));
 for(int k=0;k<D;++k)o[k*m+i]=(x[k*m+i]*f)*w[k];
}
template<bool transpose> __global__ void trans(const float *x,float* y,int R,int C,const float* add=nullptr){
 __shared__ float t[32][33];
 int tx=threadIdx.x,ty=threadIdx.y,i=blockIdx.y*32+ty,j=blockIdx.x*32+tx;
 for(int a=0;a<32;a+=8)if(i+a<R && j<C)t[ty+a][tx]=x[(i+a)*C+j];
 __syncthreads();
 i=blockIdx.x*32+ty;j=blockIdx.y*32+tx;
 for(int a=0;a<32;a+=8)if(i+a<C && j<R){
    int p=(i+a)*R+j;float f=t[tx][ty+a]; y[p]=add?add[p]+f:f;
 }
}
__global__ void had(float *x,int count){
 int idx=(blockIdx.x*blockDim.x+threadIdx.x)*4;
 if(idx>=count)return;
 int lane=threadIdx.x&31;
 float4 t=*(float4*)(x+idx);
 float a=t.x+t.y,b=t.x-t.y,c=t.z+t.w,d=t.z-t.w;
 float f[4]={a+c,b+d,a-c,b-d};
 #pragma unroll
 for(int l=1;l<32;l*=2){
  #pragma unroll
  for(int j=0;j<4;++j){
   float other=__shfl_xor_sync(0xffffffff,f[j],l);
   f[j]=(lane&l)?other-f[j]:f[j]+other;
  }
 }
 float s=0.08838834764831845f;
 *(float4*)(x+idx)=make_float4(f[0]*s,f[1]*s,f[2]*s,f[3]*s);
}
__global__ void act(float *x,const float *b,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n)x[i]=__fdiv_rn(x[i],1.f+exp32(-x[i]))*b[i];
}
__global__ void rotate(float* q,float* k,const float* rc,const float* rs,int n,int cols){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n*cols/2)return;
 int p=i/(cols/2)*64+(i&63);
 float c=rc[p],s=rs[p];
 for(int j=0;j<2;j++){
    float2 *v=(float2*)(j?k:q);float2 z=v[i];
    v[i]=make_float2(__fsub_rn(z.x*c,z.y*s),__fadd_rn(z.x*s,z.y*c));
 }
}
__global__ void prob(float* mat,int n){
 int row=blockIdx.x; int lane=threadIdx.x;
 __shared__ double sm[256];
 __shared__ float mx[256];
 float *x=mat+row*n;
 const float scale=0.08838834764831845f;
 float m=-INFINITY;
 for(int j=lane;j<n;j+=256)m=fmaxf(m,x[j]*scale);
 mx[lane]=m;__syncthreads();
 for(int d=128;d;d/=2){if(lane<d)mx[lane]=fmaxf(mx[lane],mx[lane+d]);__syncthreads();}
 m=mx[0];
 double sum=0;
 for(int j=lane;j<n;j+=256){float e=exp32(__fsub_rn(x[j]*scale,m));x[j]=e;sum+=e;}
 sm[lane]=sum;__syncthreads();
 for(int d=128;d;d/=2){if(lane<d)sm[lane]+=sm[lane+d];__syncthreads();}
 float inv=float(1./sm[0]);
 for(int j=lane;j<n;j+=256)x[j]*=inv;
}
__global__ void add(float* x,const float* y,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)x[i]+=y[i];
}
}
