// 32 subdivisions of log(2), cubic in the residual, matching binary32 libm.
#ifdef __CUDACC__
__device__ __constant__ double lut[32];
#define FN __device__ __forceinline__
#else
double lut[32];
#define FN inline
#endif
FN float exp32(float a){
 if(a<-104.f)return 0;
 if(a>89.f)return INFINITY;
 const double z=double(a)*0x1.71547652b82fep+5;
 const double d=nearbyint(z);
 int i=(int)d;
 union { double x; unsigned long long b; } s;
 s.x=lut[i&31];
 s.b+=((unsigned long long)(i>>5))<<52;
 double r=z-d;
 const double c0=0x1.c6af84b912394p-20, c1=0x1.ebfce50fac4f3p-13, c2=0x1.62e42ff0c52d6p-6;
 return (float)((fma(fma(c0,r,c1),r*r,fma(c2,r,1.)))*s.x);
}
