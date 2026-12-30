namespace cold {
// P @ V has just 128 output columns per head. Small blocks keep many SMs busy.
__global__ void narrow(const float* __restrict__ A,const float* __restrict__ B,float* __restrict__ C,
 int M,int K,int ldb,int ldc,int sa) {
 __shared__ float ax[2][16][36];
 __shared__ float bx[2][16][64];
 const int id=threadIdx.x, row=blockIdx.y*32, col=blockIdx.x*64;
 const int tx=id&15,ty=id>>4;
 A+=blockIdx.z*sa;B+=blockIdx.z*128;C+=blockIdx.z*128;
 float acc[4][4]={};
 {
   int h=0,next=0;
   int r=id>>2, z=4*(id&3);
   float4 x=make_float4(0,0,0,0),b=x,d=x;
   if(row+r<M && h+z<K)x=*(const float4*)(A+(row+r)*K+h+z);
   if(h+ty<K)b=*(const float4*)(B+(h+ty)*ldb+col+tx*4);
   if(h+ty+8<K)d=*(const float4*)(B+(h+ty+8)*ldb+col+tx*4);
   ax[next][z+0][r]=x.x;ax[next][z+1][r]=x.y;ax[next][z+2][r]=x.z;ax[next][z+3][r]=x.w;
   *(float4*)&bx[next][ty][tx*4]=b;
   *(float4*)&bx[next][ty+8][tx*4]=d;
 }
 for(int prev=0;prev<K;prev+=16){
   int h=prev+16,cur=(prev/16)&1,next=cur^1;
   __syncthreads();
   int r=id>>2, z=4*(id&3);
   float4 x=make_float4(0,0,0,0),b=x,d=x;
   if(row+r<M && h+z<K)x=*(const float4*)(A+(row+r)*K+h+z);
   if(h+ty<K)b=*(const float4*)(B+(h+ty)*ldb+col+tx*4);
   if(h+ty+8<K)d=*(const float4*)(B+(h+ty+8)*ldb+col+tx*4);
   #pragma unroll
   for(int l=0;l<16;++l){
      float a[4],bb[4];
      #pragma unroll
      for(int j=0;j<4;++j){
         a[j]=ax[cur][l][ty*4+j];
         bb[j]=bx[cur][l][tx*4+j];
      }
      #pragma unroll
      for(int i=0;i<4;i++){
        #pragma unroll
        for(int j=0;j<4;j++)acc[i][j]=__fmaf_rn(a[i],bb[j],acc[i][j]);
      }
   }
   if(h<K){
   ax[next][z+0][r]=x.x;ax[next][z+1][r]=x.y;ax[next][z+2][r]=x.z;ax[next][z+3][r]=x.w;
   *(float4*)&bx[next][ty][tx*4]=b;
   *(float4*)&bx[next][ty+8][tx*4]=d;
   }
 }
 #pragma unroll
 for(int i=0;i<4;i++){
   int m=row+ty*4+i;
   if(m<M)*(float4*)(C+m*ldc+col+tx*4)=make_float4(acc[i][0],acc[i][1],acc[i][2],acc[i][3]);
 }
}
}
