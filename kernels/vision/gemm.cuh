namespace cold {
// Each thread accumulates an 8x8 output tile, in the same k order as packed6.
template<bool BT> __global__ __launch_bounds__(256,2)
void ordered(const float* __restrict__ A,const float* __restrict__ B,float* __restrict__ C,
 int M,int K,int N,int lda,int ldb,int ldc,int sa,int sb,int sc) {
 __shared__ float ax[2][8][132],bx[2][8][132];
 int id=threadIdx.x, row=blockIdx.y*128,col=blockIdx.x*128;
 int tx=id&15,ty=id>>4;
 A+=blockIdx.z*sa;B+=blockIdx.z*sb;C+=blockIdx.z*sc;
 float acc[8][8]={};
 {
   int h=0,next=0;
   int r=id/2, z=4*(id&1);
   float4 x=make_float4(0,0,0,0),b=x;
   if(row+r<M && h+z<K)x=*(const float4*)(A+(row+r)*lda+h+z);
   if(BT){
     if(col+r<N && h+z<K)b=*(const float4*)(B+(col+r)*ldb+h+z);
   }else{
     if(h+id/32<K && col+(id%32)*4<N)b=*(const float4*)(B+(h+id/32)*ldb+col+(id%32)*4);
   }
   ax[next][z+0][r]=x.x;ax[next][z+1][r]=x.y;ax[next][z+2][r]=x.z;ax[next][z+3][r]=x.w;
   if(BT){
      bx[next][z+0][r]=b.x;bx[next][z+1][r]=b.y;bx[next][z+2][r]=b.z;bx[next][z+3][r]=b.w;
   }else *(float4*)&bx[next][id/32][(id%32)*4]=b;
 }
 for(int prev=0;prev<K;prev+=8){
   int h=prev+8,cur=(prev/8)&1,next=cur^1;
   __syncthreads();
   int r=id/2, z=4*(id&1);
   float4 x=make_float4(0,0,0,0),b=x;
   if(row+r<M && h+z<K)x=*(const float4*)(A+(row+r)*lda+h+z);
   if(BT){
     if(col+r<N && h+z<K)b=*(const float4*)(B+(col+r)*ldb+h+z);
   }else{
     if(h+id/32<K && col+(id%32)*4<N)b=*(const float4*)(B+(h+id/32)*ldb+col+(id%32)*4);
   }
   #pragma unroll
   for(int l=0;l<8;++l){
      float a[8],b2[8];
      #pragma unroll
      for(int j=0;j<8;++j){
         a[j]=ax[cur][l][(j/4)*64+ty*4+j%4];
         b2[j]=bx[cur][l][(j/4)*64+tx*4+j%4];
      }
      #pragma unroll
      for(int i=0;i<8;i++){
        #pragma unroll
        for(int j=0;j<8;j++)acc[i][j]=__fmaf_rn(a[i],b2[j],acc[i][j]);
      }
   }
   if(h<K){
   ax[next][z+0][r]=x.x;ax[next][z+1][r]=x.y;ax[next][z+2][r]=x.z;ax[next][z+3][r]=x.w;
   if(BT){
      bx[next][z+0][r]=b.x;bx[next][z+1][r]=b.y;bx[next][z+2][r]=b.z;bx[next][z+3][r]=b.w;
   }else *(float4*)&bx[next][id/32][(id%32)*4]=b;
   }
 }
 #pragma unroll
 for(int i=0;i<8;i++){
   int m=row+(i/4)*64+ty*4+i%4;
   if(m<M){
    #pragma unroll
    for(int j=0;j<8;j+=4){
     int l=col+(j/4)*64+tx*4;
     if(l<N)*(float4*)(C+m*ldc+l)=make_float4(acc[i][j],acc[i][j+1],acc[i][j+2],acc[i][j+3]);
    }
   }
 }
}
}
