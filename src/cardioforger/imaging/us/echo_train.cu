// Finite zero-padded echoes; match Torch's ordered, non-FMA FP32 arithmetic.
extern "C" __global__ void echo_train(
 const float* source,float* output,const float* gains,
 long long count,int samples,int step,int echoes){
 for(long long index=blockIdx.x*(long long)blockDim.x+threadIdx.x;
     index<count;index+=(long long)gridDim.x*blockDim.x){
  int time=(int)(index%samples);
  float value=source[index];
  #pragma unroll
  for(int echo=0;echo<8;echo++){
   int offset=(echo+1)*step;
   if(echo<echoes && offset<samples && time>=offset){
    float product;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(product)
        : "f"(gains[echo]), "f"(source[index-offset]));
    asm("add.rn.f32 %0, %1, %2;" : "=f"(value)
        : "f"(value), "f"(product));
   }
  }
  output[index]=value;
 }
}
