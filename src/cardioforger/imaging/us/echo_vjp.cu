// Exact ordered FP32 transpose of the finite zero-padded causal echo train.
extern "C" __global__ void echo_vjp(
 const float* source,float* output,const float* gains,
 long long count,int samples,int step,int echoes){
 for(long long index=blockIdx.x*(long long)blockDim.x+threadIdx.x;
     index<count;index+=(long long)gridDim.x*blockDim.x){
  int time=(int)(index%samples);
  float value=source[index];
  #pragma unroll
  for(int echo=0;echo<8;echo++){
   int offset=(echo+1)*step;
   if(echo<echoes && offset<samples && time<samples-offset){
    // CuPy appends -ftz=true. Explicit non-FTZ PTX preserves Torch's FP32
    // subnormal operands/results and its separate multiply/add rounding.
    float product;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(product)
        : "f"(gains[echo]), "f"(source[index+offset]));
    asm("add.rn.f32 %0, %1, %2;" : "=f"(value)
        : "f"(value), "f"(product));
   }
  }
  output[index]=value;
 }
}
