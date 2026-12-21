// Appended to the unchanged FP64 shell_wall_execution.cu distance primitives.
extern "C" __global__ void wall_retained_distances(
 const S*x,const S*tri,const int64_t*ids,S*distance,int queries,int k){
 int64_t j=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
 if(j>=(int64_t)queries*k)return;
 int q=j/k;int64_t f=ids[j];
 V p=get(x,q),foot=closest(p,get(tri,3*f),get(tri,3*f+1),get(tri,3*f+2));
 V delta=sub(p,foot);distance[j]=sqrt(dot(delta,delta));
}
