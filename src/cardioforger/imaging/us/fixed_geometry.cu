// Experimental point-element formation. KB geometry uses float64; weights/atomics float32.
__device__ float sinc0(float x){if(x==0)return 1;float p=3.14159265358979323846f*x;return sinf(p)/p;}
__device__ float kb(double delta,const float* lut,int size){float x=fabsf((float)delta)*((size-1)/3.0f);int i=(int)x;if(i>=size-1)return lut[size-1];float u=x-i;return lut[i]+(lut[i+1]-lut[i])*u;}
extern "C" __global__ void form_row_fixed(
 const float* q,const float* A,const float* L,const unsigned char* myo,const float* W,
 const double* delay,const double* chief_delay,const float* shadow,const float* ex,const float* lut,
 const float* path,const float* txgain,const float* incident,
 float* bank,int* errors,long long n,int E,int j,int first,int R,int samples,int classes,int lutsize,int pressure,int gaussian,
 double c,double fs,float directivity,float alpha,float slope,float maxpath,double kref,
 const double* ranges,const float* ports){
 long long pairs=n*(long long)R;
 for(long long pair=blockIdx.x*(long long)blockDim.x+threadIdx.x;pair<pairs;pair+=(long long)gridDim.x*blockDim.x){
  long long s=pair/R;int r=(int)(pair-s*R),e=first+r;
  float x=q[3*s],y=q[3*s+1],z=q[3*s+2];if(z<=0)continue;
  double dxj=(double)x-ex[j],dxe=(double)x-ex[e],yy=(double)y*y,zz=(double)z*z;
  double rj=ranges[s*E+j],re=ranges[s*E+e];if(!(rj>0&&re>0)){atomicAdd(errors+1,1);continue;}
  double total=gaussian?(double)path[s]+re:rj+re;
  double extra=delay[s*E+e]+(gaussian?chief_delay[s]:delay[s*E+j]);
  double centre=(total/c+extra)*fs*2+6;long long base=(long long)ceil(centre-3);
  if(!isfinite(centre)){atomicAdd(errors+1,1);continue;}if(base<0||base+6>samples){atomicAdd(errors,1);continue;}
  float pj=gaussian?txgain[s]:ports[s*E+j];
  float pe=ports[s*E+e];
  float d=(float)total,v=slope*d,loss=expf(-alpha*d+.5f*v*v);
  float sh=shadow[s*(E+1)]*shadow[s*(E+1)+e+1];
  if(!gaussian)sh=shadow[s*(E+1)+j+1]*shadow[s*(E+1)+e+1];
  float common=L[s]*pj*pe*loss*sh;
  float pos=fminf(fmaxf(d/maxpath,0),1)*(classes-1);int lower=min((int)floorf(pos),classes-2);float up=pos-lower;
  float scalar=A[s]*common;float near=0,derivative=0;
  if(pressure){
   float wx=W[3*s],wy=W[3*s+1],wz=W[3*s+2];
   float projection=(float)(-dxe/re)*wx+(float)(-y/re)*wy+(float)(-z/re)*wz;
   float incoming=gaussian?(incident[3*s]*wx+incident[3*s+1]*wy+incident[3*s+2]*wz):((float)(dxj/rj)*wx+(float)(y/rj)*wy+(float)(z/rj)*wz);
   bool visible=(incoming>0&&projection<0)||(incoming<0&&projection>0);
   derivative=common*(visible?projection:0);near=derivative/(float)(kref*re);
  }
  if(!isfinite(scalar)||!isfinite(near)||!isfinite(derivative)){atomicAdd(errors+1,1);continue;}
  int material=myo[s]?1:0;
  for(int tap=0;tap<6;tap++){
   float weight=kb((double)(base+tap)-centre,lut,lutsize);
   for(int split=0;split<2;split++){
    int cls=lower+split;float factor=(split?up:1-up)*weight;
    long long row=((long long)(material*classes+cls)*R+r)*samples;
    if(pressure!=2)atomicAdd(bank+row+base+tap,scalar*factor);
    if(pressure){
     long long pn=((long long)((pressure==2?0:2)*classes+cls)*R+r)*samples;
     long long pd=((long long)((pressure==2?1:3)*classes+cls)*R+r)*samples;
     atomicAdd(bank+pn+base+tap,near*factor);atomicAdd(bank+pd+base+tap,derivative*factor);
    }
   }
  }
 }
}

// Compute phase-sensitive distances once per fixed source/port, using exactly
// the original FP64 expression; no fast-math or change of accumulation policy.
extern "C" __global__ void elementary_geometry(
 const float* q,const float* ex,long long n,int E,float directivity,
 double* ranges,float* ports){
 long long count=n*(long long)E;
 for(long long pair=blockIdx.x*(long long)blockDim.x+threadIdx.x;pair<count;
     pair+=(long long)gridDim.x*blockDim.x){
  long long s=pair/E;int e=(int)(pair-s*E);
  float x=q[3*s],y=q[3*s+1],z=q[3*s+2];
  double dx=(double)x-ex[e],yy=(double)y*y,zz=(double)z*z;
  double distance=sqrt(dx*dx+yy+zz);
  ranges[pair]=distance;
  ports[pair]=sinc0(directivity*(x-ex[e])/(float)distance)*(.05f/(float)distance);
 }
}
