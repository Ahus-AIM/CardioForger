// Experimental C2 cubic B-spline, matched sinc(nu)^4 spectral correction.
// FP64 arrival, FP32 coefficients/atomics; original KB6 padding/bounds retained.
__device__ float sinc0(float x){if(x==0)return 1;float p=3.14159265358979323846f*x;return sinf(p)/p;}
extern "C" __global__ void form_row_cubic4(
 const float* q,const float* A,const float* L,const unsigned char* myo,const float* W,
 const double* delay,const double* chief_delay,const float* shadow,const float* ex,const float* lut,
 const float* path,const float* txgain,const float* incident,
 float* bank,int* errors,long long n,int E,int j,int first,int R,int samples,int classes,int lutsize,int pressure,int gaussian,
 double c,double fs,float directivity,float alpha,float slope,float maxpath,double kref){
 long long pairs=n*(long long)R;
 for(long long pair=blockIdx.x*(long long)blockDim.x+threadIdx.x;pair<pairs;pair+=(long long)gridDim.x*blockDim.x){
  long long s=pair/R;int r=(int)(pair-s*R),e=first+r;
  float x=q[3*s],y=q[3*s+1],z=q[3*s+2];if(z<=0)continue;
  double dxj=(double)x-ex[j],dxe=(double)x-ex[e],yy=(double)y*y,zz=(double)z*z;
  double rj=sqrt(dxj*dxj+yy+zz),re=sqrt(dxe*dxe+yy+zz);if(!(rj>0&&re>0)){atomicAdd(errors+1,1);continue;}
  double total=gaussian?(double)path[s]+re:rj+re;
  double extra=delay[s*E+e]+(gaussian?chief_delay[s]:delay[s*E+j]);
  double centre=(total/c+extra)*fs*2+6;long long base=(long long)floor(centre)-1;
  if(!isfinite(centre)){atomicAdd(errors+1,1);continue;}if((long long)ceil(centre-3)<0||(long long)ceil(centre-3)+6>samples){atomicAdd(errors,1);continue;}
  float pj=gaussian?txgain[s]:sinc0(directivity*(x-ex[j])/(float)rj)*(.05f/(float)rj);
  float pe=sinc0(directivity*(x-ex[e])/(float)re)*(.05f/(float)re);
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
  // Zero primals have no deposits; separate adjoints retain their dA/dcontrol.
  if(scalar==0&&near==0&&derivative==0)continue;
  int material=myo[s]?1:0;
  float u=(float)(centre-(double)(base+1)),u2=u*u,u3=u2*u,t=1-u;
  float weights[4]={t*t*t/6.0f,(3*u3-6*u2+4)/6.0f,(-3*u3+3*u2+3*u+1)/6.0f,u3/6.0f};
  #pragma unroll 4
  for(int tap=0;tap<4;tap++){
   float weight=weights[tap];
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
extern "C" __global__ void form_row_receiver_fast_cubic4(
 const float* q,const float* A,const float* L,const unsigned char* myo,const float* W,
 const double* delay,const double* chief_delay,const float* shadow,const float* ex,const float* lut,
 const float* path,const float* txgain,const float* incident,
 float* bank,int* errors,long long n,int E,int j,int first,int R,int samples,int classes,int lutsize,int pressure,int gaussian,
 double c,double fs,float directivity,float alpha,float slope,float maxpath,double kref){
 long long pairs=n*(long long)R;
 for(long long pair=blockIdx.x*(long long)blockDim.x+threadIdx.x;pair<pairs;pair+=(long long)gridDim.x*blockDim.x){
  long long s=pair/R;int r=(int)(pair-s*R),e=first+r;
  float x=q[3*s],y=q[3*s+1],z=q[3*s+2];if(z<=0)continue;
  double dxj=(double)x-ex[j],dxe=(double)x-ex[e],yy=(double)y*y,zz=(double)z*z;
  double rj=sqrt(dxj*dxj+yy+zz),re=sqrt(dxe*dxe+yy+zz);if(!(rj>0&&re>0)){atomicAdd(errors+1,1);continue;}
  double total=gaussian?(double)path[s]+re:rj+re;
  double extra=delay[s*E+e]+(gaussian?chief_delay[s]:delay[s*E+j]);
  double centre=(total/c+extra)*fs*2+6;long long base=(long long)floor(centre)-1;
  if(!isfinite(centre)){atomicAdd(errors+1,1);continue;}if((long long)ceil(centre-3)<0||(long long)ceil(centre-3)+6>samples){atomicAdd(errors,1);continue;}
  float pj=gaussian?txgain[s]:sinc0(directivity*(x-ex[j])/(float)rj)*(.05f/(float)rj);
  float pe=sinc0(directivity*(x-ex[e])/(float)re)*(.05f/(float)re);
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
  // Zero primals have no deposits; separate adjoints retain their dA/dcontrol.
  if(scalar==0&&near==0&&derivative==0)continue;
  int material=myo[s]?1:0;
  float u=(float)(centre-(double)(base+1)),u2=u*u,u3=u2*u,t=1-u;
  float weights[4]={t*t*t/6.0f,(3*u3-6*u2+4)/6.0f,(-3*u3+3*u2+3*u+1)/6.0f,u3/6.0f};
  #pragma unroll 4
  for(int tap=0;tap<4;tap++){
   float weight=weights[tap];
   for(int split=0;split<2;split++){
    int cls=lower+split;float factor=(split?up:1-up)*weight;
    long long row=((long long)(material*classes+cls)*samples+base+tap)*R+r;
    if(pressure!=2)atomicAdd(bank+row,scalar*factor);
    if(pressure){
     long long pn=((long long)((pressure==2?0:2)*classes+cls)*samples+base+tap)*R+r;
     long long pd=((long long)((pressure==2?1:3)*classes+cls)*samples+base+tap)*R+r;
     atomicAdd(bank+pn,near*factor);atomicAdd(bank+pd,derivative*factor);
    }
   }
  }
 }
}
