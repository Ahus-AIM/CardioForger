#ifdef FMC_INTERPOLATOR_CUBIC4
#define FMC_INTERPOLATION_TAPS 4
#else
#define FMC_INTERPOLATION_TAPS 6
#endif
#ifdef MATERIAL_FLOAT32
using MaterialAccum = float;
#else
using MaterialAccum = double;
#endif
// Compact first-order material contractions; retained general kernel is the oracle.
// Experimental point-element formation. KB geometry uses float64; weights/atomics float32.
__device__ float sinc0(float x){if(x==0)return 1;float p=3.14159265358979323846f*x;return sinf(p)/p;}
__device__ float kb(double delta,const float* lut,int size){float x=fabsf((float)delta)*((size-1)/3.0f);int i=(int)x;if(i>=size-1)return lut[size-1];float u=x-i;return lut[i]+(lut[i+1]-lut[i])*u;}
// Adjoint of the actual deposited KB LUT and class interpolation. Comparisons,
// integer bins and visibility are held fixed; casts have the usual real derivative.
__device__ float sinc0_grad(float x){
 if(fabsf(x)<1e-4f)return -3.289868133696453f*x;
 float p=3.14159265358979323846f*x;
 return 3.14159265358979323846f*(p*cosf(p)-sinf(p))/(p*p);
}
__device__ double kb_centre_grad(double delta,const float* lut,int size){
 float x=fabsf((float)delta)*((size-1)/3.0f);int i=(int)x;
 if(i>=size-1)return 0;
 return -(delta>0?1:delta<0?-1:0)*((size-1)/3.0f)*(lut[i+1]-lut[i]);
}
extern "C" __global__ void form_row_material_backward(
 const float* q,const float* A,const float* L,const unsigned char* myo,const float* W,
 const double* delay,const double* chief_delay,const float* shadow,const float* ex,const float* lut,
 const float* path,const float* txgain,const float* incident,const float* bank_grad,
 float* gq,float* gA,float* gL,float* gW,double* gdelay,double* gchief,
 float* gshadow,float* gex,float* gpath,float* ggain,float* gincident,double* gconstants,
 long long n,int E,int j,int first,int R,int samples,int classes,int lutsize,int requested_pressure,int requested_gaussian,
 double c,double fs,float directivity,float alpha,float slope,float maxpath,double kref,unsigned int requested_gradmask,
 const unsigned long long* jacobians,const int* jacobian_inputs,int requested_count,double* material_grads){
#ifdef MATERIAL_SPECIAL_COUNT
 const int count=MATERIAL_SPECIAL_COUNT,pressure=MATERIAL_SPECIAL_PRESSURE,gaussian=MATERIAL_SPECIAL_GAUSSIAN;
 const unsigned int gradmask=MATERIAL_SPECIAL_MASK;
 const int codes[count?count:1]=MATERIAL_SPECIAL_CODES;
#else
 const int count=requested_count,pressure=requested_pressure,gaussian=requested_gaussian;
 const unsigned int gradmask=requested_gradmask;
#endif
 long long pairs=n*(long long)R;
 MaterialAccum galpha=0,gslope=0; MaterialAccum material_acc[8]={0,0,0,0,0,0,0,0};
 for(long long pair=blockIdx.x*(long long)blockDim.x+threadIdx.x;pair<pairs;pair+=(long long)gridDim.x*blockDim.x){
  long long s=pair/R;int r=(int)(pair-s*R),e=first+r;
  float x=q[3*s],y=q[3*s+1],z=q[3*s+2];if(z<=0)continue;
  double dxj=(double)x-ex[j],dxe=(double)x-ex[e],yy=(double)y*y,zz=(double)z*z;
  double rj=sqrt(dxj*dxj+yy+zz),re=sqrt(dxe*dxe+yy+zz);
  if(!(rj>0&&re>0))continue;
  float projection=0;bool visible=false;
  if(pressure){
   float wx=W[3*s],wy=W[3*s+1],wz=W[3*s+2];
   projection=(float)(-dxe/re)*wx+(float)(-y/re)*wy+(float)(-z/re)*wz;
   float incoming=gaussian?(incident[3*s]*wx+incident[3*s+1]*wy+incident[3*s+2]*wz):((float)(dxj/rj)*wx+(float)(y/rj)*wy+(float)(z/rj)*wz);
   visible=(incoming>0&&projection<0)||(incoming<0&&projection>0);
  }
  if(pressure==2&&!visible)continue;
  double total=gaussian?(double)path[s]+re:rj+re;
  double extra=delay[s*E+e]+(gaussian?chief_delay[s]:delay[s*E+j]);
  double centre=(total/c+extra)*fs*2+6;
  long long guard_base=(long long)ceil(centre-3);
#ifdef FMC_INTERPOLATOR_CUBIC4
  long long base=(long long)floor(centre)-1;
#else
  long long base=guard_base;
#endif
  if(!isfinite(centre)||guard_base<0||guard_base+6>samples)continue;
  float pj=gaussian?txgain[s]:sinc0(directivity*(x-ex[j])/(float)rj)*(.05f/(float)rj);
  float pe=sinc0(directivity*(x-ex[e])/(float)re)*(.05f/(float)re);
  float d=(float)total,v=slope*d,loss=expf(-alpha*d+.5f*v*v);
  int sj=gaussian?0:j+1,se=e+1;
  float shj=shadow[s*(E+1)+sj],she=shadow[s*(E+1)+se],sh=shj*she;
  float common=L[s]*pj*pe*loss*sh;
  float pos=fminf(fmaxf(d/maxpath,0),1)*(classes-1);int lower=min((int)floorf(pos),classes-2);float up=pos-lower;
  float scalar=A[s]*common,near=0,derivative=0;
  if(pressure){derivative=common*(visible?projection:0);near=derivative/(float)(kref*re);}
  MaterialAccum gs=0,gn=0,gv=0,gup=0,gcentre=0;
  int material=myo[s]?1:0;
#ifdef FMC_INTERPOLATOR_CUBIC4
  float u=(float)(centre-(base+1)),u2=u*u,u3=u2*u,t=1-u;
  float weights[4]={t*t*t/6.0f,(3*u3-6*u2+4)/6.0f,(-3*u3+3*u2+3*u+1)/6.0f,u3/6.0f};
  float slopes[4]={-.5f*t*t,1.5f*u2-2*u,-1.5f*u2+u+.5f,.5f*u2};
  #pragma unroll
#endif
  for(int tap=0;tap<FMC_INTERPOLATION_TAPS;tap++){
   double delta=(double)(base+tap)-centre;
#ifdef FMC_INTERPOLATOR_CUBIC4
   float weight=weights[tap];
#else
   float weight=kb(delta,lut,lutsize);
#endif
   for(int split=0;split<2;split++){
    int cls=lower+split;float splitw=split?up:1-up,factor=splitw*weight;
    long long row=((long long)(material*classes+cls)*R+r)*samples+base+tap;
    MaterialAccum bs=pressure==2?0:bank_grad[row],bn=0,bv=0;
    if(pressure){
     bn=bank_grad[((long long)((pressure==2?0:2)*classes+cls)*R+r)*samples+base+tap];
     bv=bank_grad[((long long)((pressure==2?1:3)*classes+cls)*R+r)*samples+base+tap];
    }
    gs+=bs*factor;gn+=bn*factor;gv+=bv*factor;
    MaterialAccum gf=bs*scalar+bn*near+bv*derivative;
    gup+=gf*(split?1:-1)*weight;
#ifdef FMC_INTERPOLATOR_CUBIC4
    gcentre+=gf*splitw*slopes[tap];
#else
    gcentre+=gf*splitw*(MaterialAccum)kb_centre_grad(delta,lut,lutsize);
#endif
   }
  }
  double grj=0,gre=0,gx=0,gy=0,gz=0,gxj=0,gxe=0;
  double gp=visible?(gv+gn/(float)(kref*re))*common:0;
  double gc=gs*A[s]+(visible?(gv+gn/(float)(kref*re))*projection:0);
  if(gradmask&(1u<<13)){
   MaterialAccum local_gc=(MaterialAccum)gc;
   galpha-=local_gc*common*d;gslope+=local_gc*common*slope*d*d;
  }
 #ifdef MATERIAL_SPECIAL_COUNT
 #pragma unroll
#endif
 for(int k=0;k<count;++k){
#ifdef MATERIAL_SPECIAL_COUNT
   int code=codes[k];
#else
   int code=jacobian_inputs[k];
#endif
   int input=code&15; bool float_basis=(code&16)!=0; const void* pointer=(const void*)jacobians[k];
   if(input==1)material_acc[k]+=gs*common*((const float*)pointer)[s];
   else if(input==4){
    const float* jac=(const float*)pointer+3*s;
    material_acc[k]+=(MaterialAccum)(-dxe/re)*(MaterialAccum)gp*jac[0]+(MaterialAccum)(-y/re)*(MaterialAccum)gp*jac[1]+(MaterialAccum)(-z/re)*(MaterialAccum)gp*jac[2];
   }else if(input==5){
    long long offset=s*E;
    MaterialAccum je=(MaterialAccum)(float_basis?(double)((const float*)pointer)[offset+e]:((const double*)pointer)[offset+e]);
    MaterialAccum jj=(MaterialAccum)(gaussian?0:(float_basis?(double)((const float*)pointer)[offset+j]:((const double*)pointer)[offset+j]));
#ifdef MATERIAL_FLOAT32
    material_acc[k]+=gcentre*(float)(fs*2)*(je+jj);
#else
    material_acc[k]+=gcentre*fs*2*(je+jj);
#endif
   }else if(input==6 && gaussian){
    MaterialAccum jac=(MaterialAccum)(float_basis?(double)((const float*)pointer)[s]:((const double*)pointer)[s]);
#ifdef MATERIAL_FLOAT32
    material_acc[k]+=gcentre*(float)(fs*2)*jac;
#else
    material_acc[k]+=gcentre*fs*2*jac;
#endif
   }
  }
  // Fixed-geometry material fitting needs no spatial/directivity cotangents.
  // A/W/delay outputs still requested through the general path remain supported.
  if(!(gradmask&((1u<<0)|(1u<<2)|(1u<<7)|(1u<<8)|(1u<<10)|(1u<<11)|(1u<<12)))){
   if(gradmask&(1u<<1))atomicAdd(gA+s,(float)(gs*common));
   if(gradmask&(1u<<4)){
    atomicAdd(gW+3*s,(float)(-dxe/re*gp));atomicAdd(gW+3*s+1,(float)(-y/re*gp));atomicAdd(gW+3*s+2,(float)(-z/re*gp));
   }
   if(gradmask&(1u<<5)){
    atomicAdd(gdelay+s*E+e,gcentre*fs*2);
    if(!gaussian)atomicAdd(gdelay+s*E+j,gcentre*fs*2);
   }
   if(gaussian && (gradmask&(1u<<6)))atomicAdd(gchief+s,gcentre*fs*2);
   continue;
  }
  gre-=gn*near/re;
  if(pressure){
   if(gradmask&(1u<<4)){atomicAdd(gW+3*s,(float)(-dxe/re*gp));atomicAdd(gW+3*s+1,(float)(-y/re*gp));atomicAdd(gW+3*s+2,(float)(-z/re*gp));}
   gx-=gp*W[3*s]/re;gy-=gp*W[3*s+1]/re;gz-=gp*W[3*s+2]/re;
   gxe+=gp*W[3*s]/re;gre-=gp*projection/re;
  }
  if(gradmask&(1u<<1))atomicAdd(gA+s,(float)(gs*common));
  if(gradmask&(1u<<2))atomicAdd(gL+s,(float)(gc*pj*pe*loss*sh));
  double gpj=gc*L[s]*pe*loss*sh,gpe=gc*L[s]*pj*loss*sh;
  double gsh=gc*L[s]*pj*pe*loss;
  if(gradmask&(1u<<7)){
   atomicAdd(gshadow+s*(E+1)+sj,(float)(gsh*she));
   atomicAdd(gshadow+s*(E+1)+se,(float)(gsh*shj));
  }
  double gt=gc*L[s]*pj*pe*sh*loss*(-alpha+slope*slope*d)+gcentre*fs*2/c;
  if(d>0&&d<maxpath)gt+=gup*(classes-1)/maxpath;
  if(gradmask&(1u<<5))atomicAdd(gdelay+s*E+e,gcentre*fs*2);
  if(gaussian){
   if(gradmask&(1u<<6))atomicAdd(gchief+s,gcentre*fs*2);
   if(gradmask&(1u<<10))atomicAdd(gpath+s,(float)gt);
   if(gradmask&(1u<<11))atomicAdd(ggain+s,(float)gpj);
  }
  else{if(gradmask&(1u<<5))atomicAdd(gdelay+s*E+j,gcentre*fs*2);grj+=gt;}
  gre+=gt;
  float te=directivity*(x-ex[e])/(float)re;
  double dxe_port=gpe*sinc0_grad(te)*directivity*.05/((float)re*(float)re);
  gx+=dxe_port;gxe-=dxe_port;
  gre+=gpe*.05*(-sinc0_grad(te)*te-sinc0(te))/((float)re*(float)re);
  if(!gaussian){
   float tj=directivity*(x-ex[j])/(float)rj;
   double dxj_port=gpj*sinc0_grad(tj)*directivity*.05/((float)rj*(float)rj);
   gx+=dxj_port;gxj-=dxj_port;
   grj+=gpj*.05*(-sinc0_grad(tj)*tj-sinc0(tj))/((float)rj*(float)rj);
  }
  gx+=grj*dxj/rj+gre*dxe/re;gy+=grj*y/rj+gre*y/re;gz+=grj*z/rj+gre*z/re;
  gxj-=grj*dxj/rj;gxe-=gre*dxe/re;
  if(gradmask&(1u<<0)){atomicAdd(gq+3*s,(float)gx);atomicAdd(gq+3*s+1,(float)gy);atomicAdd(gq+3*s+2,(float)gz);}
  if(gradmask&(1u<<8)){atomicAdd(gex+j,(float)gxj);atomicAdd(gex+e,(float)gxe);}
 }
#ifdef MATERIAL_PARTIALS
 // Every block owns one row of this scratch through the sequential TX launches.
 // No contended global scalar atomics are needed for the compact controls.
 __shared__ double material_block[8][8];
#ifdef MATERIAL_SPECIAL_COUNT
 #pragma unroll
#endif
 for(int k=0;k<count;++k){
  double value=material_acc[k];
  for(int offset=16;offset>0;offset/=2)value+=__shfl_down_sync(0xffffffff,value,offset);
  if((threadIdx.x&31)==0)material_block[k][threadIdx.x/32]=value;
 }
 __syncthreads();
 if(threadIdx.x<count){
  double value=0;
  for(int warp=0;warp<blockDim.x/32;++warp)value+=material_block[threadIdx.x][warp];
  material_grads[blockIdx.x*10+threadIdx.x]+=value;
 }
#else
#ifdef MATERIAL_SPECIAL_COUNT
 #pragma unroll
#endif
 for(int k=0;k<count;++k){
  double value=material_acc[k];
  for(int offset=16;offset>0;offset/=2)value+=__shfl_down_sync(0xffffffff,value,offset);
  if((threadIdx.x&31)==0)atomicAdd(material_grads+k,value);
 }
#endif
 // Global material constants receive one update per block, avoiding a global
 // scalar atomic for every source-element pair. All lanes participate even
 // when their geometry/visibility branches skipped every pair.
 if(gradmask&(1u<<13)){
  __shared__ double alpha_block[256],slope_block[256];
  int lane=threadIdx.x;
  alpha_block[lane]=galpha;slope_block[lane]=gslope;
  __syncthreads();
  for(int stride=blockDim.x/2;stride>0;stride/=2){
   if(lane<stride){alpha_block[lane]+=alpha_block[lane+stride];slope_block[lane]+=slope_block[lane+stride];}
   __syncthreads();
  }
  if(lane==0){
#ifdef MATERIAL_PARTIALS
   material_grads[blockIdx.x*10+8]+=alpha_block[0];
   material_grads[blockIdx.x*10+9]+=slope_block[0];
#else
   atomicAdd(gconstants+2,alpha_block[0]);atomicAdd(gconstants+3,slope_block[0]);
#endif
  }
 }
}
