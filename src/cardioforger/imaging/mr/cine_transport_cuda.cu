#include <cuda_runtime.h>
#include <math.h>
// Fast transcendental precision is the normal inference policy. Differentiable
// history and independent numerical oracles retain strict transcendental math.
__device__ __forceinline__ float decay(float value) {
#ifdef CARDIAC_MR_STRICT_REFERENCE
 return expf(value);
#else
 return __expf(value);
#endif
}
__device__ __forceinline__ void rotation_pair(float angle,float* c,float* s) {
#ifdef CARDIAC_MR_STRICT_REFERENCE
 *c=cosf(angle);*s=sinf(angle);
#else
 __sincosf(angle,s,c);
#endif
}
struct V3 { float x,y,z; };
__device__ __forceinline__ float add(float a,float b) {return __fadd_rn(a,b);}
__device__ __forceinline__ float sub(float a,float b) {return __fsub_rn(a,b);}
__device__ __forceinline__ float mul(float a,float b) {return __fmul_rn(a,b);}
__device__ __forceinline__ float dot(V3 a,V3 b) {
 float v=__fmaf_rn(a.x,b.x,0.f);v=__fmaf_rn(a.y,b.y,v);return __fmaf_rn(a.z,b.z,v);
}
__device__ __forceinline__ V3 local(V3 p,const float* origin,const float* rotation) {
 if(!rotation)return p;
 V3 d={sub(p.x,origin[0]),sub(p.y,origin[1]),sub(p.z,origin[2])};
 return {dot(d,{rotation[0],rotation[3],rotation[6]}),dot(d,{rotation[1],rotation[4],rotation[7]}),dot(d,{rotation[2],rotation[5],rotation[8]})};
}
__device__ __forceinline__ float coordinate(float p,float base,float factor,int size) {
 float q=sub(mul(sub(p,base),factor),1.f);
 float v=mul(__fmaf_rn(add(q,1.f),(float)size,-1.f),.5f);
 return !isfinite(v)||v>2147483648.f||v< -2147483648.f ? -100.f:v;
}
struct Stencil {
 int ix,iy,iz;
 float wx[2],wy[2],wz[2],slope[3];
};

template<bool gradient>
__device__ __forceinline__ Stencil stencil(
 V3 p,const float* origin,const float* rotation,const float* factor,float spacing,
 int D,int H,int W,bool clamp) {
 V3 q=local(p,origin,rotation);
 float bases[3]={rotation?0.f:origin[0],rotation?0.f:origin[1],rotation?0.f:origin[2]};
 float points[3]={q.x,q.y,q.z},slope[3]={1.f,1.f,1.f};int sizes[3]={D,H,W};
 if(clamp) {
  #pragma unroll
  for(int j=0;j<3;++j) {
   float low=add(bases[j],mul(.5f,spacing)),high=add(bases[j],mul(sub((float)sizes[j],.5f),spacing));
   float v=points[j];
   if(gradient) {
    // Match Torch's half derivative at an exact clamp tie.
    slope[j]=(v<low||v>high)?0.f:((v==low||v==high)?.5f:1.f);
   }
   if(!isnan(v))points[j]=fminf(fmaxf(v,low),high);
  }
 }
 float x=coordinate(points[0],bases[0],factor[0],D),y=coordinate(points[1],bases[1],factor[1],H),z=coordinate(points[2],bases[2],factor[2],W);
 int ix=__float2int_rd(x),iy=__float2int_rd(y),iz=__float2int_rd(z);
 return {ix,iy,iz,{sub((float)(ix+1),x),sub(x,(float)ix)},
                  {sub((float)(iy+1),y),sub(y,(float)iy)},
                  {sub((float)(iz+1),z),sub(z,(float)iz)},
                  {slope[0],slope[1],slope[2]}};
}
__device__ __forceinline__ V3 sample(const float* a,const float* b,const float* c,const float* state,
 const Stencil& q,int D,int H,int W) {
 int ix=q.ix,iy=q.iy,iz=q.iz;
 const float *wx=q.wx,*wy=q.wy,*wz=q.wz;
 float sums[3]={0.f,0.f,0.f};
 #pragma unroll
 for(int d=0;d<2;++d) {
  #pragma unroll
  for(int h=0;h<2;++h) {
   #pragma unroll
   for(int w=0;w<2;++w) {
    if(ix+d>=0&&ix+d<D&&iy+h>=0&&iy+h<H&&iz+w>=0&&iz+w<W) {
     int k=((ix+d)*H+iy+h)*W+iz+w;
     float weight=mul(mul(wz[w],wy[h]),wx[d]);
     V3 v=state?V3{state[3*k],state[3*k+1],sub(state[3*k+2],1.f)}:V3{a[k],b[k],c[k]};
     sums[0]=__fmaf_rn(weight,v.x,sums[0]);sums[1]=__fmaf_rn(weight,v.y,sums[1]);sums[2]=__fmaf_rn(weight,v.z,sums[2]);
    }
   }
  }
 }
 return {sums[0],sums[1],state?add(sums[2],1.f):sums[2]};
}
template<bool use_stationary>
__device__ __forceinline__ void advance_values(const float* state,const float* velocity,const float* t1,const float* t2,const float* frequency,
 const float* positions,const float* origin,const float* rotation,const float* factor,const float* gradient,const float* moment,
 const bool* stationary,float* out,int n,int D,int H,int W,float spacing,float dt,float half_dt,float duration_ms,float gamma_factor,int mode) {
 for(int i=blockDim.x*blockIdx.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x) {
  V3 p={positions[3*i],positions[3*i+1],positions[3*i+2]};
  Stencil end_stencil=stencil<false>(p,origin,rotation,factor,spacing,D,H,W,true);
  V3 mid=p,departure=p,vm={0.f,0.f,0.f};
  Stencil middle_stencil=end_stencil;
  // A proven zero-velocity stencil has the same endpoint and midpoint.
  if(!use_stationary||!stationary[i]) {
   V3 end=sample(velocity,velocity+n,velocity+2*n,nullptr,end_stencil,D,H,W);
   mid={sub(p.x,mul(half_dt,end.x)),sub(p.y,mul(half_dt,end.y)),sub(p.z,mul(half_dt,end.z))};
   middle_stencil=stencil<false>(mid,origin,rotation,factor,spacing,D,H,W,true);
   vm=sample(velocity,velocity+n,velocity+2*n,nullptr,middle_stencil,D,H,W);
   departure={sub(p.x,mul(dt,vm.x)),sub(p.y,mul(dt,vm.y)),sub(p.z,mul(dt,vm.z))};
  }
  Stencil depart_stencil=stencil<false>(departure,origin,rotation,factor,spacing,D,H,W,false);
  V3 transported=sample(nullptr,nullptr,nullptr,state,depart_stencil,D,H,W);
  V3 properties=sample(t1,t2,frequency,nullptr,middle_stencil,D,H,W);
  float hz=properties.z;
  if(mode) {
   V3 g={gradient[0],gradient[1],gradient[2]};float extra;
   if(mode==2) {
    V3 effective={add(moment[0],mul(half_dt,g.x)),add(moment[1],mul(half_dt,g.y)),add(moment[2],mul(half_dt,g.z))};
    extra=-dot(vm,effective);
   } else extra=add(add(mul(mid.x,g.x),mul(mid.y,g.y)),mul(mid.z,g.z));
   hz=add(hz,mul(gamma_factor,extra));
  }
  float e1=decay(-__fdiv_rn(duration_ms,properties.x)),e2=decay(-__fdiv_rn(duration_ms,properties.y));
  float theta=mul(mul(0.006283185307179586f,hz),duration_ms);
  float c,s;rotation_pair(theta,&c,&s);float x=mul(transported.x,e2),y=mul(transported.y,e2);
  out[3*i]=sub(mul(c,x),mul(s,y));out[3*i+1]=add(mul(s,x),mul(c,y));out[3*i+2]=add(1.f,mul(sub(transported.z,1.f),e1));
 }
}

extern "C" __global__ void advance(const float* state,const float* velocity,const float* t1,const float* t2,const float* frequency,
 const float* positions,const float* origin,const float* rotation,const float* factor,const float* gradient,const float* moment,
 float* out,int n,int D,int H,int W,float spacing,float dt,float half_dt,float duration_ms,float gamma_factor,int mode) {
 advance_values<false>(state,velocity,t1,t2,frequency,positions,origin,rotation,factor,gradient,moment,
  nullptr,out,n,D,H,W,spacing,dt,half_dt,duration_ms,gamma_factor,mode);
}

extern "C" __global__ void advance_stationary(
 const float* state,const float* velocity,const float* t1,const float* t2,const float* frequency,
 const float* positions,const float* origin,const float* rotation,const float* factor,
 const float* gradient,const float* moment,const bool* stationary,float* out,
 int n,int D,int H,int W,float spacing,float dt,float half_dt,float duration_ms,float gamma_factor,int mode) {
 advance_values<true>(state,velocity,t1,t2,frequency,positions,origin,rotation,factor,gradient,moment,
  stationary,out,n,D,H,W,spacing,dt,half_dt,duration_ms,gamma_factor,mode);
}

extern "C" __global__ void rotate(const float* state,const float* excitation,const float* degrees_tensor,float* out,int n,float degrees,int sign) {
 float angle=mul(degrees_tensor?degrees_tensor[0]:degrees,0.017453292519943295f);
 for(int i=blockDim.x*blockIdx.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x) {
  float a=mul(mul(angle,excitation[i]),(float)sign);float c,s;rotation_pair(a,&c,&s);
  float x=state[3*i],y=state[3*i+1],z=state[3*i+2];
  out[3*i]=x;out[3*i+1]=sub(mul(y,c),mul(z,s));out[3*i+2]=add(mul(y,s),mul(z,c));
 }
}

// First-order adjoints of the same cell-centred RK2/Bloch discretization.
// Stencil values/coordinates use the forward's operation order and padding.
__device__ __forceinline__ V3 plus3(V3 a,V3 b) {return {a.x+b.x,a.y+b.y,a.z+b.z};}
__device__ __forceinline__ V3 scale3(V3 a,float s) {return {a.x*s,a.y*s,a.z*s};}
__device__ __forceinline__ float inner3(V3 a,V3 b) {return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ __forceinline__ V3 world_gradient(V3 v,const float* r) {
 if(!r)return v;
 return {r[0]*v.x+r[1]*v.y+r[2]*v.z,
         r[3]*v.x+r[4]*v.y+r[5]*v.z,
         r[6]*v.x+r[7]*v.y+r[8]*v.z};
}
__device__ __forceinline__ void atomic_nonzero(float* p,float x) {
 if(p && x!=0.f)atomicAdd(p,x);
}
__device__ __forceinline__ V3 sample_adjoint(
 const float* a,const float* b,const float* c,const float* state,
 float* ga,float* gb,float* gc,float* gs,const Stencil& q,V3 gout,
 const float* rotation,const float* factor,int D,int H,int W,bool need_coordinate,
 float* state_tile=nullptr,int first=0,V3* transported=nullptr) {
 int ix=q.ix,iy=q.iy,iz=q.iz;
 const float *wx=q.wx,*wy=q.wy,*wz=q.wz,*slope=q.slope;
 V3 gp={0.f,0.f,0.f},total={0.f,0.f,0.f};
 #pragma unroll
 for(int d=0;d<2;++d) {
  #pragma unroll
  for(int h=0;h<2;++h) {
   #pragma unroll
   for(int w=0;w<2;++w) {
    if(ix+d>=0&&ix+d<D&&iy+h>=0&&iy+h<H&&iz+w>=0&&iz+w<W) {
     int k=((ix+d)*H+iy+h)*W+iz+w;
     float weight=mul(mul(wz[w],wy[h]),wx[d]);
     if(state) {
      if(gs) {
       int offset=k-first;
       float* destination=(state_tile&&offset>=0&&offset<128)?state_tile+3*offset:gs+3*k;
       atomic_nonzero(destination,weight*gout.x);
       atomic_nonzero(destination+1,weight*gout.y);
       atomic_nonzero(destination+2,weight*gout.z);
      }
     } else {
      atomic_nonzero(ga?ga+k:nullptr,weight*gout.x);
      atomic_nonzero(gb?gb+k:nullptr,weight*gout.y);
      atomic_nonzero(gc?gc+k:nullptr,weight*gout.z);
     }
     if(need_coordinate || transported) {
      V3 v=state?V3{state[3*k],state[3*k+1],sub(state[3*k+2],1.f)}:V3{a[k],b[k],c[k]};
      if(transported) {
       total.x=__fmaf_rn(weight,v.x,total.x);
       total.y=__fmaf_rn(weight,v.y,total.y);
       total.z=__fmaf_rn(weight,v.z,total.z);
      }
      if(need_coordinate) {
       float dotg=inner3(v,gout);
       gp.x+=(d?1.f:-1.f)*mul(wz[w],wy[h])*dotg;
       gp.y+=(h?1.f:-1.f)*mul(wz[w],wx[d])*dotg;
       gp.z+=(w?1.f:-1.f)*mul(wy[h],wx[d])*dotg;
      }
     }
    }
   }
  }
 }
 if(transported)*transported={total.x,total.y,add(total.z,1.f)};
 gp.x*=slope[0]*factor[0]*((float)D*.5f);
 gp.y*=slope[1]*factor[1]*((float)H*.5f);
 gp.z*=slope[2]*factor[2]*((float)W*.5f);
 return world_gradient(gp,rotation);
}

extern "C" __global__ void set_tape_addresses(
 const float* s0,const float* s1,const float* s2,const float* s3,const float* s4,const float* s5,
 const float** out) {
 if(threadIdx.x==0) {out[0]=s0;out[1]=s1;out[2]=s2;out[3]=s3;out[4]=s4;out[5]=s5;}
}

extern "C" __global__ void advance_backward(
 const float* state,const float* velocity,const float* t1,const float* t2,const float* frequency,
 const float* positions,const float* origin,const float* rotation,const float* factor,
 const float* gradient,const float* moment,const float* gout,
 float* gs,float* gv,float* gt1,float* gt2,float* gf,float* effective_partial,const float* velocity_support,const float* const* taped_input,const float* unused,
 int n,int D,int H,int W,float spacing,float dt,float half_dt,float duration_ms,float gamma_factor,int mode) {
 if(taped_input)state=*taped_input;
 // One block owns a contiguous state tile. Local contributions share a
 // reduction before one global add per component; cross-tile ones scatter.
 __shared__ float state_tile[3*128];
 const int first=128*blockIdx.x, lane=threadIdx.x;
 for(int j=lane;j<3*128;j+=128)state_tile[j]=0.f;
 __syncthreads();
 V3 effective_sum={0.f,0.f,0.f};
 for(int i=blockDim.x*blockIdx.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x) {
  V3 g={gout[3*i],gout[3*i+1],gout[3*i+2]};
  if(g.x==0.f&&g.y==0.f&&g.z==0.f)continue;
  V3 p={positions[3*i],positions[3*i+1],positions[3*i+2]};
  Stencil end_stencil=stencil<true>(p,origin,rotation,factor,spacing,D,H,W,true);
  V3 end=sample(velocity,velocity+n,velocity+2*n,nullptr,end_stencil,D,H,W);
  V3 mid={sub(p.x,mul(half_dt,end.x)),sub(p.y,mul(half_dt,end.y)),sub(p.z,mul(half_dt,end.z))};
  Stencil middle_stencil=stencil<true>(mid,origin,rotation,factor,spacing,D,H,W,true);
  V3 vm=sample(velocity,velocity+n,velocity+2*n,nullptr,middle_stencil,D,H,W);
  V3 departure={sub(p.x,mul(dt,vm.x)),sub(p.y,mul(dt,vm.y)),sub(p.z,mul(dt,vm.z))};
  Stencil depart_stencil=stencil<true>(departure,origin,rotation,factor,spacing,D,H,W,false);
  V3 props=sample(t1,t2,frequency,nullptr,middle_stencil,D,H,W);
  V3 effective={0.f,0.f,0.f};float hz=props.z;
  if(mode) {
   effective={add(moment[0],mul(half_dt,gradient[0])),add(moment[1],mul(half_dt,gradient[1])),add(moment[2],mul(half_dt,gradient[2]))};
   hz=add(hz,mul(gamma_factor,-dot(vm,effective)));
  }
  float e1=decay(-__fdiv_rn(duration_ms,props.x)),e2=decay(-__fdiv_rn(duration_ms,props.y));
  float theta=mul(mul(0.006283185307179586f,hz),duration_ms),c,s;rotation_pair(theta,&c,&s);
  V3 gtransport={e2*(c*g.x+s*g.y),e2*(-s*g.x+c*g.y),e1*g.z};
  bool need_velocity=gv!=nullptr;
  if(need_velocity && velocity_support) {
   need_velocity=sample(velocity_support,velocity_support,velocity_support,nullptr,end_stencil,D,H,W).x>0.f
    || sample(velocity_support,velocity_support,velocity_support,nullptr,middle_stencil,D,H,W).x>0.f;
  }
  // The transport value and cotangent use the same state stencil.
  V3 transported;
  V3 gdeparture=sample_adjoint(nullptr,nullptr,nullptr,state,nullptr,nullptr,nullptr,gs,
   depart_stencil,gtransport,rotation,factor,D,H,W,need_velocity,state_tile,first,&transported);
  float x=mul(transported.x,e2),y=mul(transported.y,e2);
  float ox=sub(mul(c,x),mul(s,y)),oy=add(mul(s,x),mul(c,y));
  float ghz=0.006283185307179586f*duration_ms*(-oy*g.x+ox*g.y);
  if(effective_partial && mode)effective_sum=plus3(effective_sum,scale3(vm,-gamma_factor*ghz));
  V3 gprops={g.z*sub(transported.z,1.f)*e1*duration_ms/(props.x*props.x),
              (g.x*ox+g.y*oy)*duration_ms/(props.y*props.y),ghz};
  if(need_velocity||gt1||gt2||gf) {
   V3 gmid=sample_adjoint(t1,t2,frequency,nullptr,gt1,gt2,gf,nullptr,
    middle_stencil,gprops,rotation,factor,D,H,W,need_velocity);
   if(need_velocity) {
    V3 gvm=scale3(gdeparture,-dt);
    if(mode)gvm=plus3(gvm,scale3(effective,-gamma_factor*ghz));
    gmid=plus3(gmid,sample_adjoint(velocity,velocity+n,velocity+2*n,nullptr,gv,gv+n,gv+2*n,nullptr,
      middle_stencil,gvm,rotation,factor,D,H,W,true));
    sample_adjoint(velocity,velocity+n,velocity+2*n,nullptr,gv,gv+n,gv+2*n,nullptr,
      end_stencil,scale3(gmid,-half_dt),rotation,factor,D,H,W,false);
   }
  }
 }
 __syncthreads();
 if(gs && first+lane<n) {
  int index=3*(first+lane);
  atomic_nonzero(gs+index,state_tile[3*lane]);
  atomic_nonzero(gs+index+1,state_tile[3*lane+1]);
  atomic_nonzero(gs+index+2,state_tile[3*lane+2]);
 }
 if(effective_partial) {
  __shared__ float sums[3][128];
  sums[0][threadIdx.x]=effective_sum.x;sums[1][threadIdx.x]=effective_sum.y;sums[2][threadIdx.x]=effective_sum.z;
  __syncthreads();
  for(int stride=64;stride;stride>>=1) {
   if(threadIdx.x<stride)for(int c=0;c<3;c++)sums[c][threadIdx.x]+=sums[c][threadIdx.x+stride];
   __syncthreads();
  }
  if(threadIdx.x==0)for(int c=0;c<3;c++)effective_partial[3*blockIdx.x+c]=sums[c][0];
 }

}

extern "C" __global__ void rotate_backward(
 const float* state,const float* excitation,const float* degrees,const float* gout,
 float* gs,float* ge,float* partial,const float* unused,int n,int sign) {
 float deg=degrees[0],base=mul(deg,0.017453292519943295f),sum=0.f;
 for(int i=blockDim.x*blockIdx.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x) {
  float angle=mul(mul(base,excitation[i]),(float)sign),c,s;rotation_pair(angle,&c,&s);
  float gx=gout[3*i],gy=gout[3*i+1],gz=gout[3*i+2],y=state[3*i+1],z=state[3*i+2];
  if(gs) {gs[3*i]=gx;gs[3*i+1]=c*gy+s*gz;gs[3*i+2]=-s*gy+c*gz;}
  float ga=gy*(-s*y-c*z)+gz*(c*y-s*z);
  if(ge)ge[i]=ga*base*(float)sign;
  if(partial)sum+=ga*excitation[i]*0.017453292519943295f*(float)sign;
 }
 if(partial) {
  __shared__ float sums[128];sums[threadIdx.x]=sum;__syncthreads();
  for(int stride=64;stride;stride>>=1) {if(threadIdx.x<stride)sums[threadIdx.x]+=sums[threadIdx.x+stride];__syncthreads();}
  if(threadIdx.x==0)partial[blockIdx.x]=sums[0];
 }
}

// Full six-event pulse source interpolation from a block-local knot bank.
extern "C" __global__ void pulse_sources(const float* bank,const long long* indices,
 const float* weights,float* out,int n,int knots) {
 for(int j=blockIdx.x*blockDim.x+threadIdx.x;j<38*n;j+=gridDim.x*blockDim.x) {
  int q=j/n,i=j%n,slot,c;
  if(q==0){slot=0;c=7;}else if(q==37){slot=7;c=0;}
  else {slot=(q-1)/6+1;c=(q-1)%6+1;}
  float a=bank[(c*knots+indices[slot])*n+i],b=bank[(c*knots+indices[8+slot])*n+i];
  out[j]=add(a,mul(weights[slot],sub(b,a)));
 }
}
// Constant channels already contain their exact first-knot values. Refresh
// event frequency and the remaining variable cells in the same packed layout.
extern "C" __global__ void pulse_sources_sparse(const float* bank,const long long* indices,
 const float* weights,const long long* varying,float* out,int n,int knots,int changes) {
 int width=n+changes,total=2*n+6*width;
 for(int j=blockIdx.x*blockDim.x+threadIdx.x;j<total;j+=gridDim.x*blockDim.x) {
  int slot,c,i,q;
  if(j<n){slot=0;c=7;i=j;q=0;}
  else if(j<2*n){slot=7;c=0;i=j-n;q=37;}
  else {
   int event=(j-2*n)/width,offset=(j-2*n)%width;
   slot=event+1;
   if(offset<n){c=3;i=offset;}
   else {
    long long cell=varying[offset-n];
    int channel=cell/n;
    c=channel+1+(channel>=2);i=cell%n;
   }
   q=event*6+c;
  }
  float a=bank[(c*knots+indices[slot])*n+i],b=bank[(c*knots+indices[8+slot])*n+i];
  out[q*n+i]=add(a,mul(weights[slot],sub(b,a)));
 }
}
struct SourceGradientFields {const float* fields[26];};

__device__ __forceinline__ float source_cotangent(
 const SourceGradientFields& gradients,int channel,int slot,int n,int i) {
 int field=channel==0?25:channel==7?0:1+(slot-1)*4+min(channel-1,3);
 const float* values=gradients.fields[field];
 int offset=(channel>=4&&channel<=6)?(channel-4)*n+i:i;
 return values?values[offset]:0.f;
}

// With two locally remapped knots every recipe uses the same adjacent pair.
// Sum both halves in the original per-knot event order from one field load.
extern "C" __global__ void pulse_sources_backward_pair(const long long* unused_indices,
 const float* weights,const long long* accumulator,int n,int unused_knots,
 const __grid_constant__ SourceGradientFields gradients) {
 float* out=reinterpret_cast<float*>(accumulator[0]);
 int c=blockIdx.y;
 for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x) {
  float lower=0.f,upper=0.f;
  int first=c==0?7:c==7?0:1,last=c==0?8:c==7?1:7;
  for(int slot=first;slot<last;++slot) {
   float value=source_cotangent(gradients,c,slot,n,i);
   float weighted=mul(value,weights[slot]);
   lower=add(lower,sub(value,weighted));
   upper=add(upper,weighted);
  }
  int dst=2*c*n+i;
  // Cotangents outside the receive dependency can stay zero across the pulse.
  if(lower!=0.f)out[dst]=add(out[dst],lower);
  if(upper!=0.f)out[dst+n]=add(out[dst+n],upper);
 }
}

extern "C" __global__ void pulse_sources_backward(const long long* indices,
 const float* weights,const long long* accumulator,int n,int knots,
 const __grid_constant__ SourceGradientFields gradients) {
 float* out=reinterpret_cast<float*>(accumulator[0]);
 for(int j=blockIdx.x*blockDim.x+threadIdx.x;j<8*knots*n;j+=gridDim.x*blockDim.x) {
  int c=j/(knots*n),k=(j/n)%knots,i=j%n;float sum=0.f;
  int first=c==0?7:c==7?0:1,last=c==0?8:c==7?1:7;
  for(int slot=first;slot<last;++slot) {
   float value=source_cotangent(gradients,c,slot,n,i),upper=mul(value,weights[slot]);
   if(k==indices[slot])sum=add(sum,sub(value,upper));
   if(k==indices[8+slot])sum=add(sum,upper);
  }
  out[j]=add(out[j],sum);
 }
}

// Compare fused temporal and spatial sampling without materializing a pulse bank.
__device__ __forceinline__ V3 sample_knot_fields(
 const float* bank,int n,int knots,int ia,int ib,float fraction,int channel,
 const Stencil& q,int D,int H,int W) {
 int ix=q.ix,iy=q.iy,iz=q.iz;
 const float *wx=q.wx,*wy=q.wy,*wz=q.wz;
 float sums[3]={0.f,0.f,0.f};
 #pragma unroll
 for(int d=0;d<2;++d) {
  #pragma unroll
  for(int h=0;h<2;++h) {
   #pragma unroll
   for(int w=0;w<2;++w) {
    if(ix+d>=0&&ix+d<D&&iy+h>=0&&iy+h<H&&iz+w>=0&&iz+w<W) {
     int k=((ix+d)*H+iy+h)*W+iz+w;
     float weight=mul(mul(wz[w],wy[h]),wx[d]);
     V3 v;
     float* components[3]={&v.x,&v.y,&v.z};
     #pragma unroll
     for(int ch=0;ch<3;++ch) {
      float lower=bank[((channel+ch)*knots+ia)*n+k];
      float upper=bank[((channel+ch)*knots+ib)*n+k];
      *components[ch]=add(lower,mul(fraction,sub(upper,lower)));
     }
     sums[0]=__fmaf_rn(weight,v.x,sums[0]);sums[1]=__fmaf_rn(weight,v.y,sums[1]);sums[2]=__fmaf_rn(weight,v.z,sums[2]);
    }
   }
  }
 }
 return {sums[0],sums[1],sums[2]};
}
// If every knot has zero velocity at the endpoint's complete stencil,
// the midpoint and departure equal the endpoint for all six event durations.
extern "C" __global__ void stationary_positions(const bool* moving,const float* positions,
 const float* origin,const float* rotation,const float* factor,bool* stationary,
 int n,int D,int H,int W,float spacing) {
 for(int i=blockDim.x*blockIdx.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x) {
  V3 p={positions[3*i],positions[3*i+1],positions[3*i+2]};
  Stencil q=stencil<false>(p,origin,rotation,factor,spacing,D,H,W,true);
  bool active=false;
  #pragma unroll
  for(int d=0;d<2;++d) {
   #pragma unroll
   for(int h=0;h<2;++h) {
    #pragma unroll
    for(int w=0;w<2;++w) {
     int x=q.ix+d,y=q.iy+h,z=q.iz+w;
     if(x>=0&&x<D&&y>=0&&y<H&&z>=0&&z<W)active|=moving[(x*H+y)*W+z];
    }
   }
  }
  stationary[i]=!active;
 }
}

__device__ __forceinline__ float sample_knot_frequency(const float* bank,int n,int knots,
 int ia,int ib,float fraction,const Stencil& q,int D,int H,int W) {
 float result=0.f;
 #pragma unroll
 for(int d=0;d<2;++d) {
  #pragma unroll
  for(int h=0;h<2;++h) {
   #pragma unroll
   for(int w=0;w<2;++w) {
    int x=q.ix+d,y=q.iy+h,z=q.iz+w;
    if(x>=0&&x<D&&y>=0&&y<H&&z>=0&&z<W) {
     int k=(x*H+y)*W+z;
     float weight=mul(mul(q.wz[w],q.wy[h]),q.wx[d]);
     float lower=bank[(3*knots+ia)*n+k],upper=bank[(3*knots+ib)*n+k];
     result=__fmaf_rn(weight,add(lower,mul(fraction,sub(upper,lower))),result);
    }
   }
  }
 }
 return result;
}

extern "C" __global__ void cache_relaxation_factors(
 const float* t1,const float* t2,const float* positions,const float* origin,const float* rotation,
 const float* factor,float* out,int n,int D,int H,int W,float spacing,float duration_ms) {
 for(int i=blockDim.x*blockIdx.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x) {
  const V3 p={positions[3*i],positions[3*i+1],positions[3*i+2]};
  const Stencil q=stencil<false>(p,origin,rotation,factor,spacing,D,H,W,true);
  const V3 prop=sample(t1,t2,t2,nullptr,q,D,H,W);
  out[i]=decay(-__fdiv_rn(duration_ms,prop.x));
  out[n+i]=decay(-__fdiv_rn(duration_ms,prop.y));
 }
}

extern "C" __global__ void set_value_tape_base(float* tape,float** base) {
 if(threadIdx.x==0)base[0]=tape;
}

extern "C" __global__ void advance_from_knot_fields(const float* state,const float* bank,const long long* indices,const float* weights,
 const float* positions,const float* origin,const float* rotation,const float* factor,const float* gradient,const float* moment,
 const bool* stationary,const bool* cached,const float* relaxation,float* const* tape_base,float* out,int n,int D,int H,int W,float spacing,float dt,float half_dt,float duration_ms,float gamma_factor,int mode,int knots,int slot,int tape_output,int mirror_output) {
 float* saved=tape_base?*tape_base:nullptr;
 // A retained event feeds the next transport directly. Echo readout still
 // consumes its ordinary captured tensor, so mirror that one event.
 if(saved && slot>1)state=saved+(size_t)(slot-2)*3*n;
 float* destination=saved && tape_output?saved+(size_t)(slot-1)*3*n:out;
 bool mirror=mirror_output && destination!=out;
 const int ia=indices[slot],ib=indices[8+slot];
 const float fraction=weights[slot];
 for(int i=blockDim.x*blockIdx.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x) {
  V3 p={positions[3*i],positions[3*i+1],positions[3*i+2]};
  Stencil end_stencil=stencil<false>(p,origin,rotation,factor,spacing,D,H,W,true);
  V3 vm={0.f,0.f,0.f},mid=p,departure=p;
  Stencil middle_stencil=end_stencil;
  if(!stationary[i]) {
   V3 end=sample_knot_fields(bank,n,knots,ia,ib,fraction,4,end_stencil,D,H,W);
   mid={sub(p.x,mul(half_dt,end.x)),sub(p.y,mul(half_dt,end.y)),sub(p.z,mul(half_dt,end.z))};
   middle_stencil=stencil<false>(mid,origin,rotation,factor,spacing,D,H,W,true);
   vm=sample_knot_fields(bank,n,knots,ia,ib,fraction,4,middle_stencil,D,H,W);
   departure={sub(p.x,mul(dt,vm.x)),sub(p.y,mul(dt,vm.y)),sub(p.z,mul(dt,vm.z))};
  }
  Stencil depart_stencil=stencil<false>(departure,origin,rotation,factor,spacing,D,H,W,false);
  V3 transported=sample(nullptr,nullptr,nullptr,state,depart_stencil,D,H,W);
  float hz,e1,e2;
  if(cached[i]) {
   hz=sample_knot_frequency(bank,n,knots,ia,ib,fraction,middle_stencil,D,H,W);
   e1=relaxation[i];e2=relaxation[n+i];
  } else {
   V3 properties=sample_knot_fields(bank,n,knots,ia,ib,fraction,1,middle_stencil,D,H,W);
   hz=properties.z;
   e1=decay(-__fdiv_rn(duration_ms,properties.x));
   e2=decay(-__fdiv_rn(duration_ms,properties.y));
  }
  if(mode) {
   V3 g={gradient[0],gradient[1],gradient[2]};float extra;
   if(mode==2) {
    V3 effective={add(moment[0],mul(half_dt,g.x)),add(moment[1],mul(half_dt,g.y)),add(moment[2],mul(half_dt,g.z))};
    extra=-dot(vm,effective);
   } else extra=add(add(mul(mid.x,g.x),mul(mid.y,g.y)),mul(mid.z,g.z));
   hz=add(hz,mul(gamma_factor,extra));
  }
  float theta=mul(mul(0.006283185307179586f,hz),duration_ms);
  float c,s;rotation_pair(theta,&c,&s);float x=mul(transported.x,e2),y=mul(transported.y,e2);
  float ox=sub(mul(c,x),mul(s,y)),oy=add(mul(s,x),mul(c,y)),oz=add(1.f,mul(sub(transported.z,1.f),e1));
  destination[3*i]=ox;destination[3*i+1]=oy;destination[3*i+2]=oz;
  if(mirror){out[3*i]=ox;out[3*i+1]=oy;out[3*i+2]=oz;}
 }
}

extern "C" __global__ void pulse_receive_fields(
 const float* bank,const long long* indices,const float* weights,float* out,int n,int knots,int acquired) {
 for(int j=blockIdx.x*blockDim.x+threadIdx.x;j<(1+acquired)*n;j+=gridDim.x*blockDim.x) {
  int slot=j<n?0:7,c=j<n?7:0,i=j%n;
  float a=bank[(c*knots+indices[slot])*n+i],b=bank[(c*knots+indices[8+slot])*n+i];
  out[j]=add(a,mul(weights[slot],sub(b,a)));
 }
}
