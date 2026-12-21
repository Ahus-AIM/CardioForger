// Thorax straight-ray attenuation. Same body intervals, clipping samples and
// float64/float32 split as bodies.py and the test-only analytic shadow reference.
#define INF_D __longlong_as_double(0x7ff0000000000000ULL)
struct Interval { double first,last; };
__device__ Interval empty_interval(){return {INF_D,-INF_D};}
__device__ Interval valid_interval(double a,double b,bool valid){
    return valid ? Interval{a,b} : empty_interval();
}
__device__ double dot3d(const double* a,const double* b){
    return (a[0]*b[0]+a[2]*b[2])+a[1]*b[1];
}
__device__ float norm3f(const float* a){
    return sqrtf((a[0]*a[0]+a[2]*a[2])+a[1]*a[1]);
}
__device__ void row_product(const double* x,const double* m,double* y,bool transpose){
    for(int j=0;j<3;++j) {
        int a=transpose?3*j:j,b=transpose?3*j+1:3+j,c=transpose?3*j+2:6+j;
        y[j]=(x[0]*m[a]+x[1]*m[b])+x[2]*m[c];
    }
}
// Packet: origin[0:3], axes[3:12], R[12:21], pivot[21:24], tau[24:27],
// torso centre[27:30], inner half[30:33], radius[33], cavity depth[34],
// exclusion origin[35:38], spacing[38], far[39], exclusion threshold[40].
__device__ void reference_body(const double* x,const double* g,double* out){
    double rel[3],body[3],posed[3];
    for(int k=0;k<3;++k)rel[k]=x[k]-g[k];
    row_product(rel,g+3,body,true);
    for(int k=0;k<3;++k)posed[k]=(body[k]-g[21+k])-g[24+k];
    row_product(posed,g+12,out,false);
    for(int k=0;k<3;++k)out[k]+=g[21+k];
}
__device__ void posed_world(const double* u,const double* g,double* out){
    double rel[3],posed[3],body[3];
    for(int k=0;k<3;++k)rel[k]=u[k]-g[21+k];
    row_product(rel,g+12,posed,true);
    for(int k=0;k<3;++k)body[k]=(posed[k]+g[21+k])+g[24+k];
    row_product(body,g+3,out,false);
    for(int k=0;k<3;++k)out[k]+=g[k];
}
__device__ Interval quadric(const double* o,const double* d,const double* c,const double* s){
    double oo[3],dd[3];
    for(int k=0;k<3;++k){oo[k]=(o[k]-c[k])*s[k];dd[k]=d[k]*s[k];}
    double a=dot3d(dd,dd),b=dot3d(oo,dd),cc=dot3d(oo,oo)-1.0;
    double disc=b*b-a*cc,root=sqrt(fmax(disc,0.0)),safe=fmax(a,1e-12);
    return valid_interval((-b-root)/safe,(-b+root)/safe,disc>0.0 && a>1e-12);
}
__device__ Interval slab(const double* o,const double* d,const double* low,
                         const double* high,int axis){
    double first=-INF_D,last=INF_D;bool valid=true;
    for(int k=0;k<3;++k) {
        if(axis>=0 && k!=axis)continue;
        bool parallel=fabs(d[k])<1e-12;double safe=parallel?1.0:d[k];
        double a=(low[k]-o[k])/safe,b=(high[k]-o[k])/safe;
        first=fmax(first,parallel?-INF_D:fmin(a,b));
        last=fmin(last,parallel?INF_D:fmax(a,b));
        valid=valid && (!parallel || (o[k]>=low[k] && o[k]<=high[k]));
    }
    return valid_interval(first,last,valid && last>first);
}
__device__ Interval cylinder(const double* o,const double* d,const double* c,
                             double radius,double half,int axis){
    double s[3],lo[3],hi[3];
    for(int k=0;k<3;++k){s[k]=k==axis?0.0:1.0/radius;lo[k]=c[k]-half;hi[k]=c[k]+half;}
    Interval a=quadric(o,d,c,s),b=slab(o,d,lo,hi,axis);
    double first=fmax(a.first,b.first),last=fmin(a.last,b.last);
    return valid_interval(first,last,last>first);
}
// Body row: kind, sampled-organ flag, centre(3), parameters(3), axis, dB coefficient.
__device__ Interval body_interval(const double* b,const double* o,const double* d){
    int kind=(int)b[0],axis=(int)b[8];const double* c=b+2;
    if(kind==0) {
        double lo[3],hi[3];for(int k=0;k<3;++k){lo[k]=c[k]-b[5+k];hi[k]=c[k]+b[5+k];}
        return slab(o,d,lo,hi,-1);
    }
    if(kind==1 || kind==2) {
        Interval result=cylinder(o,d,c,b[5],b[6],axis);
        if(kind==1)return result;
        double scale[3]={1.0/b[5],1.0/b[5],1.0/b[5]};
        for(int sign=-1;sign<=1;sign+=2) {
            double cap[3]={
                axis==0 ? c[0]+sign*b[6] : c[0],
                axis==1 ? c[1]+sign*b[6] : c[1],
                axis==2 ? c[2]+sign*b[6] : c[2]};
            Interval sphere=quadric(o,d,cap,scale);
            result.first=fmin(result.first,sphere.first);result.last=fmax(result.last,sphere.last);
        }
        return result;
    }
    double scale[3]={1.0/b[5],1.0/b[6],1.0/b[7]};
    return quadric(o,d,c,scale);
}
__device__ bool in_organ(const double* u,const double* b){
    float p[3];for(int k=0;k<3;++k)p[k]=(float(u[k])-float(b[2+k]))/float(b[5+k]);
    // Only the sign of Ellipsoid.sdf is read. Its sign equals norm(p)<1,
    // including the explicitly negative centre branch (all radii are positive).
    return norm3f(p)<1.0f;
}
__device__ bool in_cavity(const double* u,const double* g){
    float q[3],positive[3];
    for(int k=0;k<3;++k){q[k]=fabsf(float(u[k])-float(g[27+k]))-float(g[30+k]);positive[k]=fmaxf(q[k],0.0f);}
    float sdf=(norm3f(positive)+fminf(fmaxf(q[0],fmaxf(q[1],q[2])),0.0f))-float(g[33]);
    return sdf<=float(-g[34]);
}
__device__ bool excluded(const double* world,const double* g,const float* field,int nx,int ny,int nz){
    double ax=floor((world[0]-g[35])*(1.0/g[38])),ay=floor((world[1]-g[36])*(1.0/g[38])),az=floor((world[2]-g[37])*(1.0/g[38]));
    bool inside=ax>=0 && ay>=0 && az>=0 && ax<nx && ay<ny && az<nz;
    float distance=inside ? field[((long long)ax*ny+(int)ay)*nz+(int)az] : float(g[39]);
    return distance<float(g[40]);
}

// First derivatives of the selected intervals with respect to (origin,direction).
// Sample and exclusion membership are intentionally Boolean, as in Torch replay.
struct D6 { double v,g[6];
 __device__ D6(double value=0):v(value){for(int k=0;k<6;++k)g[k]=0;}
};
__device__ D6 variable(double value,int index){D6 out(value);out.g[index]=1;return out;}
__device__ D6 operator+(D6 a,D6 b){D6 out(a.v+b.v);for(int k=0;k<6;++k)out.g[k]=a.g[k]+b.g[k];return out;}
__device__ D6 operator-(D6 a,D6 b){D6 out(a.v-b.v);for(int k=0;k<6;++k)out.g[k]=a.g[k]-b.g[k];return out;}
__device__ D6 operator*(D6 a,D6 b){D6 out(a.v*b.v);for(int k=0;k<6;++k)out.g[k]=a.g[k]*b.v+a.v*b.g[k];return out;}
__device__ D6 operator/(D6 a,D6 b){D6 out(a.v/b.v);for(int k=0;k<6;++k)out.g[k]=(a.g[k]-out.v*b.g[k])/b.v;return out;}
__device__ D6 dmin(D6 a,D6 b){if(a.v<b.v)return a;if(a.v>b.v)return b;D6 out(a.v);for(int k=0;k<6;++k)out.g[k]=.5*(a.g[k]+b.g[k]);return out;}
__device__ D6 dmax(D6 a,D6 b){if(a.v>b.v)return a;if(a.v<b.v)return b;D6 out(a.v);for(int k=0;k<6;++k)out.g[k]=.5*(a.g[k]+b.g[k]);return out;}
__device__ D6 dsqrt(D6 a){D6 out(sqrt(a.v));if(out.v>0)for(int k=0;k<6;++k)out.g[k]=a.g[k]/(2*out.v);return out;}
__device__ D6 ddot(const D6* a,const D6* b){return (a[0]*b[0]+a[2]*b[2])+a[1]*b[1];}
struct DInterval {D6 first,last;};
__device__ DInterval dempty(){return {D6(INF_D),D6(-INF_D)};}
__device__ DInterval dquadric(const D6* o,const D6* d,const double* c,const double* scale,int* errors){
 D6 oo[3],dd[3];for(int k=0;k<3;++k){oo[k]=(o[k]-D6(c[k]))*D6(scale[k]);dd[k]=d[k]*D6(scale[k]);}
 D6 a=ddot(dd,dd),b=ddot(oo,dd),cc=ddot(oo,oo)-D6(1);
 D6 disc=b*b-a*cc;
 if(disc.v==0 && a.v>1e-12){double t=-b.v/a.v;if(t>=0 && t<=1)atomicExch(errors,1);}
 if(!(disc.v>0 && a.v>1e-12))return dempty();
 D6 root=dsqrt(disc),negative=D6(0)-b;
 return {(negative-root)/a,(negative+root)/a};
}
__device__ DInterval dslab(const D6* o,const D6* d,const double* low,const double* high,int axis){
 D6 first(-INF_D),last(INF_D);bool valid=true;
 for(int k=0;k<3;++k){
  if(axis>=0 && k!=axis)continue;
  bool parallel=fabs(d[k].v)<1e-12;
  if(parallel){valid&=o[k].v>=low[k] && o[k].v<=high[k];continue;}
  D6 a=(D6(low[k])-o[k])/d[k],b=(D6(high[k])-o[k])/d[k];
  first=dmax(first,dmin(a,b));last=dmin(last,dmax(a,b));
 }
 return valid && last.v>first.v?DInterval{first,last}:dempty();
}
__device__ DInterval dcylinder(const D6* o,const D6* d,const double* c,double radius,double half,int axis,int* errors){
 double scale[3],lo[3],hi[3];
 for(int k=0;k<3;++k){scale[k]=k==axis?0:1/radius;lo[k]=c[k]-half;hi[k]=c[k]+half;}
 DInterval a=dquadric(o,d,c,scale,errors),b=dslab(o,d,lo,hi,axis);
 D6 first=dmax(a.first,b.first),last=dmin(a.last,b.last);
 return last.v>first.v?DInterval{first,last}:dempty();
}
__device__ DInterval dbody(const double* b,const D6* o,const D6* d,int* errors){
 int kind=(int)b[0],axis=(int)b[8];const double* c=b+2;
 if(kind==0){double lo[3],hi[3];for(int k=0;k<3;++k){lo[k]=c[k]-b[5+k];hi[k]=c[k]+b[5+k];}return dslab(o,d,lo,hi,-1);}
 if(kind==1 || kind==2){
  DInterval parts[3];parts[0]=dcylinder(o,d,c,b[5],b[6],axis,errors);
  if(kind==1)return parts[0];
  double scale[3]={1/b[5],1/b[5],1/b[5]};
  for(int s=0;s<2;++s){double cap[3]={c[0],c[1],c[2]};cap[axis]+=(s==0?-1:1)*b[6];parts[s+1]=dquadric(o,d,cap,scale,errors);}
  double first=fmin(parts[0].first.v,fmin(parts[1].first.v,parts[2].first.v));
  double last=fmax(parts[0].last.v,fmax(parts[1].last.v,parts[2].last.v));
  D6 entry(first),exit(last);int count_first=0,count_last=0;
  for(int s=0;s<3;++s){
   if(parts[s].first.v==first){++count_first;for(int k=0;k<6;++k)entry.g[k]+=parts[s].first.g[k];}
   if(parts[s].last.v==last){++count_last;for(int k=0;k<6;++k)exit.g[k]+=parts[s].last.g[k];}
  }
  for(int k=0;k<6;++k){entry.g[k]/=count_first;exit.g[k]/=count_last;}
  return {entry,exit};
 }
 double scale[3]={1/b[5],1/b[6],1/b[7]};return dquadric(o,d,c,scale,errors);
}

template<typename Upstream,bool Batched=false> __device__ void backward_shadow(
 const double* points,long long n,const double* origin,const double* geometry,const double* bodies,int nb,
 const float* field,int nx,int ny,int nz,int samples,const Upstream* upstream,
 double* grad_points,double* grad_origin,int need_points,int need_origin,int skip_zero,int* errors,int origin_count=1){
 int port=Batched?(int)blockIdx.y:0;
 double origin_sum[3]={0,0,0};
 for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=(long long)gridDim.x*blockDim.x){
  long long upstream_index=Batched?i*origin_count+port:i;
  if(skip_zero && upstream[upstream_index]==0)continue;
  double o[3],x[3],d[3];reference_body(origin+3*port,geometry,o);reference_body(points+3*i,geometry,x);
  D6 od[3],dd[3];for(int k=0;k<3;++k){d[k]=x[k]-o[k];od[k]=variable(o[k],k);dd[k]=variable(d[k],k+3);}
  D6 length=dsqrt(ddot(dd,dd)),db;
  for(int j=0;j<nb;++j){
   const double* b=bodies+10*j;if(b[9]==0)continue;
   DInterval interval=dbody(b,od,dd,errors);
   D6 first=interval.first.v<0?D6(0):interval.first,last=interval.last.v>1?D6(1):interval.last;
   D6 fraction=last-first;
   if(!isfinite(fraction.v)||fraction.v<0)fraction=D6(0);
   if(b[1]!=0){
    if(!isfinite(interval.first.v)||last.v<=first.v)fraction=D6(0);
    else{
     int member=0;
     for(int s=0;s<samples;++s){
      double fraction_sample=(double(s)+.5)/samples;
      double t=first.v+(last.v-first.v)*fraction_sample,u[3],world[3];
      for(int k=0;k<3;++k)u[k]=o[k]+t*d[k];
      if(!in_organ(u,b)||!in_cavity(u,geometry))continue;
      posed_world(u,geometry,world);member+=!excluded(world,geometry,field,nx,ny,nz);
     }
     fraction=D6(double(member)/samples)*(last-first);
    }
   }
   db=db+(D6(b[9])*(fraction*length))*D6(100);
  }
  double scale=double(upstream[upstream_index])*pow(10.0,-db.v/20)*(-log(10.0)/20),gx[3],go[3],intermediate[3],world[3];
  for(int k=0;k<3;++k){gx[k]=scale*db.g[k+3];go[k]=scale*(db.g[k]-db.g[k+3]);}
  if(need_points){row_product(gx,geometry+12,intermediate,true);row_product(intermediate,geometry+3,world,false);for(int k=0;k<3;++k){if(Batched)atomicAdd(grad_points+3*i+k,world[k]);else grad_points[3*i+k]=world[k];}}
  if(need_origin){row_product(go,geometry+12,intermediate,true);row_product(intermediate,geometry+3,world,false);for(int k=0;k<3;++k)origin_sum[k]+=world[k];}
 }
 if(need_origin)for(int k=0;k<3;++k){
  double value=origin_sum[k];for(int offset=16;offset>0;offset/=2)value+=__shfl_down_sync(0xffffffff,value,offset);
  if((threadIdx.x&31)==0)atomicAdd(grad_origin+3*port+k,value);
 }
}
#define BACKWARD_SHADOW(NAME,TYPE) \
extern "C" __global__ void NAME(const double* points,long long n,const double* origin,const double* geometry,const double* bodies,int nb, \
const float* field,int nx,int ny,int nz,int samples,const TYPE* upstream,double* gp,double* go,int np,int no,int skip_zero,int* errors){ \
backward_shadow(points,n,origin,geometry,bodies,nb,field,nx,ny,nz,samples,upstream,gp,go,np,no,skip_zero,errors);}
BACKWARD_SHADOW(thorax_shadow_backward_f32,float)
BACKWARD_SHADOW(thorax_shadow_backward_f64,double)

#define BATCH_BACKWARD_SHADOW(NAME,TYPE) \
extern "C" __global__ void NAME(const double* points,long long n,const double* origins,int origin_count,const double* geometry,const double* bodies,int nb, \
const float* field,int nx,int ny,int nz,int samples,const TYPE* upstream,double* gp,double* go,int np,int no,int skip_zero,int* errors){ \
backward_shadow<TYPE,true>(points,n,origins,geometry,bodies,nb,field,nx,ny,nz,samples,upstream,gp,go,np,no,skip_zero,errors,origin_count);}
BATCH_BACKWARD_SHADOW(thorax_shadow_batch_backward_f32,float)
BATCH_BACKWARD_SHADOW(thorax_shadow_batch_backward_f64,double)
