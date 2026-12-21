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
// FP32 intervals enclose each retained FP64 operation. Endpoints are FP32
// numbers (exactly representable in FP64), so FP64 RN cannot round outside
// an outward FP32 enclosure. These filters only skip proven zero chords or
// choose a uniquely enclosed original lattice cell; optical arithmetic stays FP64.
struct FI { float lo,hi; };
__device__ FI fi_all(){float v=__int_as_float(0x7f800000);return {-v,v};}
__device__ FI fi(float a){return {a,a};}
__device__ FI fi64(double a){return isnan(a)?fi_all():FI{__double2float_rd(a),__double2float_ru(a)};}
__device__ FI bounded(float lo,float hi){return isnan(lo)||isnan(hi)?fi_all():FI{lo,hi};}
__device__ FI fadd(FI a,FI b){return bounded(__fadd_rd(a.lo,b.lo),__fadd_ru(a.hi,b.hi));}
__device__ FI fsub(FI a,FI b){return bounded(__fsub_rd(a.lo,b.hi),__fsub_ru(a.hi,b.lo));}
__device__ FI fneg(FI a){return {-a.hi,-a.lo};}
__device__ FI fmin_i(FI a,FI b){return {fminf(a.lo,b.lo),fminf(a.hi,b.hi)};}
__device__ FI fmax_i(FI a,FI b){return {fmaxf(a.lo,b.lo),fmaxf(a.hi,b.hi)};}
__device__ FI fmul(FI a,FI b){
    float l0=__fmul_rd(a.lo,b.lo),l1=__fmul_rd(a.lo,b.hi),l2=__fmul_rd(a.hi,b.lo),l3=__fmul_rd(a.hi,b.hi);
    float h0=__fmul_ru(a.lo,b.lo),h1=__fmul_ru(a.lo,b.hi),h2=__fmul_ru(a.hi,b.lo),h3=__fmul_ru(a.hi,b.hi);
    if(isnan(l0)||isnan(l1)||isnan(l2)||isnan(l3)||isnan(h0)||isnan(h1)||isnan(h2)||isnan(h3))return fi_all();
    return {fminf(fminf(l0,l1),fminf(l2,l3)),fmaxf(fmaxf(h0,h1),fmaxf(h2,h3))};
}
__device__ FI fsquare(FI a){
    if(a.lo>=0)return bounded(__fmul_rd(a.lo,a.lo),__fmul_ru(a.hi,a.hi));
    if(a.hi<=0)return bounded(__fmul_rd(a.hi,a.hi),__fmul_ru(a.lo,a.lo));
    return {0,fmaxf(__fmul_ru(a.lo,a.lo),__fmul_ru(a.hi,a.hi))};
}
__device__ FI fdiv(FI a,FI b){
    if(b.hi<0){a=fneg(a);b=fneg(b);}
    if(!(b.lo>0))return fi_all();
    return bounded(__fdiv_rd(a.lo,a.lo>=0?b.hi:b.lo),__fdiv_ru(a.hi,a.hi<=0?b.hi:b.lo));
}
__device__ FI fsqrt_i(FI a){return bounded(__fsqrt_rd(fmaxf(a.lo,0)),__fsqrt_ru(fmaxf(a.hi,0)));}
__device__ FI fdot(const FI* a,const FI* b){return fadd(fadd(fmul(a[0],b[0]),fmul(a[2],b[2])),fmul(a[1],b[1]));}
struct Span {float lo,hi;};
__device__ Span unknown_span(){float v=__int_as_float(0x7f800000);return {-v,v};}
__device__ Span empty_span(){float v=__int_as_float(0x7f800000);return {v,-v};}
__device__ Span span_intersect(Span a,Span b){return {fmaxf(a.lo,b.lo),fminf(a.hi,b.hi)};}
__device__ Span span_union(Span a,Span b){return {fminf(a.lo,b.lo),fmaxf(a.hi,b.hi)};}
__device__ Span quadric_span(const FI* o,const FI* d,const FI* c,const FI* scale){
    FI oo[3],dd[3];
    #pragma unroll
    for(int k=0;k<3;++k){oo[k]=fmul(fsub(o[k],c[k]),scale[k]);dd[k]=fmul(d[k],scale[k]);}
    FI a=fdot(dd,dd),b=fdot(oo,dd),cc=fsub(fdot(oo,oo),fi(1));
    FI disc=fsub(fsquare(b),fmul(a,cc));
    // Lower FP32 neighbour of the reference's double 1e-12 threshold.
    if(disc.hi<=0 || a.hi<=0x1.197998p-40f)return empty_span();
    FI root=fsqrt_i(fmax_i(disc,fi(0))),safe=fmax_i(a,fi64(1e-12));
    return {fdiv(fsub(fneg(b),root),safe).lo,fdiv(fadd(fneg(b),root),safe).hi};
}
__device__ Span slab_span(const FI* o,const FI* d,const FI* low,const FI* high,int axis){
    Span result=unknown_span();
    #pragma unroll
    for(int k=0;k<3;++k){
        if(axis>=0 && k!=axis)continue;
        float maximum=fmaxf(fabsf(d[k].lo),fabsf(d[k].hi));
        if(maximum<0x1.197998p-40f){
            if(o[k].hi<low[k].lo || o[k].lo>high[k].hi)return empty_span();
            continue;
        }
        // Ambiguous parallel threshold/cross-zero: this axis cannot reject.
        if(!(d[k].lo>=0x1.19799ap-40f || d[k].hi<=-0x1.19799ap-40f))continue;
        FI a=fdiv(fsub(low[k],o[k]),d[k]),b=fdiv(fsub(high[k],o[k]),d[k]);
        result=span_intersect(result,{fmin_i(a,b).lo,fmax_i(a,b).hi});
    }
    return result;
}
__device__ Span cylinder_span(const FI* o,const FI* d,const FI* c,FI radius,FI half,int axis,FI inverse){
    FI scale[3],lo[3],hi[3];
    #pragma unroll
    for(int k=0;k<3;++k){scale[k]=k==axis?fi(0):inverse;lo[k]=fsub(c[k],half);hi[k]=fadd(c[k],half);}
    return span_intersect(quadric_span(o,d,c,scale),slab_span(o,d,lo,hi,axis));
}
__device__ bool body_may_cross(const double* body,const FI* packed,const FI* o,const FI* d){
    int kind=(int)body[0],axis=(int)body[8];const FI* c=packed+2;Span result;
    if(kind==0){
        FI lo[3],hi[3];
        #pragma unroll
        for(int k=0;k<3;++k){lo[k]=fsub(c[k],packed[5+k]);hi[k]=fadd(c[k],packed[5+k]);}
        result=slab_span(o,d,lo,hi,-1);
    }else if(kind==1 || kind==2){
        result=cylinder_span(o,d,c,packed[5],packed[6],axis,packed[10]);
        if(kind==2){
            FI scale[3]={packed[10],packed[10],packed[10]};
            for(int sign=-1;sign<=1;sign+=2){
                FI cap[3];
                #pragma unroll
                for(int k=0;k<3;++k)cap[k]=k==axis?fadd(c[k],fmul(fi(float(sign)),packed[6])):c[k];
                result=span_union(result,quadric_span(o,d,cap,scale));
            }
        }
    }else result=quadric_span(o,d,c,packed+10);
    return !(result.hi<=0 || result.lo>=1 || result.hi<=result.lo);
}
__device__ void interval_row(const FI* x,const FI* matrix,FI* y,bool transpose){
    #pragma unroll
    for(int j=0;j<3;++j){int a=transpose?3*j:j,b=transpose?3*j+1:3+j,c=transpose?3*j+2:6+j;
        y[j]=fadd(fadd(fmul(x[0],matrix[a]),fmul(x[1],matrix[b])),fmul(x[2],matrix[c]));}
}
__device__ void interval_world(const double* u,const FI* g,FI* out){
    FI rel[3],posed[3],body[3];
    #pragma unroll
    for(int k=0;k<3;++k)rel[k]=fsub(fi64(u[k]),g[21+k]);
    // The immutable packet's respiratory matrix is exactly Rx(angle). Its
    // zero products and multiplication by one are exact for finite reference
    // coordinates; omit those operations only in this enclosing filter.
    // The original FP64 transform remains the ambiguous-cell fallback.
    posed[0]=rel[0];
    posed[1]=fadd(fmul(rel[1],g[16]),fmul(rel[2],g[17]));
    posed[2]=fadd(fmul(rel[1],g[19]),fmul(rel[2],g[20]));
    #pragma unroll
    for(int k=0;k<3;++k)body[k]=fadd(fadd(posed[k],g[21+k]),g[24+k]);
    interval_row(body,g+3,out,false);
    #pragma unroll
    for(int k=0;k<3;++k)out[k]=fadd(out[k],g[k]);
}
__device__ bool interval_excluded(const double* u,const double* geometry,const FI* g,
    const float* field,int nx,int ny,int nz,bool& fallback){
    FI world[3];interval_world(u,g,world);int shape[3]={nx,ny,nz},cell[3];bool unique=true;
    #pragma unroll
    for(int k=0;k<3;++k){
        FI coordinate=fmul(fsub(world[k],g[35+k]),g[41]);
        // One certainly exterior axis is sufficient, irrespective of other axes.
        // Keep integer dimensions exact even beyond FP32's consecutive integers.
        if(coordinate.hi<0 || double(coordinate.lo)>=shape[k])return float(geometry[39])<float(geometry[40]);
        float lo=floorf(coordinate.lo),hi=floorf(coordinate.hi);
        if(!isfinite(lo)||!isfinite(hi)||lo!=hi ||lo<0 ||double(hi)>=shape[k])unique=false;
        cell[k]=unique?(int)lo:0;
    }
    if(unique)return field[((long long)cell[0]*ny+cell[1])*nz+cell[2]]<float(geometry[40]);
    fallback=true;double exact[3];posed_world(u,geometry,exact);
    return excluded(exact,geometry,field,nx,ny,nz);
}
extern "C" __global__ void prepare_shadow_intervals(const double* geometry,const double* bodies,int nb,
    FI* g,FI* body){
    for(int k=blockIdx.x*blockDim.x+threadIdx.x;k<42;k+=gridDim.x*blockDim.x)
        g[k]=fi64(k==41?1.0/geometry[38]:geometry[k]);
    for(int j=blockIdx.x*blockDim.x+threadIdx.x;j<nb;j+=gridDim.x*blockDim.x){
        const double* b=bodies+10*j;FI* dest=body+13*j;
        for(int k=0;k<10;++k)dest[k]=fi64(b[k]);
        for(int k=0;k<3;++k)dest[10+k]=fi64(1.0/b[((int)b[0]==3)?5+k:5]);
    }
}

template<typename Output,bool Adaptive=false,bool Collect=false,bool SharedSamples=false> __device__ void shadow_impl(
    const double* points,long long n,const double* origin,const double* geometry,
    const double* bodies,int nb,const float* field,int nx,int ny,int nz,int samples,Output* out,
    const FI* geometry_intervals=nullptr,const FI* body_intervals=nullptr,int* counters=nullptr){
    extern __shared__ double sample_fraction[];
    if constexpr (SharedSamples) {
        for(int s=threadIdx.x;s<samples;s+=blockDim.x)
            sample_fraction[s]=(double(s)+0.5)/samples;
        __syncthreads();
    }
    for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=(long long)gridDim.x*blockDim.x){
        double o[3],x[3],d[3];reference_body(origin,geometry,o);reference_body(points+3*i,geometry,x);
        for(int k=0;k<3;++k)d[k]=x[k]-o[k];
        double length=sqrt(dot3d(d,d)),db=0.0;
        FI oi[3],di[3];bool adaptable=Adaptive && isfinite(length);
        if(Adaptive)for(int k=0;k<3;++k){adaptable&=isfinite(o[k]) && isfinite(d[k]);oi[k]=fi64(o[k]);di[k]=fi64(d[k]);}
        int active=0,rejected=0,queries=0,fallbacks=0;
        for(int j=0;j<nb;++j){
            const double* b=bodies+10*j;if(b[9]==0.0)continue;
            if(Collect)++active;
            if(Adaptive && adaptable && !body_may_cross(b,body_intervals+13*j,oi,di)){
                if(Collect)++rejected;continue;
            }
            Interval interval=body_interval(b,o,d);
            double first=fmax(interval.first,0.0),last=fmin(interval.last,1.0);
            double fraction=fmax(last-first,0.0);if(!isfinite(fraction))fraction=0.0;
            if(b[1]!=0.0){
                if(!isfinite(interval.first) || last<=first)fraction=0.0;
                else {
                    int member=0;
                    for(int s=0;s<samples;++s){
                        double k=SharedSamples ? sample_fraction[s] : (double(s)+0.5)/samples,t=first+(last-first)*k,u[3],world[3];
                        for(int a=0;a<3;++a)u[a]=o[a]+t*d[a];
                        if(!in_organ(u,b) || !in_cavity(u,geometry))continue;
                        if(Adaptive && adaptable){
                            bool fallback=false;
                            member+=!interval_excluded(u,geometry,geometry_intervals,field,nx,ny,nz,fallback);
                            if(Collect){++queries;fallbacks+=fallback;}
                        }else{
                            posed_world(u,geometry,world);
                            member+=!excluded(world,geometry,field,nx,ny,nz);
                        }
                    }
                    fraction=(double(member)/samples)*(last-first);
                }
            }
            double chord=fraction*length;
            db+=(b[9]*chord)*100.0;
        }
        out[i]=(Output)pow(10.0,-db/20.0);
        if(Collect){counters[4*i]=active;counters[4*i+1]=rejected;counters[4*i+2]=queries;counters[4*i+3]=fallbacks;}
    }
}
#define SHADOW_KERNEL(NAME, OUTPUT) \
extern "C" __global__ void NAME(const double* p,long long n,const double* origin, \
    const double* g,const double* bodies,int nb,const float* field,int nx,int ny,int nz,int samples,OUTPUT* out){ \
    shadow_impl(p,n,origin,g,bodies,nb,field,nx,ny,nz,samples,out); }
SHADOW_KERNEL(thorax_shadow_f64, double)
SHADOW_KERNEL(thorax_shadow_f32, float)

#define INTERVAL_SHADOW_KERNEL(NAME, OUTPUT, COLLECT) \
extern "C" __global__ void NAME(const double* p,long long n,const double* origin, \
    const double* g,const double* bodies,int nb,const float* field,int nx,int ny,int nz,int samples, \
    const FI* gi,const FI* bi,OUTPUT* out,int* counters){ \
    shadow_impl<OUTPUT,true,COLLECT>(p,n,origin,g,bodies,nb,field,nx,ny,nz,samples,out,gi,bi,counters); }
INTERVAL_SHADOW_KERNEL(thorax_shadow_interval_f32,float,false)
INTERVAL_SHADOW_KERNEL(thorax_shadow_interval_f64,double,false)
INTERVAL_SHADOW_KERNEL(thorax_shadow_interval_diagnostic_f32,float,true)
INTERVAL_SHADOW_KERNEL(thorax_shadow_interval_diagnostic_f64,double,true)

#define SHARED_INTERVAL_SHADOW_KERNEL(NAME, OUTPUT, COLLECT) \
extern "C" __global__ void NAME(const double* p,long long n,const double* origin, \
    const double* g,const double* bodies,int nb,const float* field,int nx,int ny,int nz,int samples, \
    const FI* gi,const FI* bi,OUTPUT* out,int* counters){ \
    shadow_impl<OUTPUT,true,COLLECT,true>(p,n,origin,g,bodies,nb,field,nx,ny,nz,samples,out,gi,bi,counters); }
SHARED_INTERVAL_SHADOW_KERNEL(thorax_shadow_shared_f32,float,false)
SHARED_INTERVAL_SHADOW_KERNEL(thorax_shadow_shared_f64,double,false)
SHARED_INTERVAL_SHADOW_KERNEL(thorax_shadow_shared_diagnostic_f32,float,true)
SHARED_INTERVAL_SHADOW_KERNEL(thorax_shadow_shared_diagnostic_f64,double,true)
