// Full pulse history, one thread per particle, no atomics or temporal truncation.
// Compiled with --fmad=false to retain the qualified real-arithmetic policy.
typedef SCALAR_T T;
struct V { T x,y,z; };
__device__ inline V load3(const T* a, long long i) { return {a[3*i],a[3*i+1],a[3*i+2]}; }
__device__ inline void store3(T* a, long long i, V v) { a[3*i]=v.x; a[3*i+1]=v.y; a[3*i+2]=v.z; }
__device__ inline V relax(V m,T pd,T e1,T e2,T c,T s) {
    T x=m.x*e2,y=m.y*e2;
    return {c*x-s*y,s*x+c*y,pd+(m.z-pd)*e1};
}
__device__ inline V reverse_relax(V m,V g,T pd,T e1,T e2,T c,T s,
                                T& dp,T& d1,T& d2,T& dc,T& ds) {
    dp=(T(1)-e1)*g.z; d1=(m.z-pd)*g.z;
    d2=(c*m.x-s*m.y)*g.x+(s*m.x+c*m.y)*g.y;
    dc=e2*m.x*g.x+e2*m.y*g.y;
    ds=-e2*m.y*g.x+e2*m.x*g.y;
    return {e2*(c*g.x+s*g.y),e2*(-s*g.x+c*g.y),e1*g.z};
}
#define INPUTS const T* initial,const T* pd,const T* e1t,const T* e2t,const T* e1r,const T* e2r, \
 const T* crf,const T* srf,const T* ct,const T* st,const T* cr,const T* sr, \
 const bool* excited,const long long* first,long long particles,int pulses,int catalysation

extern "C" __global__ void bloch_forward(INPUTS,T* signal,T* final,T* states,T* incoming,bool* active,int flags) {
    long long p=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=particles)return;
    V m={T(0),T(0),T(0)};
    const T m0=pd[p],a1=e1t[p],a2=e2t[p],b1=e1r[p],b2=e2r[p];
    for(int k=0;k<pulses;++k) {
        long long i=(long long)k*particles+p;
        if(first[p]==k)m=load3(initial,p);
        store3(incoming,i,m);
        bool live=first[p]<=k;
        active[i]=live;
        T sign=((k-catalysation)&1)?T(-1):T(1);
        if(live&&excited[i]) {
            T y=m.y*crf[i]-m.z*sign*srf[i];
            T z=m.y*sign*srf[i]+m.z*crf[i];
            m.y=y;m.z=z;
        }
        if(live)m=relax(m,m0,a1,a2,ct[i],st[i]);
        store3(states,i,m);
        signal[2*i]=live?-sign*m.y:T(0);
        signal[2*i+1]=live?sign*m.x:T(0);
        if(live)m=relax(m,m0,b1,b2,cr[i],sr[i]);
    }
    store3(final,p,m);
}

extern "C" __global__ void bloch_backward(INPUTS,const T* incoming,const T* states,
 const T* gs,const T* gf,const T* gh,T* gi,T* gp,T* g1t,T* g2t,T* g1r,T* g2r,
 T* gcrf,T* gsrf,T* gct,T* gst,T* gcr,T* gsr,int flags) {
    long long p=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=particles)return;
    const T m0=pd[p],a1=e1t[p],a2=e2t[p],b1=e1r[p],b2=e2r[p];
    V carry=(flags&2)?load3(gf,p):V{T(0),T(0),T(0)};
    V dinitial={T(0),T(0),T(0)};
    T d_pd=0,d_1t=0,d_2t=0,d_1r=0,d_2r=0;
    for(int k=pulses-1;k>=0;--k) {
        long long i=(long long)k*particles+p;
        bool live=first[p]<=k,rf=live&&excited[i];
        T sign=((k-catalysation)&1)?T(-1):T(1);
        V echo=load3(states,i),g=carry;
        T dp=0,d1=0,d2=0,dc=0,ds=0;
        if(live) {
            g=reverse_relax(echo,carry,m0,b1,b2,cr[i],sr[i],dp,d1,d2,dc,ds);
            d_pd+=dp;d_1r+=d1;d_2r+=d2;
        }
        if(GRAD_MASK&1024)gcr[i]=dc;if(GRAD_MASK&2048)gsr[i]=ds;
        if(flags&4) { V h=load3(gh,i);g.x+=h.x;g.y+=h.y;g.z+=h.z; }
        if((flags&1)&&live) {g.x+=sign*gs[2*i+1];g.y+=-sign*gs[2*i];}
        V before=load3(incoming,i),rotated=before;
        if(rf) {
            rotated.y=before.y*crf[i]-before.z*sign*srf[i];
            rotated.z=before.y*sign*srf[i]+before.z*crf[i];
        }
        dp=d1=d2=dc=ds=0;
        if(live) {
            g=reverse_relax(rotated,g,m0,a1,a2,ct[i],st[i],dp,d1,d2,dc,ds);
            d_pd+=dp;d_1t+=d1;d_2t+=d2;
        }
        if(GRAD_MASK&256)gct[i]=dc;if(GRAD_MASK&512)gst[i]=ds;
        if(GRAD_MASK&64)gcrf[i]=rf?(before.y*g.y+before.z*g.z):T(0);
        if(GRAD_MASK&128)gsrf[i]=rf?(-sign*before.z*g.y+sign*before.y*g.z):T(0);
        if(rf) {
            T y=crf[i]*g.y+sign*srf[i]*g.z;
            T z=-sign*srf[i]*g.y+crf[i]*g.z;
            g.y=y;g.z=z;
        }
        if(first[p]==k) {
            dinitial.x+=g.x;dinitial.y+=g.y;dinitial.z+=g.z;
            carry={T(0),T(0),T(0)};
        } else carry=g;
    }
    if(GRAD_MASK&1)store3(gi,p,dinitial);
    if(GRAD_MASK&2)gp[p]=d_pd;if(GRAD_MASK&4)g1t[p]=d_1t;if(GRAD_MASK&8)g2t[p]=d_2t;if(GRAD_MASK&16)g1r[p]=d_1r;if(GRAD_MASK&32)g2r[p]=d_2r;
}
