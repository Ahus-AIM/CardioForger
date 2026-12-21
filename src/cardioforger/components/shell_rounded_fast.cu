// Experimental native-root hybrid: original FP32 contact geometry, FP64 impulses.
// Branch before impulse evaluation for inactive pairs. No time/material change.
#include <cuda_runtime.h>

__device__ __forceinline__ float3 sub3(float3 a, float3 b) {
    return make_float3(a.x-b.x,a.y-b.y,a.z-b.z);
}
__device__ __forceinline__ float3 cross3(float3 a,float3 b) {
    return make_float3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);
}
__device__ __forceinline__ float dot3(float3 a,float3 b) {
    return (a.x*b.x+a.y*b.y)+a.z*b.z;
}
__device__ __forceinline__ float3 position(const double* x,int i) {
    return make_float3((float)x[3*i],(float)x[3*i+1],(float)x[3*i+2]);
}

extern "C" __global__ void contact_impulses_fp64(
    int batch,int n,int t,int k,float override_distance,double theta_t,double theta_n,
    const double* x,const double* v,const int* tri,const double* mass,
    const float* vthick,const float* tthick,const int* candidates,
    double* impulse,double* delta) {
    const long long total=(long long)batch*n*k;
    for(long long q=(long long)blockIdx.x*blockDim.x+threadIdx.x;q<total;
        q+=(long long)gridDim.x*blockDim.x) {
        double* out=impulse+3*q;
        out[0]=out[1]=out[2]=0.0;
        int target=candidates[q];
        if(target<0) continue;
        int b=(int)(q/((long long)n*k));
        int vertex=(int)((q%((long long)n*k))/k);
        int ia=tri[3*target],ib=tri[3*target+1],ic=tri[3*target+2];
        const double* xb=x+(size_t)b*3*n;
        const double* vb=v+(size_t)b*3*n;
        float3 a=position(xb,ia),bb=position(xb,ib),c=position(xb,ic),p=position(xb,vertex);
        if(!(isfinite(a.x)&&isfinite(a.y)&&isfinite(a.z)&&isfinite(bb.x)&&isfinite(bb.y)&&isfinite(bb.z)
             &&isfinite(c.x)&&isfinite(c.y)&&isfinite(c.z)&&isfinite(p.x)&&isfinite(p.y)&&isfinite(p.z))) {
            // Invalid geometry must remain visible to the original acceptance
            // checks; inactive-pair pruning must never turn NaNs into a pass.
            double bad=__longlong_as_double(0x7ff8000000000000ULL);
            out[0]=out[1]=out[2]=bad;
            double* db=delta+(size_t)b*3*n;
            for(int axis=0;axis<3;++axis) {
                atomicAdd(db+3*ia+axis,bad);atomicAdd(db+3*ib+axis,bad);atomicAdd(db+3*ic+axis,bad);
            }
            continue;
        }
        float3 normal=cross3(sub3(bb,a),sub3(c,a));
        float norm=fmaxf(sqrtf(dot3(normal,normal)),1e-30f);
        normal=make_float3(normal.x/norm,normal.y/norm,normal.z/norm);
        float distance=dot3(sub3(p,a),normal);
        float3 projection=make_float3(p.x-distance*normal.x,p.y-distance*normal.y,p.z-distance*normal.z);
        float w0=dot3(cross3(sub3(bb,projection),sub3(c,projection)),normal);
        float w1=dot3(cross3(sub3(c,projection),sub3(a,projection)),normal);
        float w2=dot3(cross3(sub3(a,projection),sub3(bb,projection)),normal);
        if(!(isfinite(normal.x)&&isfinite(normal.y)&&isfinite(normal.z)
             &&isfinite(w0)&&isfinite(w1)&&isfinite(w2)&&isfinite(distance))) {
            // Finite inputs can still overflow FP32 geometry; retain the
            // reference's nonfinite visibility rather than pruning that pair.
            double bad=__longlong_as_double(0x7ff8000000000000ULL);
            out[0]=out[1]=out[2]=bad;
            double* db=delta+(size_t)b*3*n;
            for(int axis=0;axis<3;++axis) {
                atomicAdd(db+3*ia+axis,bad);atomicAdd(db+3*ib+axis,bad);atomicAdd(db+3*ic+axis,bad);
            }
            continue;
        }
        float reach=override_distance>0 ? override_distance : 0.5f*(vthick[vertex]+tthick[target]);
        if(!(w0>=0 && w1>=0 && w2>=0 && reach-fabsf(distance)>0)) continue;
        float sum=fmaxf((w0+w1)+w2,1e-30f);
        w0=w0/sum;w1=w1/sum;w2=w2/sum;
        // The reference explicitly promotes normal and barycentrics before these
        // products. In particular, weight squares and effective masses are FP64.
        double weights[3]={(double)w0,(double)w1,(double)w2};
        double normals[3]={(double)normal.x,(double)normal.y,(double)normal.z};
        int ids[3]={ia,ib,ic};
        double sm=1.0/((weights[0]*weights[0]/mass[ia]+weights[1]*weights[1]/mass[ib])
                      +weights[2]*weights[2]/mass[ic]);
        double mv=mass[vertex];
        double reduced=(mv*sm)/(mv+sm);
        double relative[3];
        for(int axis=0;axis<3;++axis) {
            double surface=(weights[0]*vb[3*ia+axis]+weights[1]*vb[3*ib+axis])
                           +weights[2]*vb[3*ic+axis];
            relative[axis]=surface-vb[3*vertex+axis];
        }
        double dot=(relative[0]*normals[0]+relative[1]*normals[1])+relative[2]*normals[2];
        double* db=delta+(size_t)b*3*n;
        for(int axis=0;axis<3;++axis) {
            double vn=dot*normals[axis];
            double value=reduced*(theta_n*vn+theta_t*(relative[axis]-vn));
            out[axis]=value;
            for(int corner=0;corner<3;++corner)
                atomicAdd(db+3*ids[corner]+axis,-(weights[corner]*value));
        }
    }
}
