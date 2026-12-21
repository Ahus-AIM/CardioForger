// Exact FP64 nearest triangle; execution-only equivalent of the Torch oracle.
#include <cuda_runtime.h>

__device__ double3 sub3(double3 a, double3 b) {
    return make_double3(a.x-b.x, a.y-b.y, a.z-b.z);
}
__device__ double dot3(double3 a, double3 b) {
    return (a.x*b.x+a.y*b.y)+a.z*b.z;
}
__device__ double3 add_scaled(double3 a, double t, double3 b) {
    return make_double3(a.x+t*b.x,a.y+t*b.y,a.z+t*b.z);
}
__device__ double segment_distance2(double3 p, double3 a, double3 b) {
    double3 edge=sub3(b,a);
    double t=dot3(sub3(p,a),edge)/fmax(dot3(edge,edge),1e-30);
    t=fmin(1.0,fmax(0.0,t));
    double3 difference=sub3(p,add_scaled(a,t,edge));
    return dot3(difference,difference);
}

extern "C" __global__ void nearest_wall_triangle(
    const double* points, const double* triangles, long long* indices,
    int query_count, int triangle_count) {
    int query=blockDim.x*blockIdx.x+threadIdx.x;
    if(query>=query_count) return;
    double3 p=make_double3(points[3*query],points[3*query+1],points[3*query+2]);
    double minimum=__longlong_as_double(0x7ff0000000000000LL);
    long long selected=0;
    for(int face=0;face<triangle_count;++face) {
        const double* tri=triangles+9*face;
        double3 a=make_double3(tri[0],tri[1],tri[2]);
        double3 b=make_double3(tri[3],tri[4],tri[5]);
        double3 c=make_double3(tri[6],tri[7],tri[8]);
        double3 ab=sub3(b,a),ac=sub3(c,a),relative=sub3(p,a);
        double aa=dot3(ab,ab),bb=dot3(ab,ac),cc=dot3(ac,ac);
        double ra=dot3(relative,ab),rc=dot3(relative,ac);
        double determinant=fmax(aa*cc-bb*bb,1e-30);
        double u=(ra*cc-rc*bb)/determinant,v=(rc*aa-ra*bb)/determinant;
        double distance=__longlong_as_double(0x7ff0000000000000LL);
        if(u>=0.0 && v>=0.0 && u+v<=1.0) {
            double3 projected=add_scaled(add_scaled(a,u,ab),v,ac);
            double3 difference=sub3(p,projected);
            distance=dot3(difference,difference);
        }
        distance=fmin(distance,segment_distance2(p,a,b));
        distance=fmin(distance,segment_distance2(p,b,c));
        distance=fmin(distance,segment_distance2(p,c,a));
        if(distance<minimum) { minimum=distance;selected=face; }
    }
    indices[query]=selected;
}

__device__ double triangle_distance2(double3 p, const double* tri) {
    double3 a=make_double3(tri[0],tri[1],tri[2]);
    double3 b=make_double3(tri[3],tri[4],tri[5]);
    double3 c=make_double3(tri[6],tri[7],tri[8]);
    double3 ab=sub3(b,a),ac=sub3(c,a),relative=sub3(p,a);
    double aa=dot3(ab,ab),bb=dot3(ab,ac),cc=dot3(ac,ac);
    double ra=dot3(relative,ab),rc=dot3(relative,ac);
    double determinant=fmax(aa*cc-bb*bb,1e-30);
    double u=(ra*cc-rc*bb)/determinant,v=(rc*aa-ra*bb)/determinant;
    double distance=__longlong_as_double(0x7ff0000000000000LL);
    if(u>=0.0 && v>=0.0 && u+v<=1.0) {
        double3 projected=add_scaled(add_scaled(a,u,ab),v,ac);
        double3 difference=sub3(p,projected);
        distance=dot3(difference,difference);
    }
    distance=fmin(distance,segment_distance2(p,a,b));
    distance=fmin(distance,segment_distance2(p,b,c));
    return fmin(distance,segment_distance2(p,c,a));
}

// Stable face-index order, exact count and nearest face. Overflow is reported.
extern "C" __global__ void active_wall_triangles(
    const double* points, const double* triangles, long long* output,
    int query_count, int triangle_count, int capacity, double onset_squared) {
    int query=blockDim.x*blockIdx.x+threadIdx.x;
    if(query>=query_count) return;
    long long* row=output+query*(capacity+2);
    for(int slot=0;slot<capacity;++slot) row[slot]=-1;
    double3 p=make_double3(points[3*query],points[3*query+1],points[3*query+2]);
    double minimum=__longlong_as_double(0x7ff0000000000000LL);
    int count=0,selected=0;
    for(int face=0;face<triangle_count;++face) {
        double distance=triangle_distance2(p,triangles+9*face);
        if(distance<minimum) { minimum=distance;selected=face; }
        if(distance<onset_squared) {
            if(count<capacity) row[count]=face;
            ++count;
        }
    }
    row[capacity]=count;
    row[capacity+1]=selected;
}
