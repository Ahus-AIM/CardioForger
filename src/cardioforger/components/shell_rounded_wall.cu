#include <cuda_runtime.h>
extern "C" __global__ void wall_gradient(
    int count,int nodes,float half_stiffness,const float* signed_distance,
    const float* distance_gradient,const float* area,const float* thickness,
    const unsigned char* fixed,const unsigned char* start_inside,
    const double* start_distance,const float* half_thickness,const double* path_bound,
    float* output,unsigned char* active) {
    for(int q=blockIdx.x*blockDim.x+threadIdx.x;q<count;q+=gridDim.x*blockDim.x) {
        int node=q%nodes;
        float raw=0.5f*thickness[node]-signed_distance[q];
        bool inactive=start_inside[q] && start_distance[q]>half_thickness[node]+path_bound[q];
        active[q]=(signed_distance[q]<0.5f*thickness[node]) && !fixed[node] && !inactive;
        float pen=raw>=0.0f ? raw : 0.0f;
        if(inactive) pen=0.0f;
        // Original autograd order: scalar -> boolfixed -> area -> square ->
        // inactivewhere -> inclusiveclamp -> negativesigned -> distanceVJP.
        float g=half_stiffness*(fixed[node] ? 0.0f : 1.0f);
        g=g*area[node];
        g=g*(2.0f*pen);
        if(inactive) g=0.0f;
        if(!(raw>=0.0f)) g=0.0f;
        g=-g;
        for(int axis=0;axis<3;++axis)
            output[3*q+axis]=g*distance_gradient[3*q+axis];
    }
}

extern "C" __global__ void root_corner_products(
    int count,const long long* faces,const float* weights,const long long* triangles,
    const double* wall_velocity,double* products) {
    for(int q=blockIdx.x*blockDim.x+threadIdx.x;q<count*9;q+=gridDim.x*blockDim.x) {
        int node=q/9,corner=(q%9)/3,axis=q%3;
        long long id=triangles[3*faces[node]+corner];
        products[q]=wall_velocity[3*id+axis]*(double)weights[3*node+corner];
    }
}
extern "C" __global__ void root_dot_terms(
    int count,const double* velocity,const double* wall_velocity,const float* normal,double* terms) {
    for(int q=blockIdx.x*blockDim.x+threadIdx.x;q<count*3;q+=gridDim.x*blockDim.x)
        terms[q]=(velocity[q]-wall_velocity[q])*(double)normal[q];
}
extern "C" __global__ void root_finish(
    int count,double theta,const double* velocity,const unsigned char* active,
    const float* normal,const double* dot,double* output) {
    for(int q=blockIdx.x*blockDim.x+threadIdx.x;q<count*3;q+=gridDim.x*blockDim.x) {
        double relative=dot[q/3]*(double)normal[q];
        double masked=active[q/3] ? relative : 0.0;
        output[q]=velocity[q]-theta*masked;
    }
}
