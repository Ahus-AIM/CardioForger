// Match Torch's normalized FP32 align_corners grid, with FP64 world coordinates.
__device__ void query(const float* volume, const double* p, const double* origin,
                      double spacing, int nx, int ny, int nz, int channels, float* out) {
    int sizes[3] = {nx,ny,nz};
    float q[3]; bool inside=true;
    for(int k=0;k<3;k++) {
        double coordinate=(p[k]-origin[k])/spacing;
        inside &= coordinate>=0 && coordinate<=sizes[k]-1;
        float normalized=(float)(2*coordinate/(sizes[k]-1)-1);
        q[k]=((normalized+1.f)/2.f)*(sizes[k]-1);
    }
    for(int c=0;c<channels;c++) out[c]=0.f;
    if(!inside) return;
    int a[3]={(int)floorf(q[0]),(int)floorf(q[1]),(int)floorf(q[2])};
    float x0=(a[0]+1)-q[0], x1=q[0]-a[0];
    float y0=(a[1]+1)-q[1], y1=q[1]-a[1];
    float z0=(a[2]+1)-q[2], z1=q[2]-a[2];
    // GridSampler's x=W(world z), y=H(world y), z=D(world x) corner order.
    for(int dx=0;dx<2;dx++) for(int dy=0;dy<2;dy++) for(int dz=0;dz<2;dz++) {
        int ix=a[0]+dx, iy=a[1]+dy, iz=a[2]+dz;
        float weight=(dz?z1:z0)*(dy?y1:y0)*(dx?x1:x0);
        if(ix<0 || ix>=nx || iy<0 || iy>=ny || iz<0 || iz>=nz) continue;
        long offset=((long)ix*ny+iy)*nz+iz;
        for(int c=0;c<channels;c++) out[c]+=volume[(long)c*nx*ny*nz+offset]*weight;
    }
}
extern "C" __global__ void advect(const double* points, double* output,
 const float* volume, const double* origin, double spacing, int nx,int ny,int nz,
 long n,double dt, bool stochastic, bool initial, float constant,
 const float* old_velocity, const float* stationary, const float* noise, float* velocity) {
 for(long i=(long)blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=(long)gridDim.x*blockDim.x) {
    double p[3], half[3]; float first[4], mid[4]={0.f,0.f,0.f,0.f};
    for(int k=0;k<3;k++) p[k]=points[3*i+k];
    query(volume,p,origin,spacing,nx,ny,nz,3,first);
    for(int k=0;k<3;k++) half[k]=p[k]+(0.5*dt)*(double)first[k];
    query(volume,half,origin,spacing,nx,ny,nz,stochastic?4:3,mid);
    float sigma=constant*mid[3], decay=expf(-mid[3]*(float)dt);
    float scale=sigma*sqrtf(1.f-decay*decay);
    for(int k=0;k<3;k++) {
        double resolved=p[k]+dt*(double)mid[k];
        if(stochastic) {
            float old=initial?stationary[3*i+k]*sigma:old_velocity[3*i+k];
            float updated=decay*old+noise[3*i+k]*scale;
            velocity[3*i+k]=updated;
            resolved+=(double)updated*dt;
        }
        output[3*i+k]=resolved;
    }
 }
}
