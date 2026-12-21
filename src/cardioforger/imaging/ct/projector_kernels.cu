// Match the legacy normalized FP32 grid_sample coordinates, including zero padding.
struct Sample { int x,y,z; float wx,wy,wz; bool keep; };
__device__ Sample sample_at(int ray,int k,int nx,int ny,int nz,int rows,int cols,
    double ox,double oy,double oz,double spacing,double sx,double sy,double sz,
    double c,double s,double sdd,double pu,double pv,double start,double step,
    double lower,double upper) {
    double u=(ray%cols-(cols-1)/2.0)*pu,v=(ray/cols-(rows-1)/2.0)*pv;
    double dx=-sdd*c-u*s,dy=-sdd*s+u*c,dz=v;
    double length=sqrt(dx*dx+dy*dy+dz*dz),t=start+(k+0.5)*step;
    double px=sx+t*(dx/length),py=sy+t*(dy/length),pz=sz+t*(dz/length);
    float a=float((px-ox)*(2.0/(nx*spacing))-1.0);
    float b=float((py-oy)*(2.0/(ny*spacing))-1.0);
    float d=float((pz-oz)*(2.0/(nz*spacing))-1.0);
    // grid_sample's align_corners=false unnormalization, not algebraic cancellation.
    float x=((a+1.0f)*nx-1.0f)/2.0f;
    float y=((b+1.0f)*ny-1.0f)/2.0f;
    float z=((d+1.0f)*nz-1.0f)/2.0f;
    Sample q; q.x=int(floorf(x));q.y=int(floorf(y));q.z=int(floorf(z));
    q.wx=x-q.x;q.wy=y-q.y;q.wz=z-q.z;q.keep=pz>=lower&&pz<upper;
    return q;
}
#define PARAMETERS int nx,int ny,int nz,int rows,int cols,int channels,int steps, \
    double ox,double oy,double oz,double spacing,double sx,double sy,double sz, \
    double c,double s,double sdd,double pu,double pv,double start,double step, \
    double lower,double upper,int split
#define SAMPLE sample_at(ray,k,nx,ny,nz,rows,cols,ox,oy,oz,spacing,sx,sy,sz,c,s,sdd,pu,pv,start,step,lower,upper)
// Conservative interpolation-support bounds. Preserve the global Joseph lattice,
// each thread's k modulo128 and the original reduction order. This only drops zeros.
#define BOUNDED_STEPS \
    __shared__ int first_step,last_step; \
    if(threadIdx.x==0) { \
        double u=(ray%cols-(cols-1)/2.0)*pu,v=(ray/cols-(rows-1)/2.0)*pv; \
        double dx=-sdd*c-u*s,dy=-sdd*s+u*c,dz=v; \
        double length=sqrt(dx*dx+dy*dy+dz*dz); \
        double direction[3]={dx/length,dy/length,dz/length}; \
        double source[3]={sx,sy,sz},origin[3]={ox,oy,oz}; \
        int shape[3]={nx,ny,nz}; \
        double enter=start,leave=start+steps*step; \
        for(int axis=0;axis<3;axis++) { \
            double low=origin[axis]-spacing,high=origin[axis]+(shape[axis]+1)*spacing; \
            if(direction[axis]!=0) { \
                double a=(low-source[axis])/direction[axis],b=(high-source[axis])/direction[axis]; \
                enter=fmax(enter,fmin(a,b));leave=fmin(leave,fmax(a,b)); \
            } else if(source[axis]<low||source[axis]>high) leave=enter-step; \
        } \
        first_step=max(0,int(floor(fmax(0.0,fmin(double(steps),(enter-start)/step))))-2); \
        last_step=min(steps,int(ceil(fmax(0.0,fmin(double(steps),(leave-start)/step))))+2); \
        if(leave<enter)last_step=first_step; \
    } \
    __syncthreads(); \
    if(last_step<=first_step)return;
#define FIRST_SAMPLE (int(threadIdx.x)+max(0,(first_step-int(threadIdx.x)+127)/128)*128)
extern "C" __global__ void joseph_forward(const float* volume,double* result,PARAMETERS) {
    int ray=blockIdx.x%(rows*cols),channel=blockIdx.x/(rows*cols);
    long long offset=(long long)channel*nx*ny*nz;
    float total=0;double precise=0;
    BOUNDED_STEPS
    for(int k=FIRST_SAMPLE;k<last_step;k+=blockDim.x) {
        Sample q=SAMPLE;
        if(!q.keep) continue;
        float value=0;
        // grid_sample orders W (=z) first, followed by H (=y), D (=x).
        for(int i=0;i<2;i++)for(int j=0;j<2;j++)for(int h=0;h<2;h++) {
            int x=q.x+i,y=q.y+j,z=q.z+h;
            if(x>=0&&x<nx&&y>=0&&y<ny&&z>=0&&z<nz) {
                float wz=h?q.wz:1.0f-q.wz,wy=j?q.wy:1.0f-q.wy,wx=i?q.wx:1.0f-q.wx;
                value += volume[offset+((long long)x*ny+y)*nz+z]*wz*wy*wx;
            }
        }
        if(split) precise+=double(value);else total+=value;
    }
    __shared__ double ds[128];__shared__ float fs[128];
    ds[threadIdx.x]=precise;fs[threadIdx.x]=total;__syncthreads();
    for(int stride=64;stride;stride/=2) {
        if(threadIdx.x<stride) {ds[threadIdx.x]+=ds[threadIdx.x+stride];fs[threadIdx.x]+=fs[threadIdx.x+stride];}
        __syncthreads();
    }
    if(threadIdx.x==0)result[blockIdx.x]=(split?ds[0]:double(fs[0]))*step;
}
extern "C" __global__ void joseph_adjoint(const double* cotangent,float* result,PARAMETERS) {
    int ray=blockIdx.x%(rows*cols),channel=blockIdx.x/(rows*cols);
    long long offset=(long long)channel*nx*ny*nz;
    float g=float(cotangent[blockIdx.x]*step);
    BOUNDED_STEPS
    for(int k=FIRST_SAMPLE;k<last_step;k+=blockDim.x) {
        Sample q=SAMPLE;if(!q.keep)continue;
        for(int i=0;i<2;i++)for(int j=0;j<2;j++)for(int h=0;h<2;h++) {
            int x=q.x+i,y=q.y+j,z=q.z+h;
            if(x>=0&&x<nx&&y>=0&&y<ny&&z>=0&&z<nz) {
                float wz=h?q.wz:1.0f-q.wz,wy=j?q.wy:1.0f-q.wy,wx=i?q.wx:1.0f-q.wx;
                atomicAdd(result+offset+((long long)x*ny+y)*nz+z,g*wz*wy*wx);
            }
        }
    }
}

// Share ray geometry and each corner's address across material channels.
// Keep the existing 128 logical lanes and exact reduction and interpolation order.
template<class Sum,int C>
__device__ void joseph_material_tile(const float* volume,double* result,PARAMETERS) {
    int lane=threadIdx.x%32;
    long long linear=(long long)blockIdx.x*4+threadIdx.x/32;
    if(linear>=(long long)rows*cols)return;
    int ray=int(linear);
    int first=0,last=steps;
    double direction[3]={0,0,0};
    if(lane==0) {
        double u=(ray%cols-(cols-1)/2.0)*pu,v=(ray/cols-(rows-1)/2.0)*pv;
        double dx=-sdd*c-u*s,dy=-sdd*s+u*c,dz=v;
        double length=sqrt(dx*dx+dy*dy+dz*dz);
        direction[0]=dx/length; direction[1]=dy/length; direction[2]=dz/length;
        double source[3]={sx,sy,sz},origin[3]={ox,oy,oz};
        int shape[3]={nx,ny,nz};double enter=start,leave=start+steps*step;
        for(int axis=0;axis<3;axis++) {
            double low=origin[axis]-spacing,high=origin[axis]+(shape[axis]+1)*spacing;
            if(direction[axis]!=0) {
                double a=(low-source[axis])/direction[axis],b=(high-source[axis])/direction[axis];
                enter=fmax(enter,fmin(a,b));leave=fmin(leave,fmax(a,b));
            } else if(source[axis]<low||source[axis]>high)leave=enter-step;
        }
        first=max(0,int(floor(fmax(0.0,fmin(double(steps),(enter-start)/step))))-2);
        last=min(steps,int(ceil(fmax(0.0,fmin(double(steps),(leave-start)/step))))+2);
        if(leave<enter)last=first;
    }
    first=__shfl_sync(0xffffffff,first,0);last=__shfl_sync(0xffffffff,last,0);
    if(last<=first)return;
    double dx=__shfl_sync(0xffffffff,direction[0],0);
    double dy=__shfl_sync(0xffffffff,direction[1],0);
    double dz=__shfl_sync(0xffffffff,direction[2],0);
    double scale_x=2.0/(nx*spacing),scale_y=2.0/(ny*spacing),scale_z=2.0/(nz*spacing);
    long long stride=(long long)nx*ny*nz;
    Sum partial[C][4]={};
    #pragma unroll
    for(int v=0;v<4;v++) {
        int logical=lane+v*32;
        int begin=logical+max(0,(first-logical+127)/128)*128;
        for(int k=begin;k<last;k+=128) {
            double t=start+(k+0.5)*step;
            double pz=sz+t*dz;
            if(!(pz>=lower&&pz<upper))continue;
            float a=float((sx+t*dx-ox)*scale_x-1.0);
            float b=float((sy+t*dy-oy)*scale_y-1.0);
            float d=float((pz-oz)*scale_z-1.0);
            float x=((a+1.0f)*nx-1.0f)/2.0f;
            float y=((b+1.0f)*ny-1.0f)/2.0f;
            float z=((d+1.0f)*nz-1.0f)/2.0f;
            int ix=int(floorf(x)),iy=int(floorf(y)),iz=int(floorf(z));
            float wx[2]={1.0f-(x-ix),x-ix}, wy[2]={1.0f-(y-iy),y-iy},
                  wz[2]={1.0f-(z-iz),z-iz};
            float value[C]={};
            bool interior=ix>=0&&ix<nx-1&&iy>=0&&iy<ny-1&&iz>=0&&iz<nz-1;
            long long base=((long long)ix*ny+iy)*nz+iz;
            long long xstride=(long long)ny*nz;
            #pragma unroll
            for(int i=0;i<2;i++) {
                #pragma unroll
                for(int j=0;j<2;j++) {
                    #pragma unroll
                    for(int h=0;h<2;h++) {
                        if(!interior) {
                            int vx=ix+i,vy=iy+j,vz=iz+h;
                            if(vx<0||vx>=nx||vy<0||vy>=ny||vz<0||vz>=nz)continue;
                        }
                        long long index=base+i*xstride+j*nz+h;
                        #pragma unroll
                        for(int c=0;c<C;c++)
                            value[c]+=volume[c*stride+index]*wz[h]*wy[j]*wx[i];
                    }
                }
            }
            #pragma unroll
            for(int c=0;c<C;c++)partial[c][v]+=Sum(value[c]);
        }
    }
    #pragma unroll
    for(int c=0;c<C;c++) {
        Sum sum=(partial[c][0]+partial[c][2])+(partial[c][1]+partial[c][3]);
        for(int delta=16;delta;delta/=2) {
            Sum rest=__shfl_down_sync(0xffffffff,sum,delta);
            if(lane<delta)sum+=rest;
        }
        if(lane==0)result[(long long)c*rows*cols+ray]=double(sum)*step;
    }
}

#define TILED_ARGUMENTS volume,result,nx,ny,nz,rows,cols,channels,steps, \
    ox,oy,oz,spacing,sx,sy,sz,c,s,sdd,pu,pv,start,step,lower,upper,split

extern "C" __global__ void joseph_forward_material_tile(const float* volume,double* result,PARAMETERS) {
    if(split) {
        if(channels==3)joseph_material_tile<double,3>(TILED_ARGUMENTS);
        else if(channels==2)joseph_material_tile<double,2>(TILED_ARGUMENTS);
        else joseph_material_tile<double,1>(TILED_ARGUMENTS);
    } else {
        if(channels==3)joseph_material_tile<float,3>(TILED_ARGUMENTS);
        else if(channels==2)joseph_material_tile<float,2>(TILED_ARGUMENTS);
        else joseph_material_tile<float,1>(TILED_ARGUMENTS);
    }
}
