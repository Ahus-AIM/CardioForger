#ifndef PACKED_TEXTURES
#define PACKED_TEXTURES 1
#endif
#include <cuda_runtime.h>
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
    double lower,double upper,int split,cudaTextureObject_t water_tex,cudaTextureObject_t bone_tex,cudaTextureObject_t iodine_tex,cudaTextureObject_t flags_tex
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


__device__ __forceinline__ double membership_z(int k,double start,double step,double sz,double dz) {
    double t=start+(k+0.5)*step;
    return sz+t*dz;
}
__device__ int membership_bound(int first,int last,double start,double step,double sz,double dz,double limit,bool decreasing) {
    int left=first,right=last;
    while(left<right) {
        int middle=left+(right-left)/2;
        double z=membership_z(middle,start,step,sz,dz);
        bool keep=decreasing?z<limit:z>=limit;
        if(keep)right=middle;else left=middle+1;
    }
    return left;
}

// Preserve the Joseph lattice, normalized FP32 coordinate quantization and
// sequential FP64 sample sum. Qualified finite nonnegative coefficients use
// explicit FP32 nested FMAs over bit-exact packed corners.
template<class Sum,int C>
__device__ void joseph_material_tile(const float* volume,double* result,PARAMETERS) {
#if WARP_COLS
    constexpr int TILE_Y=32/WARP_COLS;
    const int tile_x=(blockDim.x/32)*WARP_COLS;
    const int col_tiles=(cols+tile_x-1)/tile_x;
    const int lane=threadIdx.x&31;
    const int col=(blockIdx.x%col_tiles)*tile_x+(threadIdx.x>>5)*WARP_COLS+lane%WARP_COLS;
    const int row=(blockIdx.x/col_tiles)*TILE_Y+lane/WARP_COLS;
    if(row>=rows||col>=cols)return;
    int ray=row*cols+col;
#else
    long long linear=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(linear>=(long long)rows*cols)return;
    int ray=int(linear);
#endif
    int first=0,last=steps;
    double direction[3]={0,0,0};
    {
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
    if(last<=first)return;
    double dx=direction[0],dy=direction[1],dz=direction[2];
    double scale_x=2.0/(nx*spacing),scale_y=2.0/(ny*spacing),scale_z=2.0/(nz*spacing);
    long long stride=(long long)nx*ny*nz;
#if AFFINE_K
    double ax=(sx+start*dx-ox)*scale_x-1.0,bx=step*dx*scale_x;
    double ay=(sy+start*dy-oy)*scale_y-1.0,by=step*dy*scale_y;
    double az=(sz+start*dz-oz)*scale_z-1.0,bz=step*dz*scale_z;
#else
    double ax=(sx-ox)*scale_x-1.0,bx=dx*scale_x;
    double ay=(sy-oy)*scale_y-1.0,by=dy*scale_y;
    double az=(sz-oz)*scale_z-1.0,bz=dz*scale_z;
#endif
    Sum total[C]={};
#if USE_Q61
    const double first_t=start+(first+0.5)*step;
    const double last_t=start+(last-0.5)*step;
    const double qx0=fma(first_t,bx,ax),qy0=fma(first_t,by,ay),qz0=fma(first_t,bz,az);
    const double qdx=step*bx,qdy=step*by,qdz=step*bz;
    const bool fixed=true;
    const long long px=fixed?__double2ll_rn(qdx*0x1p61):0;
    const long long py=fixed?__double2ll_rn(qdy*0x1p61):0;
    const long long pz_step=fixed?__double2ll_rn(qdz*0x1p61):0;
    long long qx=fixed?__double2ll_rn(qx0*0x1p61):0;
    long long qy=fixed?__double2ll_rn(qy0*0x1p61):0;
    long long qz=fixed?__double2ll_rn(qz0*0x1p61):0;
    const bool exact_membership=true;
    int first_keep=first,last_keep=last;
    if(exact_membership) {
        if(dz>0) {
            first_keep=membership_bound(first,last,start,step,sz,dz,lower,false);
            last_keep=membership_bound(first,last,start,step,sz,dz,upper,false);
        } else if(dz<0) {
            first_keep=membership_bound(first,last,start,step,sz,dz,upper,true);
            last_keep=membership_bound(first,last,start,step,sz,dz,lower,true);
        } else {
            double z=membership_z(first,start,step,sz,dz);
            if(!(z>=lower&&z<upper))first_keep=last;
        }
    }
    for(int k=first;k<last;k++,qx+=px,qy+=py,qz+=pz_step) {
#else
    for(int k=first;k<last;k++) {
#endif
            double t=0;
#if USE_Q61
            if(exact_membership) {
                if(k<first_keep||k>=last_keep)continue;
                if(!fixed)t=start+(k+0.5)*step;
            } else {
                t=start+(k+0.5)*step;
                double pz=sz+t*dz;
                if(!(pz>=lower&&pz<upper))continue;
            }
#else
            t=start+(k+0.5)*step;
            double pz=sz+t*dz;
            if(!(pz>=lower&&pz<upper))continue;
#endif
#if AFFINE_K
            double affine_index=k+0.5;
#else
            double affine_index=t;
#endif
#if USE_Q61
            float a=fixed?__ll2float_rn(qx)*0x1p-61f:float(fma(affine_index,bx,ax));
            float b=fixed?__ll2float_rn(qy)*0x1p-61f:float(fma(affine_index,by,ay));
            float d=fixed?__ll2float_rn(qz)*0x1p-61f:float(fma(affine_index,bz,az));
#else
            float a=float(fma(affine_index,bx,ax));
            float b=float(fma(affine_index,by,ay));
            float d=float(fma(affine_index,bz,az));
#endif
            float x=((a+1.0f)*nx-1.0f)/2.0f;
            float y=((b+1.0f)*ny-1.0f)/2.0f;
            float z=((d+1.0f)*nz-1.0f)/2.0f;
            int ix=int(floorf(x)),iy=int(floorf(y)),iz=int(floorf(z));
            unsigned int flags=tex3D<unsigned int>(flags_tex,float(iz+1)+0.5f,float(iy+1)+0.5f,float(ix+1)+0.5f);
            if(!flags)continue;
            float wx[2]={1.0f-(x-ix),x-ix}, wy[2]={1.0f-(y-iy),y-iy},
                  wz[2]={1.0f-(z-iz),z-iz};
#if PACKED_TEXTURES
            #pragma unroll
            for(int channel=0;channel<C;channel++) {
                if(flags&(1u<<channel)) {
                    cudaTextureObject_t handle=channel==0?water_tex:(channel==1?bone_tex:iodine_tex);
                    uint4 p=tex3D<uint4>(handle,float(iz+1)+0.5f,float(iy+1)+0.5f,float(ix)+0.5f);
                    uint4 q=tex3D<uint4>(handle,float(iz+1)+0.5f,float(iy+1)+0.5f,float(ix+1)+0.5f);
                    float p0=fmaf(wz[1],__uint_as_float(p.y),wz[0]*__uint_as_float(p.x));
                    float p1=fmaf(wz[1],__uint_as_float(p.w),wz[0]*__uint_as_float(p.z));
                    float q0=fmaf(wz[1],__uint_as_float(q.y),wz[0]*__uint_as_float(q.x));
                    float q1=fmaf(wz[1],__uint_as_float(q.w),wz[0]*__uint_as_float(q.z));
                    float p2=fmaf(wy[1],p1,wy[0]*p0);
                    float q2=fmaf(wy[1],q1,wy[0]*q0);
                    float value=fmaf(wx[1],q2,wx[0]*p2);
                    total[channel]+=Sum(value);
                }
            }
#else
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
                        float coefficient[4]={};
                        if(flags&1u)coefficient[0]=__uint_as_float(tex3D<unsigned int>(water_tex,float(iz+h)+0.5f,float(iy+j)+0.5f,float(ix+i)+0.5f));
                        if(flags&2u)coefficient[1]=__uint_as_float(tex3D<unsigned int>(bone_tex,float(iz+h)+0.5f,float(iy+j)+0.5f,float(ix+i)+0.5f));
                        if(flags&4u)coefficient[2]=__uint_as_float(tex3D<unsigned int>(iodine_tex,float(iz+h)+0.5f,float(iy+j)+0.5f,float(ix+i)+0.5f));
                        #pragma unroll
                        for(int c=0;c<C;c++)
                            if(flags&(1u<<c))value[c]+=coefficient[c]*wz[h]*wy[j]*wx[i];
                    }
                }
            }
        #pragma unroll
        for(int channel=0;channel<C;channel++)if(flags&(1u<<channel))total[channel]+=Sum(value[channel]);
#endif
    }
    #pragma unroll
    for(int channel=0;channel<C;channel++)result[(long long)channel*rows*cols+ray]=double(total[channel])*step;
}

#define TILED_ARGUMENTS volume,result,nx,ny,nz,rows,cols,channels,steps, \
    ox,oy,oz,spacing,sx,sy,sz,c,s,sdd,pu,pv,start,step,lower,upper,split,water_tex,bone_tex,iodine_tex,flags_tex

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

extern "C" __global__ void build_zero_cells(const float* data,unsigned char* flags,int nx,int ny,int nz) {
    long long linear=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    long long count=(long long)(nx+1)*(ny+1)*(nz+1);
    if(linear>=count)return;
    int z=int(linear%(nz+1))-1,y=int((linear/(nz+1))%(ny+1))-1,x=int(linear/((long long)(ny+1)*(nz+1)))-1;
    long long stride=(long long)nx*ny*nz;
    unsigned char bits=0;
    const unsigned int* words=reinterpret_cast<const unsigned int*>(data);
    #pragma unroll
    for(int c=0;c<8;c++) {
        int vx=x+((c>>2)&1),vy=y+((c>>1)&1),vz=z+(c&1);
        if(vx<0||vx>=nx||vy<0||vy>=ny||vz<0||vz>=nz)continue;
        long long index=((long long)vx*ny+vy)*nz+vz;
        bits|=((words[index]&0x7fffffffu)!=0?1:0)|((words[stride+index]&0x7fffffffu)!=0?2:0)|((words[2*stride+index]&0x7fffffffu)!=0?4:0);
    }
    flags[linear]=bits;
}

extern "C" __global__ void pack_yz_quartets(const unsigned int* source,uint4* output,int nx,int ny,int nz) {
    long long index=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    long long total=(long long)nx*(ny+1)*(nz+1);
    if(index>=total)return;
    int z=int(index%(nz+1))-1,y=int((index/(nz+1))%(ny+1))-1,x=int(index/((long long)(ny+1)*(nz+1)));
    unsigned int v[4]={};
    #pragma unroll
    for(int j=0;j<2;j++)for(int h=0;h<2;h++) {
        if(y+j>=0&&y+j<ny&&z+h>=0&&z+h<nz)v[j*2+h]=source[((long long)x*ny+y+j)*nz+z+h];
    }
    output[index]=make_uint4(v[0],v[1],v[2],v[3]);
}
