// Streamed categorical CT basis: one sequential FP32 march per ray, all channels shared.
// FP64 appears only in per-ray setup. Normalized coordinates advance in Q61 fixed point and
// round to FP32 exactly where the reference's grid_sample coordinates do, without FP64.
#define Q 61
struct Ray { long long x,y,z,dx,dy,dz; int first,last; };
__device__ inline Ray ray_setup(int ray,const double* plan,int nx,int ny,int nz,int rows,int cols,
    double ox,double oy,double oz,double spacing,double sdd,double pu,double pv,double step) {
    double c=plan[0],s=plan[1],sx=plan[2],sy=plan[3],sz=plan[4],start=plan[5];
    int steps=int(plan[6]);
    double u=(ray%cols-(cols-1)/2.0)*pu,v=(ray/cols-(rows-1)/2.0)*pv;
    double dx=-sdd*c-u*s,dy=-sdd*s+u*c,dz=v,length=sqrt(dx*dx+dy*dy+dz*dz);
    dx/=length;dy/=length;dz/=length;
    double enter=start,leave=start+steps*step;
    double direction[3]={dx,dy,dz},source[3]={sx,sy,sz},origin[3]={ox,oy,oz};
    int shape[3]={nx,ny,nz};
    for(int axis=0;axis<3;axis++) {
        // A full-voxel halo around the interpolation support, as in the cached builder.
        double low=origin[axis]-spacing,high=origin[axis]+(shape[axis]+1)*spacing;
        if(direction[axis]!=0) {
            double a=(low-source[axis])/direction[axis],b=(high-source[axis])/direction[axis];
            enter=fmax(enter,fmin(a,b));leave=fmin(leave,fmax(a,b));
        } else if(source[axis]<low||source[axis]>high) leave=enter-step;
    }
    Ray r;
    r.first=max(0,int(floor(fmax(0.0,fmin(double(steps),(enter-start)/step))))-2);
    r.last=min(steps,int(ceil(fmax(0.0,fmin(double(steps),(leave-start)/step))))+2);
    double t=start+(r.first+0.5)*step,scale=double(1LL<<Q);
    double fx=2.0/(nx*spacing),fy=2.0/(ny*spacing),fz=2.0/(nz*spacing);
    r.x=(long long)floor(((sx+t*dx-ox)*fx-1.0)*scale+0.5);
    r.y=(long long)floor(((sy+t*dy-oy)*fy-1.0)*scale+0.5);
    r.z=(long long)floor(((sz+t*dz-oz)*fz-1.0)*scale+0.5);
    r.dx=(long long)floor(dx*step*fx*scale+0.5);
    r.dy=(long long)floor(dy*step*fy*scale+0.5);
    r.dz=(long long)floor(dz*step*fz*scale+0.5);
    return r;
}
// grid_sample's align_corners=false unnormalization of the FP32 coordinate.
#define VOXEL(v,n) (((float(v)*4.336808689942018e-19f+1.0f)*(n)-1.0f)/2.0f)
#define RAY_ARGS nx,ny,nz,rows,cols,ox,oy,oz,spacing,sdd,pu,pv,step
#define PARAMETERS int nx,int ny,int nz,int rows,int cols,int materials,int textures, \
    double ox,double oy,double oz,double spacing,double sdd,double pu,double pv,double step
// One owner in all eight corners and no texture: UNIFORM(owner), whose weights sum to one.
// Otherwise CORNER(index,weight) over the corners inside the grid.
#define WEIGHTS float wx=x-ix,wy=y-iy,wz=z-iz; \
    float ax=1.0f-wx,ay=1.0f-wy,az=1.0f-wz;
#define EDGE_CORNERS(CORNER) { \
    for(int i=0;i<2;i++)for(int j=0;j<2;j++)for(int h=0;h<2;h++) { \
        int vx=ix+i,vy=iy+j,vz=iz+h; \
        if(vx>=0&&vx<nx&&vy>=0&&vy<ny&&vz>=0&&vz<nz) { \
            int index=(vx*ny+vy)*nz+vz; \
            float weight=(i?wx:ax)*(j?wy:ay)*(h?wz:az); \
            CORNER(index,weight) \
        } \
    } \
}
#define INNER_CORNERS(CORNER) { \
    float w00=ax*ay,w01=ax*wy,w10=wx*ay,w11=wx*wy; \
    int nyz=ny*nz; \
    CORNER(base,w00*az) CORNER(base+1,w00*wz) CORNER(base+nz,w01*az) CORNER(base+nz+1,w01*wz) \
    CORNER(base+nyz,w10*az) CORNER(base+nyz+1,w10*wz) CORNER(base+nyz+nz,w11*az) CORNER(base+nyz+nz+1,w11*wz) \
}
#define SAMPLE(UNIFORM,MIXED) { \
    float x=VOXEL(r.x,nx),y=VOXEL(r.y,ny),z=VOXEL(r.z,nz); \
    int ix=int(floorf(x)),iy=int(floorf(y)),iz=int(floorf(z)),base=(ix*ny+iy)*nz+iz; \
    bool inner=(unsigned)ix<(unsigned)(nx-1)&&(unsigned)iy<(unsigned)(ny-1)&&(unsigned)iz<(unsigned)(nz-1); \
    unsigned int cell=inner?cells[base]:255u; \
    if(cell!=255u) { UNIFORM(cell) } else { WEIGHTS MIXED } \
}
// Each warp covers WARP_COLS detector columns by 32/WARP_COLS rows. Neighbouring rows step
// along z, the contiguous grid axis, so a warp's samples share cache sectors.
#define TILE_X (4*WARP_COLS)
#define TILE_Y (32/WARP_COLS)
__device__ inline int tile_ray(int rows,int cols,bool& valid) {
    int lane=threadIdx.x&31,warp=threadIdx.x>>5,tiles=(cols+TILE_X-1)/TILE_X;
    int col=(blockIdx.x%tiles)*TILE_X+warp*WARP_COLS+lane%WARP_COLS;
    int row=(blockIdx.x/tiles)*TILE_Y+lane/WARP_COLS;
    valid=col<cols&&row<rows;
    return row*cols+col;
}
extern "C" __global__ void stream_forward(const unsigned char* owners,const unsigned char* cells,const float* texture,
    const float* lut,const double* plans,const long long* destinations,float* output,PARAMETERS) {
    bool valid;
    int tid=threadIdx.x,ray=tile_ray(rows,cols,valid),view=blockIdx.y,columns=materials+textures;
    __shared__ float table[LUT_ENTRIES];
    for(int i=tid;i<columns*CHANNELS;i+=128)table[i]=lut[i];
    __syncthreads();
    if(!valid)return;
    Ray r=ray_setup(ray,plans+view*7,RAY_ARGS);
    float total[CHANNELS],partial[CHANNELS];
    #pragma unroll
    for(int c=0;c<CHANNELS;c++){total[c]=0;partial[c]=0;}
    int voxels=nx*ny*nz;
    for(int k=r.first;k<r.last;k++) {
        float value[CHANNELS];
        #define UNIFORM(owner) { _Pragma("unroll") for(int c=0;c<CHANNELS;c++)value[c]=table[(owner)*CHANNELS+c]; }
        #define ADD(index,weight) { unsigned int o=owners[index];flags|=o;o&=127u; \
            const float w=(weight); _Pragma("unroll") for(int c=0;c<CHANNELS;c++)value[c]+=table[o*CHANNELS+c]*w; }
        #define FIELD(index,weight) sum+=field[index]*(weight);
        #define MIXED_BODY(CORNERS,SUM) { \
            unsigned int flags=0; \
            _Pragma("unroll") for(int c=0;c<CHANNELS;c++)value[c]=0; \
            CORNERS(ADD) \
            if(flags&128u) for(int t=0;t<textures;t++) { \
                const float* field=texture+(long long)t*voxels; \
                float sum=0; \
                CORNERS(FIELD) \
                _Pragma("unroll") for(int c=0;c<CHANNELS;c++)value[c]+=table[(materials+t)*CHANNELS+c]*sum; \
            } \
        }
        SAMPLE(UNIFORM,if(inner){MIXED_BODY(INNER_CORNERS,)}else{MIXED_BODY(EDGE_CORNERS,)})
        #undef MIXED_BODY
        #undef FIELD
        #undef ADD
        #undef UNIFORM
        #pragma unroll
        for(int c=0;c<CHANNELS;c++){
            // Kahan-compensated running sum; --fmad=false keeps the compensation exact.
            float y=value[c]-partial[c],t=total[c]+y;
            partial[c]=(t-total[c])-y;total[c]=t;
        }
        r.x+=r.dx;r.y+=r.dy;r.z+=r.dz;
    }
    #pragma unroll
    for(int c=0;c<CHANNELS;c++)
        output[(destinations[view]*CHANNELS+c)*rows*cols+ray]=float((double(total[c])-double(partial[c]))*step);
}
// Exact transpose in the component basis: per block, sum g[channel](ray) L[column](ray).
extern "C" __global__ void stream_adjoint(const unsigned char* owners,const unsigned char* cells,const float* texture,
    const float* cotangent,const double* plans,const long long* sources,double* output,PARAMETERS) {
    bool valid;
    int tid=threadIdx.x,ray=tile_ray(rows,cols,valid),view=blockIdx.y,columns=materials+textures;
    __shared__ float lengths[LENGTH_COLUMNS*128],gradient[CHANNELS*128];
    for(int c=0;c<columns;c++)lengths[c*128+tid]=0;
    bool active=false;
    #pragma unroll
    for(int c=0;c<CHANNELS;c++) {
        float g=valid?cotangent[(sources[view]*CHANNELS+c)*rows*cols+ray]:0.0f;
        gradient[c*128+tid]=g;active=active||g!=0;
    }
    if(active) {
        Ray r=ray_setup(ray,plans+view*7,RAY_ARGS);
        int voxels=nx*ny*nz;
        for(int k=r.first;k<r.last;k++) {
            #define UNIFORM(owner) lengths[(owner)*128+tid]+=1.0f;
            #define ADD(index,weight) { unsigned int o=owners[index];flags|=o;lengths[(o&127u)*128+tid]+=(weight); }
            #define FIELD(index,weight) sum+=field[index]*(weight);
            #define MIXED_BODY(CORNERS) { \
                unsigned int flags=0; \
                CORNERS(ADD) \
                if(flags&128u) for(int t=0;t<textures;t++) { \
                    const float* field=texture+(long long)t*voxels; \
                    float sum=0; \
                    CORNERS(FIELD) \
                    lengths[(materials+t)*128+tid]+=sum; \
                } \
            }
            SAMPLE(UNIFORM,if(inner){MIXED_BODY(INNER_CORNERS)}else{MIXED_BODY(EDGE_CORNERS)})
            #undef MIXED_BODY
            #undef FIELD
            #undef ADD
            #undef UNIFORM
            r.x+=r.dx;r.y+=r.dy;r.z+=r.dz;
        }
    }
    __syncthreads();
    int pairs=CHANNELS*columns,blocks=gridDim.x;
    for(int pair=tid;pair<pairs;pair+=128) {
        int c=pair/columns,column=pair%columns;
        double sum=0;
        for(int i=0;i<128;i++)sum+=double(gradient[c*128+i])*double(lengths[column*128+i]);
        output[((long long)view*blocks+blockIdx.x)*pairs+pair]=sum*step;
    }
}
