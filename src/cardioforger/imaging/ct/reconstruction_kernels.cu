extern "C" __global__ void fdk_prepared(
    const double* projection, const double* pixel_x, const double* vscale,
    const double* weight, const double* gz,
    int nx, int ny, int nz, int rows, int cols, long long stride_y, long long stride_x,
    double* result) {
    long long n=(long long)nx*ny*nz;
    for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x; i<n;
        i+=(long long)gridDim.x*blockDim.x) {
        int z=i%nz;long long column=i/nz;
        double ix=pixel_x[column], iy=gz[z]*vscale[column]+(rows-1)/2.0;
        double value=0;
        if(isfinite(ix) && isfinite(iy) && ix>-2147483648.0 && ix<2147483646.0
            && iy>-2147483648.0 && iy<2147483646.0) {
            int x0=(int)floor(ix), y0=(int)floor(iy);
            double a=x0+1-ix, b=y0+1-iy, d=ix-x0, e=iy-y0;
            if(x0>=0 && x0<cols && y0>=0 && y0<rows)
                value=fma(projection[(long long)y0*stride_y+x0*stride_x],a*b,value);
            if(x0+1>=0 && x0+1<cols && y0>=0 && y0<rows)
                value=fma(projection[(long long)y0*stride_y+(x0+1)*stride_x],d*b,value);
            if(x0>=0 && x0<cols && y0+1>=0 && y0+1<rows)
                value=fma(projection[(long long)(y0+1)*stride_y+x0*stride_x],a*e,value);
            if(x0+1>=0 && x0+1<cols && y0+1>=0 && y0+1<rows)
                value=fma(projection[(long long)(y0+1)*stride_y+(x0+1)*stride_x],d*e,value);
        }
        result[i] += value*weight[column];
    }
}

// Keep double detector-coordinate fractions: full FP32 coordinates fail the
// original strict image gate. Interpolation, weights and the compensated sum use FP32.
extern "C" __global__ void fdk_compensated(
    const float* projection, const double* pixel_x, const double* vscale,
    const float* weight, const double* gz,
    int nx, int ny, int nz, int rows, int cols, long long stride_y, long long stride_x,
    float* result, float* correction) {
    long long n=(long long)nx*ny*nz;
    for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x; i<n;
        i+=(long long)gridDim.x*blockDim.x) {
        int z=i%nz;long long column=i/nz;
        double ix=pixel_x[column], iy=gz[z]*vscale[column]+(rows-1)/2.0;
        float value=0;
        if(isfinite(ix) && isfinite(iy) && ix>-2147483648.0 && ix<2147483646.0
            && iy>-2147483648.0 && iy<2147483646.0) {
            int x0=(int)floor(ix), y0=(int)floor(iy);
            float a=x0+1-ix, b=y0+1-iy, d=ix-x0, e=iy-y0;
            if(x0>=0 && x0<cols && y0>=0 && y0<rows)
                value=fmaf(projection[(long long)y0*stride_y+x0*stride_x],a*b,value);
            if(x0+1>=0 && x0+1<cols && y0>=0 && y0<rows)
                value=fmaf(projection[(long long)y0*stride_y+(x0+1)*stride_x],d*b,value);
            if(x0>=0 && x0<cols && y0+1>=0 && y0+1<rows)
                value=fmaf(projection[(long long)(y0+1)*stride_y+x0*stride_x],a*e,value);
            if(x0+1>=0 && x0+1<cols && y0+1>=0 && y0+1<rows)
                value=fmaf(projection[(long long)(y0+1)*stride_y+(x0+1)*stride_x],d*e,value);
        }
        // Do not reassociate these operations: the correction preserves the
        // low-order part of each addition without a double accumulation volume.
        float residual=value*weight[column]-correction[i];
        float total=result[i]+residual;
        correction[i]=(total-result[i])-residual;
        result[i]=total;
    }
}

extern "C" __global__ void scale_fdk_float(
    float* result, long long n, float angle, float factor) {
    for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;i<n;
        i+=(long long)gridDim.x*blockDim.x) {
        float scaled=result[i]*angle;
        result[i]=scaled*factor;
    }
}

extern "C" __global__ void scale_fdk_double(
    const double* result, float* output, long long n, double angle, double factor) {
    for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;i<n;
        i+=(long long)gridDim.x*blockDim.x) {
        double scaled=result[i]*angle;
        output[i]=float(scaled*factor);
    }
}

extern "C" __global__ void fdk_fp32(
    const float* projection, const float* pixel_x, const float* vscale,
    const float* weight, const float* gz, int nx, int ny, int nz,
    int rows, int cols, float* result, float* correction, int compensate) {
    long long n=(long long)nx*ny*nz;
    for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;i<n;
        i+=(long long)gridDim.x*blockDim.x) {
        int z=i%nz;long long column=i/nz;
        float ix=pixel_x[column],iy=fmaf(gz[z],vscale[column],(rows-1)/2.0f);
        float value=0;
        if(isfinite(ix)&&isfinite(iy)&&ix>-2147483648.0f&&ix<2147483520.0f
            &&iy>-2147483648.0f&&iy<2147483520.0f) {
            int x0=(int)floorf(ix),y0=(int)floorf(iy);
            float a=x0+1-ix,b=y0+1-iy,d=ix-x0,e=iy-y0;
            if(x0>=0&&x0<cols&&y0>=0&&y0<rows) value=fmaf(projection[(long long)y0*cols+x0],a*b,value);
            if(x0+1>=0&&x0+1<cols&&y0>=0&&y0<rows) value=fmaf(projection[(long long)y0*cols+x0+1],d*b,value);
            if(x0>=0&&x0<cols&&y0+1>=0&&y0+1<rows) value=fmaf(projection[(long long)(y0+1)*cols+x0],a*e,value);
            if(x0+1>=0&&x0+1<cols&&y0+1>=0&&y0+1<rows) value=fmaf(projection[(long long)(y0+1)*cols+x0+1],d*e,value);
        }
        float increment=value*weight[column];
        if(compensate) {
            float residual=increment-correction[i];
            float total=result[i]+residual;
            correction[i]=(total-result[i])-residual;
            result[i]=total;
        } else result[i]+=increment;
    }
}

// VJP of each native backprojection's bilinear interpolation and geometric weight.
// Coordinates are recomputed per view; the detector buffer is the only workspace.
template<typename value_t, typename coord_t, typename z_t>
__device__ void transpose_fdk(const value_t* gradient,const coord_t* pixel_x,
    const coord_t* vscale,const value_t* weight,const z_t* gz,value_t* result,
    int nx,int ny,int nz,int rows,int cols,bool fast) {
    long long n=(long long)nx*ny*nz;
    for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;i<n;
        i+=(long long)gridDim.x*blockDim.x) {
        int z=i%nz;long long column=i/nz;
        coord_t ix=pixel_x[column];
        coord_t iy=fast?coord_t(fmaf(float(gz[z]),float(vscale[column]),(rows-1)/2.0f)):
            coord_t(gz[z]*vscale[column]+(rows-1)/2.0);
        if(!isfinite(ix)||!isfinite(iy)||ix<=-2147483648.0||ix>=2147483520.0||
            iy<=-2147483648.0||iy>=2147483520.0)continue;
        int x0=(int)floor(ix),y0=(int)floor(iy);
        value_t a=x0+1-ix,b=y0+1-iy,d=ix-x0,e=iy-y0;
        value_t g=gradient[i]*weight[column];
        if(x0>=0&&x0<cols&&y0>=0&&y0<rows)atomicAdd(result+(long long)y0*cols+x0,g*(a*b));
        if(x0+1>=0&&x0+1<cols&&y0>=0&&y0<rows)atomicAdd(result+(long long)y0*cols+x0+1,g*(d*b));
        if(x0>=0&&x0<cols&&y0+1>=0&&y0+1<rows)atomicAdd(result+(long long)(y0+1)*cols+x0,g*(a*e));
        if(x0+1>=0&&x0+1<cols&&y0+1>=0&&y0+1<rows)atomicAdd(result+(long long)(y0+1)*cols+x0+1,g*(d*e));
    }
}
#define TRANSPOSE_ARGS(V,C,Z) const V* g,const C* px,const C* vs,const V* w,const Z* z,V* out,\
    int nx,int ny,int nz,int rows,int cols
extern "C" __global__ void fdk_transpose_float64(TRANSPOSE_ARGS(double,double,double)) {
    transpose_fdk(g,px,vs,w,z,out,nx,ny,nz,rows,cols,false);
}
extern "C" __global__ void fdk_transpose_mixed(TRANSPOSE_ARGS(float,double,double)) {
    transpose_fdk(g,px,vs,w,z,out,nx,ny,nz,rows,cols,false);
}
extern "C" __global__ void fdk_transpose_float32(TRANSPOSE_ARGS(float,float,float)) {
    transpose_fdk(g,px,vs,w,z,out,nx,ny,nz,rows,cols,true);
}

// Preserve per-view rounding and accumulation order while retaining each voxel
// across the tile. Geometry is shared by all z samples of a column.
template<class V, class C, bool fast, bool compensated>
__device__ void fdk_batch(const V* projections, const C* px, const C* scale,
    const V* weight, const C* gz, V* result, V* correction,
    int nx, int ny, int nz, int views, int rows, int cols) {
    long long columns=(long long)nx*ny, n=columns*nz, plane=(long long)rows*cols;
    for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x; i<n;
        i+=(long long)gridDim.x*blockDim.x) {
        V total=result[i], error=compensated?correction[i]:V(0);
        int z=i%nz;
        long long column=i/nz;
        for(int view=0;view<views;view++) {
            long long key=view*columns+column;
            C x=px[key], y;
            if constexpr(fast) y=fmaf(gz[z],scale[key],(rows-1)/2.0f);
            else y=gz[z]*scale[key]+(rows-1)/2.0;
            V value=0;
            C upper=fast?C(2147483520.0):C(2147483646.0);
            if(isfinite(x)&&isfinite(y)&&x>C(-2147483648.0)&&x<upper
                &&y>C(-2147483648.0)&&y<upper) {
                int x0=(int)floor(x), y0=(int)floor(y);
                V a=x0+1-x,b=y0+1-y,d=x-x0,e=y-y0;
                const V* image=projections+view*plane;
                if(x0>=0&&x0<cols&&y0>=0&&y0<rows)
                    value=fma(image[(long long)y0*cols+x0],a*b,value);
                if(x0+1>=0&&x0+1<cols&&y0>=0&&y0<rows)
                    value=fma(image[(long long)y0*cols+x0+1],d*b,value);
                if(x0>=0&&x0<cols&&y0+1>=0&&y0+1<rows)
                    value=fma(image[(long long)(y0+1)*cols+x0],a*e,value);
                if(x0+1>=0&&x0+1<cols&&y0+1>=0&&y0+1<rows)
                    value=fma(image[(long long)(y0+1)*cols+x0+1],d*e,value);
            }
            V increment=value*weight[key];
            if constexpr(compensated) {
                V residual=increment-error, next=total+residual;
                error=(next-total)-residual;
                total=next;
            } else total+=increment;
        }
        result[i]=total;
        if constexpr(compensated) correction[i]=error;
    }
}

#define FDK_TILE(NAME,V,C,FAST,COMPENSATED) \
extern "C" __global__ void fdk_batch_##NAME( \
    const V* data,const C* px,const C* scale,const V* w,const C* z,V* out,V* correction, \
    int nx,int ny,int nz,int views,int rows,int cols) { \
    fdk_batch<V,C,FAST,COMPENSATED>(data,px,scale,w,z,out,correction,nx,ny,nz,views,rows,cols); \
}
FDK_TILE(float64,double,double,false,false)
FDK_TILE(mixed,float,double,false,true)
FDK_TILE(float32,float,float,true,false)

#define TRANSPOSE_TILE(NAME,V,C,FAST) \
extern "C" __global__ void fdk_transpose_batch_##NAME(TRANSPOSE_ARGS(V,C,C)) { \
    long long column=(long long)blockIdx.y*nx*ny; \
    long long view=(long long)blockIdx.y*rows*cols; \
    transpose_fdk(g,px+column,vs+column,w+column,z,out+view,nx,ny,nz,rows,cols,FAST); \
}
TRANSPOSE_TILE(float64,double,double,false)
TRANSPOSE_TILE(mixed,float,double,false)
TRANSPOSE_TILE(float32,float,float,true)

template<class C,class V>
__device__ void geometry(const double* x,const double* y,const double* cs,
    C* px,C* scale,V* weight,int views,int nx,int ny,double sid,double sdd,
    double pu,double pv,double center) {
    long long columns=(long long)nx*ny,n=views*columns;
    for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;i<n;
        i+=(long long)gridDim.x*blockDim.x) {
        long long j=i%columns;
        int view=i/columns;
        double c=cs[2*view],s=cs[2*view+1],a=x[j/ny],b=y[j%ny];
        double depth=sid-(a*c+b*s);
        px[i]=C((-a*s+b*c)*sdd/depth/pu+center);
        scale[i]=C((sdd/depth)/pv);
        double w=sid/depth;
        weight[i]=V(w*w);
    }
}
#define GEOMETRY_TILE(NAME,C,V) \
extern "C" __global__ void fdk_geometry_##NAME(const double* x,const double* y,const double* cs, \
    C* px,C* scale,V* weight,int views,int nx,int ny,double sid,double sdd, \
    double pu,double pv,double center) { \
    geometry(x,y,cs,px,scale,weight,views,nx,ny,sid,sdd,pu,pv,center); \
}
GEOMETRY_TILE(float64,double,double)
GEOMETRY_TILE(mixed,double,float)
GEOMETRY_TILE(float32,float,float)
