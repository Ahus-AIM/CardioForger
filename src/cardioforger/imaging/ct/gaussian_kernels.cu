#if CT_GAUSSIAN_FP32
using scalar_t = float;
#else
using scalar_t = double;
#endif
// Separable FP32/FP64 Gaussian and exact transpose of the declared padding operation.
// No atomics, fast math, support truncation change or cross-image interactions.
template<int AXIS, bool SLOPE>
__device__ void gaussian_pass(const scalar_t* __restrict__ input,
    const scalar_t* __restrict__ weights,const scalar_t* __restrict__ derivative,
    scalar_t* __restrict__ output,scalar_t* __restrict__ slope,
    int rows,int cols,int radius,int replicate) {
    extern __shared__ scalar_t tile[];
    int x,y,batch;
    if(AXIS==0) {
        int line=blockIdx.y;
        batch=line/rows;y=line%rows;x=blockIdx.x*128+threadIdx.x;
        for(int j=threadIdx.x;j<128+2*radius;j+=128) {
            int xx=blockIdx.x*128+j-radius;
            bool valid=xx>=0&&xx<cols;
            if(replicate)xx=max(0,min(cols-1,xx));
            tile[j]=(valid||replicate)?input[((long long)batch*rows+y)*cols+xx]:0.0;
        }
    } else {
        batch=blockIdx.z;x=blockIdx.x*32+threadIdx.x;y=blockIdx.y*8+threadIdx.y;
        for(int j=threadIdx.y;j<8+2*radius;j+=8) {
            int yy=blockIdx.y*8+j-radius;
            bool valid=yy>=0&&yy<rows;
            if(replicate)yy=max(0,min(rows-1,yy));
            tile[j*32+threadIdx.x]=(x<cols&&(valid||replicate))?
                input[((long long)batch*rows+yy)*cols+x]:0.0;
        }
    }
    __syncthreads();
    if(x>=cols||y>=rows)return;
    scalar_t value=0.0,ds=0.0;
    for(int j=0;j<2*radius+1;j++) {
        scalar_t v=AXIS==0?tile[threadIdx.x+j]:tile[(threadIdx.y+j)*32+threadIdx.x];
        value+=v*weights[j];
        if(SLOPE)ds+=v*derivative[j];
    }
    long long i=((long long)batch*rows+y)*cols+x;
    output[i]=value;
    if(SLOPE)slope[i]=ds;
}
#define PASS_ARGS const scalar_t* in,const scalar_t* k,const scalar_t* dk,scalar_t* out,\
    scalar_t* ds,int rows,int cols,int radius,int replicate
extern "C" __global__ void gaussian_x(PASS_ARGS) {
    gaussian_pass<0,false>(in,k,dk,out,ds,rows,cols,radius,replicate);
}
extern "C" __global__ void gaussian_x_slope(PASS_ARGS) {
    gaussian_pass<0,true>(in,k,dk,out,ds,rows,cols,radius,replicate);
}
extern "C" __global__ void gaussian_y(PASS_ARGS) {
    gaussian_pass<1,false>(in,k,dk,out,ds,rows,cols,radius,replicate);
}
extern "C" __global__ void gaussian_y_slope(PASS_ARGS) {
    gaussian_pass<1,true>(in,k,dk,out,ds,rows,cols,radius,replicate);
}

// Interior values use a zero-padded Gaussian transpose. Replicate-padding folds
// additional cotangents onto each boundary input, through prefix/suffix sums.
extern "C" __global__ void gaussian_replicate_edges(
    const scalar_t* gradient,const scalar_t* prefix,const scalar_t* suffix,scalar_t* result,
    int batches,int rows,int cols,int radius,int axis) {
    int lines=batches*(axis==0?rows:cols),length=axis==0?cols:rows;
    for(int line=blockIdx.x*blockDim.x+threadIdx.x;line<lines;line+=blockDim.x*gridDim.x) {
        int batch=line/(axis==0?rows:cols),cross=line%(axis==0?rows:cols);
        long long first=axis==0?((long long)batch*rows+cross)*cols:
            (long long)batch*rows*cols+cross;
        int stride=axis==0?1:cols;
        if(length==1) {result[first]=gradient[first]*prefix[2*radius];continue;}
        scalar_t left=0.0,right=0.0;
        for(int y=0;y<=min(length-1,radius);y++) {
            left+=gradient[first+(long long)y*stride]*prefix[radius-y];
            right+=gradient[first+(long long)(length-1-y)*stride]*suffix[radius+y];
        }
        result[first]=left;
        result[first+(long long)(length-1)*stride]=right;
    }
}
