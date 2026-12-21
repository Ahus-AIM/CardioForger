// FP64 cavity events. Each original scalar operation is separately
// rounded; no FMA contraction, global bounding-box padding or boolean compaction.
__device__ __forceinline__ long long clip(long long x,long long lo,long long hi) {
 return x<lo ? lo : x>hi ? hi : x;
}
template<bool roi> __device__ __forceinline__ void crossing_events(
 const double* triangles,long long nt,int nx,int ny,int nz,double ox,double oy,double oz,
 double spacing,double inverse_spacing,double jy,double jz,int ry0,int rz0,int rny,int rnz,int* count) {
 __shared__ double c[10]; // x0,dx1,dx2,y0,z0,dy1,dz1,dy2,dz2,det
 __shared__ long long first_y,first_z,ey,ez;
 __shared__ int active;
 for(long long tri=blockIdx.x;tri<nt;tri+=gridDim.x) {
  if(threadIdx.x==0) {
   const double* v=triangles+9*tri;
   c[0]=v[0];c[1]=__dsub_rn(v[3],v[0]);c[2]=__dsub_rn(v[6],v[0]);c[3]=v[1];c[4]=v[2];
   c[5]=__dsub_rn(v[4],v[1]);c[6]=__dsub_rn(v[5],v[2]);
   c[7]=__dsub_rn(v[7],v[1]);c[8]=__dsub_rn(v[8],v[2]);
   c[9]=__dsub_rn(__dmul_rn(c[5],c[8]),__dmul_rn(c[7],c[6]));
   active=fabs(c[9])>0;
   if(active) {
    double ymin=fmin(v[1],fmin(v[4],v[7])),ymax=fmax(v[1],fmax(v[4],v[7]));
    double zmin=fmin(v[2],fmin(v[5],v[8])),zmax=fmax(v[2],fmax(v[5],v[8]));
    long long fy=(long long)ceil(__dsub_rn(__dmul_rn(__dsub_rn(ymin,oy),inverse_spacing),.5));
    long long ly=(long long)floor(__dsub_rn(__dmul_rn(__dsub_rn(ymax,oy),inverse_spacing),.5));
    long long fz=(long long)ceil(__dsub_rn(__dmul_rn(__dsub_rn(zmin,oz),inverse_spacing),.5));
    long long lz=(long long)floor(__dsub_rn(__dmul_rn(__dsub_rn(zmax,oz),inverse_spacing),.5));
    first_y=clip(fy,0,ny);first_z=clip(fz,0,nz);
    ey=clip(ly,-1,ny-1)-first_y+1;ez=clip(lz,-1,nz-1)-first_z+1;
    active=ey>0 && ez>0;
   }
  }
  __syncthreads();
  if(active) {
   long long per=ey*ez;
   for(long long o=threadIdx.x;o<per;o+=blockDim.x) {
    long long y=first_y+o/ez,z=first_z+o%ez;
    double qy=__dsub_rn(__dadd_rn(oy,__dmul_rn(__dadd_rn(__dadd_rn(double(y),.5),jy),spacing)),c[3]);
    double qz=__dsub_rn(__dadd_rn(oz,__dmul_rn(__dadd_rn(__dadd_rn(double(z),.5),jz),spacing)),c[4]);
    double a=__ddiv_rn(__dsub_rn(__dmul_rn(qy,c[8]),__dmul_rn(c[7],qz)),c[9]);
    double b=__ddiv_rn(__dsub_rn(__dmul_rn(c[5],qz),__dmul_rn(qy,c[6])),c[9]);
    if(!(a>=0 && b>=0 && __dadd_rn(a,b)<=1))continue;
    double x=__dadd_rn(c[0],__dmul_rn(a,c[1]));x=__dadd_rn(x,__dmul_rn(b,c[2]));
    long long start=(long long)floor(__dsub_rn(__dmul_rn(__dsub_rn(x,ox),inverse_spacing),.5))+1;
    if(start>=nx)continue;start=start<0?0:start;
    if constexpr (roi) atomicAdd(count+(start*rny+(y-ry0))*rnz+(z-rz0),1);
    else atomicAdd(count+(start*ny+y)*nz+z,1);
   }
  }
  __syncthreads();
 }
}
extern "C" __global__ void events(
 const double* triangles,long long nt,int nx,int ny,int nz,double ox,double oy,double oz,
 double spacing,double inverse_spacing,double jy,double jz,int* count) {
 crossing_events<false>(triangles,nt,nx,ny,nz,ox,oy,oz,spacing,inverse_spacing,jy,jz,0,0,ny,nz,count);
}
extern "C" __global__ void roi_events(
 const double* triangles,long long nt,int nx,int ny,int nz,double ox,double oy,double oz,
 double spacing,double inverse_spacing,double jy,double jz,int ry0,int rz0,int rny,int rnz,int* count) {
 crossing_events<true>(triangles,nt,nx,ny,nz,ox,oy,oz,spacing,inverse_spacing,jy,jz,ry0,rz0,rny,rnz,count);
}
extern "C" __global__ void prefix_paint(const int* count,int nx,long long columns,int label,int* part) {
 for(long long col=(long long)blockIdx.x*blockDim.x+threadIdx.x;col<columns;col+=(long long)gridDim.x*blockDim.x) {
  bool odd=false;
  for(int x=0;x<nx;x++) {
   long long i=(long long)x*columns+col;odd^=(count[i]&1)!=0;
   if(odd && part[i]==0)part[i]=label;
  }
 }
}

extern "C" __global__ void prefix_parity(
    const int* count, int nx, long long columns, bool* parity) {
    for(long long col=(long long)blockIdx.x*blockDim.x+threadIdx.x;col<columns;
        col+=(long long)gridDim.x*blockDim.x) {
        bool odd=false;
        for(int x=0;x<nx;++x) {
            long long index=(long long)x*columns+col;
            odd ^= (count[index]&1)!=0;
            parity[index]=odd;
        }
    }
}

extern "C" __global__ void roi_prefix_paint(const int* count,int nx,int ny,int nz,int ry0,int rz0,int rny,int rnz,int label,int* part) {
 long long columns=(long long)rny*rnz;
 for(long long col=(long long)blockIdx.x*blockDim.x+threadIdx.x;col<columns;col+=(long long)gridDim.x*blockDim.x) {
  bool odd=false;long long global_y=ry0+col/rnz,global_z=rz0+col%rnz;
  for(int x=0;x<nx;x++) {
   long long ci=(long long)x*columns+col,pi=((long long)x*ny+global_y)*nz+global_z;
   odd^=(count[ci]&1)!=0;
   if(odd && part[pi]==0)part[pi]=label;
  }
 }
}
