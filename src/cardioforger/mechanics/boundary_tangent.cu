// SPDX-License-Identifier: GPL-3.0-only
// Exact geometry derivatives of the pinned KIT-IBT/CardioMechanics triangle
// contact and follower-pressure residuals. Forward dual numbers replace the
// upstream coordinate finite differences; correspondences are held fixed.
struct D {
 double v, d[18];
 __device__ D(double value=0):v(value){for(int i=0;i<18;i++)d[i]=0;}
};
__device__ D operator+(D a,D b){D c(a.v+b.v);for(int i=0;i<18;i++)c.d[i]=a.d[i]+b.d[i];return c;}
__device__ D operator-(D a,D b){D c(a.v-b.v);for(int i=0;i<18;i++)c.d[i]=a.d[i]-b.d[i];return c;}
__device__ D operator*(D a,D b){D c(a.v*b.v);for(int i=0;i<18;i++)c.d[i]=a.d[i]*b.v+a.v*b.d[i];return c;}
__device__ D operator/(D a,D b){D c(a.v/b.v);for(int i=0;i<18;i++)c.d[i]=(a.d[i]-c.v*b.d[i])/b.v;return c;}
__device__ D sqrtd(D a){D c(sqrt(a.v));if(c.v>0)for(int i=0;i<18;i++)c.d[i]=a.d[i]/(2*c.v);return c;}
__device__ D absd(D a){return a.v<0?D(-1)*a:a;}
struct V {
 D x,y,z;
 __device__ V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
 __device__ V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
 __device__ V operator*(D a)const{return {x*a,y*a,z*a};}
 __device__ V operator/(D a)const{return {x/a,y/a,z/a};}
};
__device__ V crossv(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
__device__ D dotv(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ D normv(V a){return sqrtd(dotv(a,a));}
extern "C" __global__ void contact_tangent(
 int count,const double* x,const long long* ids,const double* shape,const bool* active,
 double alpha,double transition,double scaling,int balanced,double* matrix){
 int q=blockIdx.x*blockDim.x+threadIdx.x;if(q>=count)return;
 double* out=matrix+q*324;
 if(!active[q]){for(int i=0;i<324;i++)out[i]=0;return;}
 V p[6];
 for(int i=0;i<6;i++){
  long long n=ids[q*6+i];
  p[i]={D(x[3*n]),D(x[3*n+1]),D(x[3*n+2])};
  p[i].x.d[3*i]=1;p[i].y.d[3*i+1]=1;p[i].z.d[3*i+2]=1;
 }
 V mc=crossv(p[1]-p[0],p[2]-p[0]),sc=crossv(p[4]-p[3],p[5]-p[3]);
 D mlen=normv(mc),slen=normv(sc);
 V mn=mc/mlen,sn=sc/slen;
 V gp=p[0]*D(shape[3*q])+p[1]*D(shape[3*q+1])+p[2]*D(shape[3*q+2]);
 D dist=absd(dotv(gp-p[3],sn));
 D other=absd(dotv(gp+mn*dist-p[3],sn));
 if(other.v>dist.v)mn=mn*D(-1);
 D t=dotv(p[3]-gp,sn)/dotv(mn,sn);
 V ip=gp+mn*t;
 D gap=normv(ip-gp);
 D magnitude=gap.v<transition?gap*gap/D(2*transition):gap-D(transition/2);
 V force=mn*(D(-alpha*scaling/6)*mlen*magnitude);
 V foot=ip+sn*dotv(ip-p[3],sn);
 V sub[3]={crossv(p[4]-foot,p[5]-foot),crossv(p[5]-foot,p[3]-foot),
           crossv(p[3]-foot,p[4]-foot)};
 D sw[3];
 for(int i=0;i<3;i++)sw[i]=(balanced?dotv(sub[i],sn):normv(sub[i]))/slen;
 for(int i=0;i<6;i++){
  V f=force*(i<3?D(shape[3*q+i]):D(-1)*sw[i-3]);
  for(int j=0;j<18;j++){out[(3*i)*18+j]=f.x.d[j];out[(3*i+1)*18+j]=f.y.d[j];out[(3*i+2)*18+j]=f.z.d[j];}
 }
}
extern "C" __global__ void pressure_tangent(
 int count,const double* x,const long long* ids,const double* pressures,double* matrix){
 int q=blockIdx.x*blockDim.x+threadIdx.x;if(q>=count)return;
 double u[3],v[3];
 for(int k=0;k<3;k++){u[k]=x[ids[3*q+1]*3+k]-x[ids[3*q]*3+k];v[k]=x[ids[3*q+2]*3+k]-x[ids[3*q]*3+k];}
 for(int col=0;col<9;col++){
  int a=col/3,k=col%3;
  double du[3]={0,0,0},dv[3]={0,0,0};du[k]=a==0?-1:(a==1?1:0);dv[k]=a==0?-1:(a==2?1:0);
  double df[3]={du[1]*v[2]-du[2]*v[1]+u[1]*dv[2]-u[2]*dv[1],
                du[2]*v[0]-du[0]*v[2]+u[2]*dv[0]-u[0]*dv[2],
                du[0]*v[1]-du[1]*v[0]+u[0]*dv[1]-u[1]*dv[0]};
  for(int row=0;row<9;row++)matrix[q*81+row*9+col]=-pressures[q]*df[row%3]/6;
 }
}
extern "C" __global__ void apply_boundary(
 int count,int nodes_per_element,const long long* ids,const double* matrix,const double* vector,double* out){
 int q=(blockIdx.x*blockDim.x+threadIdx.x)/32;if(q>=count)return;
 int lane=threadIdx.x%32;
 int width=3*nodes_per_element;
 double v=lane<width?vector[ids[q*nodes_per_element+lane/3]*3+lane%3]:0;
 for(int row=0;row<width;row++){
  double value=lane<width?matrix[q*width*width+row*width+lane]*v:0;
  for(int delta=16;delta>0;delta/=2)value+=__shfl_down_sync(0xffffffff,value,delta);
  if(lane==0)atomicAdd(out+ids[q*nodes_per_element+row/3]*3+row%3,value);
 }
}
