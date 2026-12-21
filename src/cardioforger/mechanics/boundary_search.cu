// SPDX-License-Identifier: GPL-3.0-only
// GPU search port of CBContactHandling::CheckIfSlave, KIT-IBT/CardioMechanics
// e8858d781ce12af1fca093a81a0a06522ad738bd.
// One thread per master Gauss point. Preserve an old valid match before trying
// all slaves in source order. Failed-old neighbor-ring preference is not used.
// minimum_cosine 0 keeps upstream; above it, near-perpendicular surfaces never match.
struct V3 {
  double x, y, z;
  __device__ V3 operator+(V3 b) const {return {x+b.x,y+b.y,z+b.z};}
  __device__ V3 operator-(V3 b) const {return {x-b.x,y-b.y,z-b.z};}
  __device__ V3 operator*(double a) const {return {x*a,y*a,z*a};}
};
__device__ V3 cross3(V3 a,V3 b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
__device__ double dot3(V3 a,V3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ double norm3(V3 a){return sqrt(dot3(a,a));}
__device__ V3 load3(const double* x,long long i){return {x[3*i],x[3*i+1],x[3*i+2]};}
__device__ bool valid_slave(const double* x,const long long* slave,long long s,V3 p,V3 normal,double max_distance,double minimum_cosine){
  V3 a=load3(x,slave[3*s]),b=load3(x,slave[3*s+1]),c=load3(x,slave[3*s+2]);
  V3 cross=cross3(b-a,c-a);
  double twice_area=norm3(cross);
  if(!(twice_area>0.0))return false;
  V3 sn=cross*(1.0/twice_area);
  double denominator=dot3(normal,sn);
  if(!(denominator>minimum_cosine))return false;
  double t=dot3(a-p,sn)/denominator;
  if(!(fabs(t)<=max_distance))return false;
  V3 ip=p+normal*t;
  double area_sum=norm3(cross3(a-ip,b-ip))+norm3(cross3(b-ip,c-ip))+norm3(cross3(a-ip,c-ip));
  return fabs(area_sum-twice_area)<1e-6;
}
extern "C" __global__ void search_contact(
 int queries,int slaves,const double* x,const long long* master,const long long* slave,
 long long* matches,double max_distance,double minimum_cosine){
 int q=blockIdx.x*blockDim.x+threadIdx.x;if(q>=queries)return;
 int m=q/3,g=q%3;
 V3 a=load3(x,master[3*m]),b=load3(x,master[3*m+1]),c=load3(x,master[3*m+2]);
 V3 normal=cross3(b-a,c-a);
 double length=norm3(normal);
 if(!(length>0.0)){matches[q]=-1;return;}
 normal=normal*(1.0/length);
 V3 p=a*(g==0?2.0/3.0:1.0/6.0)+b*(g==1?2.0/3.0:1.0/6.0)+c*(g==2?2.0/3.0:1.0/6.0);
 long long old=matches[q];
 if(old>=0 && old<slaves && valid_slave(x,slave,old,p,normal,max_distance,minimum_cosine))return;
 for(int s=0;s<slaves;s++){
   if(valid_slave(x,slave,s,p,normal,max_distance,minimum_cosine)){matches[q]=s;return;}
 }
 matches[q]=-1;
}
