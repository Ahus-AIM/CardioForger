// FP64 oriented native-boundary crossings. Half-open projected edges follow cavity_index_kernels.cu.
__device__ double dot3(const double* a,const double* b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
__device__ void cross3(const double* a,const double* b,double* out){out[0]=a[1]*b[2]-a[2]*b[1];out[1]=a[2]*b[0]-a[0]*b[2];out[2]=a[0]*b[1]-a[1]*b[0];}
// Bounds contain the original RN division slab endpoints. Each reciprocal is
// enclosed once per ray; directed multiplication then encloses each quotient.
// Parallel axes retain their exact original comparison (no 0 * infinity).
#ifndef BOUNDARY_CACHED_SLABS
#define BOUNDARY_CACHED_SLABS 0
#endif
__device__ void ray_inverse(const double* d,double* inverse_low,double* inverse_high){
#if BOUNDARY_CACHED_SLABS
 for(int k=0;k<3;k++)if(d[k]!=0){inverse_low[k]=__ddiv_rd(1.0,d[k]);inverse_high[k]=__ddiv_ru(1.0,d[k]);}
#endif
}
__device__ bool boxhit(const double* o,const double* d,const double* low,const double* high,
 const double* inverse_low,const double* inverse_high){
#if BOUNDARY_CACHED_SLABS
 double a=0,b=1.0/0.0;
 for(int k=0;k<3;k++){
  if(d[k]==0){if(o[k]<low[k]||o[k]>high[k])return false;}
  else{
   double near=(d[k]>0?low[k]:high[k])-o[k];
   double far=(d[k]>0?high[k]:low[k])-o[k];
   double x=__dmul_rd(near,near>=0?inverse_low[k]:inverse_high[k]);
   double y=__dmul_ru(far,far>=0?inverse_high[k]:inverse_low[k]);
   a=fmax(a,x);b=fmin(b,y);
  }
 }
 return b>=a;
#else
 double a=0,b=1.0/0.0;for(int k=0;k<3;k++){if(d[k]==0){if(o[k]<low[k]||o[k]>high[k])return false;}
 else{double x=(low[k]-o[k])/d[k],y=(high[k]-o[k])/d[k];if(x>y){double t=x;x=y;y=t;}a=fmax(a,x);b=fmin(b,y);}}
 return b>=a;
#endif
}
extern "C" __global__ void boundary_paths(
 const float* points,const float* element_x,int E,long long first_ray,int work,
 const double* triangles,const double* low,const double* high,const int* left,const int* right,
 const int* begin,const int* count,const int* order,int capacity,
 double* times,int* signs,double* result,int* flags,int* stats){
 int row=blockIdx.x*blockDim.x+threadIdx.x;if(row>=work)return;
 long long ray=first_ray+row,s=ray/E;int e=ray%E;
 double o[3]={(double)element_x[e],0,0},d[3]={(double)points[3*s]-o[0],(double)points[3*s+1],(double)points[3*s+2]};
 double inverse_low[3],inverse_high[3];ray_inverse(d,inverse_low,inverse_high);
 double length=sqrt(dot3(d,d));if(length==0){result[row]=0;return;}
 int kz=0;for(int k=1;k<3;k++)if(fabs(d[k])>fabs(d[kz]))kz=k;
 int kx=(kz+1)%3,ky=(kx+1)%3;if(d[kz]<0){int t=kx;kx=ky;ky=t;}
 double sx=d[kx]/d[kz],sy=d[ky]/d[kz];int stack[64],sp=1,hits=0,visited=0,tests=0;stack[0]=0;
 while(sp){int node=stack[--sp];visited++;if(!boxhit(o,d,low+3*node,high+3*node,inverse_low,inverse_high))continue;
  if(count[node]==0){if(sp+2>64){flags[4*row]=1;break;}stack[sp++]=right[node];stack[sp++]=left[node];continue;}
  for(int j=0;j<count[node];j++){
   const double* tri=triangles+9*order[begin[node]+j];tests++;
   double a[3],b[3],c[3],ab[3],ac[3],normal[3],lo[3],hi[3];
   for(int k=0;k<3;k++){a[k]=tri[k]-o[k];b[k]=tri[3+k]-o[k];c[k]=tri[6+k]-o[k];ab[k]=b[k]-a[k];ac[k]=c[k]-a[k];lo[k]=fmin(tri[k],fmin(tri[3+k],tri[6+k]));hi[k]=fmax(tri[k],fmax(tri[3+k],tri[6+k]));}
   if(!boxhit(o,d,lo,hi,inverse_low,inverse_high))continue;
   cross3(ab,ac,normal);double den=dot3(normal,d),numerator=dot3(normal,a);
   if(den==0){if(numerator==0)flags[4*row+3]=1;continue;}
   double t=numerator/den;if(t<0||!isfinite(t))continue;
   double x[3]={a[kx]-sx*a[kz],b[kx]-sx*b[kz],c[kx]-sx*c[kz]};
   double y[3]={a[ky]-sy*a[kz],b[ky]-sy*b[kz],c[ky]-sy*c[kz]};
   double det=(x[1]-x[0])*(y[2]-y[0])-(y[1]-y[0])*(x[2]-x[0]);
   if(det==0){flags[4*row+3]=1;continue;}
   if(det<0){double tx=x[1];x[1]=x[2];x[2]=tx;double ty=y[1];y[1]=y[2];y[2]=ty;}
   bool inside=true,edge=false;
   for(int k=0;k<3;k++){int z=(k+1)%3;double cross=x[k]*y[z]-y[k]*x[z];double dx=x[z]-x[k],dy=y[z]-y[k];
    if(cross==0)edge=true;bool closed=dy>0||(dy==0&&dx<0);
    if(!(cross>0||(cross==0&&closed))){inside=false;break;}}
   if(edge)flags[4*row+3]=1;
   if(!inside)continue;
   if(hits>=capacity){flags[4*row+1]=1;break;}
   times[row*capacity+hits]=t;signs[row*capacity+hits]=(den>0?1:-1);hits++;
  }
  if(flags[4*row+1])break;
 }
 double* T=times+row*capacity;int* S=signs+row*capacity;int winding=0;
 for(int i=0;i<hits;i++){winding+=S[i];double t=T[i];int sign=S[i],j=i-1;while(j>=0&&T[j]>t){T[j+1]=T[j];S[j+1]=S[j];j--;}T[j+1]=t;S[j+1]=sign;}
 int maxw=winding;double previous=0,sum=0;if(winding<0)flags[4*row+2]=1;
 for(int i=0;i<hits;){double t=T[i],clipped=fmin(1.0,t);if(winding>0&&clipped>previous)sum+=clipped-previous;
  previous=fmax(previous,clipped);int event=0;do{event+=S[i];i++;}while(i<hits&&T[i]==t);
  winding-=event;if(winding<0)flags[4*row+2]=1;if(winding>maxw)maxw=winding;
 }
 if(winding>0&&previous<1)sum+=1-previous;
 if(!isfinite(sum)||sum<0||sum>1.00000000000001)flags[4*row+2]=1;
 result[row]=sum*length;stats[4*row]=hits;stats[4*row+1]=visited;stats[4*row+2]=tests;stats[4*row+3]=maxw;
}
