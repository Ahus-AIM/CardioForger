// Replays the exact boundary_paths traversal for a first-order VJP.
// Loaded after realism_boundary.cu for shared FP64 intersection primitives.
#ifndef PATH_GRADIENT_SKIP_ZERO
#define PATH_GRADIENT_SKIP_ZERO 1
#endif
extern "C" __global__ void boundary_gradient_crossings(
 const float* points,const float* element_x,int E,long long first_ray,int work,
 const double* triangles,const double* low,const double* high,const int* left,const int* right,
 const int* begin,const int* count,const int* order,int capacity,
 double* times,int* signs,int* ids,double* result,int* flags,int* stats,const double* upstream){
 int row=blockIdx.x*blockDim.x+threadIdx.x;if(row>=work)return;
 long long ray=first_ray+row,s=ray/E;int e=ray%E;
#if PATH_GRADIENT_SKIP_ZERO
 if(upstream[ray]==0){result[row]=0;for(int k=0;k<4;k++)stats[4*row+k]=0;return;}
#endif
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
   times[row*capacity+hits]=t;signs[row*capacity+hits]=(den>0?1:-1);ids[row*capacity+hits]=order[begin[node]+j];hits++;
  }
  if(flags[4*row+1])break;
 }
 double* T=times+row*capacity;int* S=signs+row*capacity;int* I=ids+row*capacity;int winding=0;
 for(int i=0;i<hits;i++){winding+=S[i];double t=T[i];int sign=S[i],id=I[i],j=i-1;while(j>=0&&T[j]>t){T[j+1]=T[j];S[j+1]=S[j];I[j+1]=I[j];j--;}T[j+1]=t;S[j+1]=sign;I[j+1]=id;}
 int maxw=winding;double previous=0,sum=0;if(winding<0)flags[4*row+2]=1;
 for(int i=0;i<hits;){double t=T[i],clipped=fmin(1.0,t);if(winding>0&&clipped>previous)sum+=clipped-previous;
  previous=fmax(previous,clipped);int event=0;do{event+=S[i];i++;}while(i<hits&&T[i]==t);
  winding-=event;if(winding<0)flags[4*row+2]=1;if(winding>maxw)maxw=winding;
 }
 if(winding>0&&previous<1)sum+=1-previous;
 if(!isfinite(sum)||sum<0||sum>1.00000000000001)flags[4*row+2]=1;
 result[row]=sum*length;stats[4*row]=hits;stats[4*row+1]=visited;stats[4*row+2]=tests;stats[4*row+3]=maxw;
 // Derivative on a fixed intersection topology. Coincident crossings and
 // endpoint/edge/coplanar events have no unique classical derivative.
 for(int i=0;i<hits;i++)if(T[i]==0||T[i]==1||(i>0&&T[i]==T[i-1]))flags[4*row+3]=1;
 if(flags[4*row]||flags[4*row+1]||flags[4*row+2]||flags[4*row+3])return;
}
extern "C" __global__ void boundary_chord_vjp(
 const float* points,const float* element_x,int E,long long first_ray,int work,
 const double* triangles,int capacity,const double* times,const int* signs,const int* ids,
 const double* result,const int* stats,const double* upstream,double* grad_points,
 double* grad_elements,double* grad_triangles){
 int row=blockIdx.x*blockDim.x+threadIdx.x;if(row>=work)return;
 long long ray=first_ray+row,s=ray/E;int e=ray%E;
#if PATH_GRADIENT_SKIP_ZERO
 if(upstream[ray]==0)return;
#endif
 double o[3]={(double)element_x[e],0,0},d[3]={(double)points[3*s]-o[0],(double)points[3*s+1],(double)points[3*s+2]};
 double length=sqrt(dot3(d,d));if(length==0)return;
 double sum=result[row]/length;int hits=stats[4*row];
 const double* T=times+row*capacity;const int* S=signs+row*capacity;const int* I=ids+row*capacity;
 double g=upstream[ray],gq[3],go[3];
 for(int k=0;k<3;k++){gq[k]=g*sum*d[k]/length;go[k]=-gq[k];}
 int winding=0;for(int i=0;i<hits;i++)winding+=S[i];
 for(int i=0;i<hits;i++){
  int after=winding-S[i];double coefficient=(winding>0?1.0:0.0)-(after>0?1.0:0.0);winding=after;
  double t=T[i];if(coefficient==0||t<=0||t>=1)continue;
  const double* tri=triangles+9*I[i];double a[3],b[3],p[3],normal[3];
  for(int k=0;k<3;k++){a[k]=tri[3+k]-tri[k];b[k]=tri[6+k]-tri[k];p[k]=o[k]+t*d[k]-tri[k];}
  cross3(a,b,normal);double den=dot3(normal,d);
  double aa=dot3(a,a),ab=dot3(a,b),bb=dot3(b,b),pa=dot3(p,a),pb=dot3(p,b),det=aa*bb-ab*ab;
  double bary[3];bary[1]=(pa*bb-pb*ab)/det;bary[2]=(pb*aa-pa*ab)/det;bary[0]=1-bary[1]-bary[2];
  double scale=g*length*coefficient/den;
  for(int k=0;k<3;k++){
   double u=scale*normal[k];gq[k]-=t*u;go[k]+=(t-1)*u;
   for(int vertex=0;vertex<3;vertex++)atomicAdd(grad_triangles+9*I[i]+3*vertex+k,bary[vertex]*u);
  }
 }
 for(int k=0;k<3;k++)atomicAdd(grad_points+3*s+k,gq[k]);
 atomicAdd(grad_elements+e,go[0]);

}
