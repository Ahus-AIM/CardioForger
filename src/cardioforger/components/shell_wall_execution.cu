typedef long long int64_t;
#define INFINITY __int_as_float(0x7f800000)
typedef SCALAR_TYPE S;
struct V { S x,y,z; };
__device__ V add(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
__device__ V sub(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
__device__ V mul(V a,S b){return {a.x*b,a.y*b,a.z*b};}
__device__ S dot(V a,V b){return (a.x*b.x+a.y*b.y)+a.z*b.z;}
__device__ V get(const S*a,int64_t i){return {a[3*i],a[3*i+1],a[3*i+2]};}
__device__ void put(S*a,int64_t i,V v){a[3*i]=v.x;a[3*i+1]=v.y;a[3*i+2]=v.z;}
__device__ S lo(S a,S b){return a<b?b:a;}
__device__ V closest(V p,V a,V b,V c,int *kind=nullptr){
 if(kind)*kind=0;
 V ab=sub(b,a),ac=sub(c,a),r=sub(p,a);
 S aa=dot(ab,ab),bb=dot(ab,ac),cc=dot(ac,ac),ra=dot(r,ab),rc=dot(r,ac);
 S den=lo(aa*cc-bb*bb,S(1e-30));
 S u=(ra*cc-rc*bb)/den,v=(rc*aa-ra*bb)/den;
 V best=add(add(a,mul(ab,u)),mul(ac,v));
 S dist=(u>=0&&v>=0&&u+v<=1)?dot(sub(p,best),sub(p,best)):S(INFINITY);
 V left[3]={a,b,c},right[3]={b,c,a};
 for(int j=0;j<3;j++){
  V edge=sub(right[j],left[j]);
  S t=dot(sub(p,left[j]),edge)/lo(dot(edge,edge),S(1e-30));
  t=t<0?0:(t>1?1:t);
  V foot=add(left[j],mul(edge,t));S d=dot(sub(p,foot),sub(p,foot));
  if(d<dist){best=foot;dist=d;if(kind)*kind=j+1;}
 }
 return best;
}
extern "C" __global__ void wall_pairs(
 const S*x,const S*tri,const S*norm,const S*edge_norm,const S*vertex_norm,
 const int64_t*tri_ids,const int64_t*cache,S*signed_d,S*direction,int64_t*faces,S*weights,S*gradient,
 int count,int k){
 int q=blockIdx.x,lane=threadIdx.x;if(q>=count)return;
 V p=get(x,q);S best=S(INFINITY);int slot=2147483647;
 for(int j=lane;j<k;j+=128){
  int64_t f=cache[(int64_t)q*k+j];
  V foot=closest(p,get(tri,3*f),get(tri,3*f+1),get(tri,3*f+2));
  S d=dot(sub(p,foot),sub(p,foot));
  if(d<best||(d==best&&j<slot)){best=d;slot=j;}
 }
 __shared__ S distances[128];__shared__ int slots[128];
 distances[lane]=best;slots[lane]=slot;__syncthreads();
 for(int stride=64;stride>0;stride/=2){
  if(lane<stride){S d=distances[lane+stride];int j=slots[lane+stride];
   if(d<distances[lane]||(d==distances[lane]&&j<slots[lane])){distances[lane]=d;slots[lane]=j;}}
  __syncthreads();
 }
 if(lane)return;
 // Nonfinite trial queries must propagate rejection, never index outside cache.
 if(slots[0]==2147483647){
  S bad=S(__int_as_float(0x7fffffff));
  signed_d[q]=bad;faces[q]=cache[(int64_t)q*k];
  put(direction,q,{bad,bad,bad});put(weights,q,{bad,bad,bad});
  put(gradient,q,{bad,bad,bad});return;
 }
 int64_t f=cache[(int64_t)q*k+slots[0]];faces[q]=f;
 int kind;V a=get(tri,3*f),b=get(tri,3*f+1),c=get(tri,3*f+2),foot=closest(p,a,b,c,&kind);
 V ab=sub(b,a),ac=sub(c,a),ap=sub(foot,a);
 S aa=dot(ab,ab),bb=dot(ab,ac),cc=dot(ac,ac),ar=dot(ap,ab),cr=dot(ap,ac);
 S den=lo(aa*cc-bb*bb,S(1e-30));S u=(ar*cc-cr*bb)/den,v=(cr*aa-ar*bb)/den;
 S w[3]={(S(1)-u)-v,u,v};V normal=get(norm,f);
 for(int j=0;j<3;j++)if(w[j]<=S(1e-5))normal=get(edge_norm,3*f+j);
 int vertex=0;for(int j=1;j<3;j++)if(w[j]>w[vertex])vertex=j;
 if(w[vertex]>=S(1)-S(1e-5))normal=get(vertex_norm,tri_ids[3*f+vertex]);
 V delta=sub(p,foot);S projection=dot(delta,normal),distance=sqrt(dot(delta,delta));
 S sign=projection>=0?S(1):S(-1);
 signed_d[q]=distance>0?sign*distance:projection;
 V direction_v=distance>0?mul(delta,sign/lo(distance,S(1e-30))):normal;
 put(direction,q,direction_v);
 // Reference AD includes the selected closest-feature Jacobian at every
 // distance, including FP32 tangential foot roundoff. At exactly zero its
 // incoming direction is the feature normal. Damping keeps its original
 // unprojected normal, so retain separate outputs.
 V derivative=direction_v;
 {
  if(kind==0){
   S gu=-dot(ab,direction_v),gv=-dot(ac,direction_v);
   S gra=(gu/den)*cc-(gv/den)*bb;
   S grc=(gv/den)*aa-(gu/den)*bb;
   derivative=add(add(direction_v,mul(ab,gra)),mul(ac,grc));
  }else{
   V left=kind==1?a:(kind==2?b:c),right=kind==1?b:(kind==2?c:a);
   V edge=sub(right,left);S norm2=lo(dot(edge,edge),S(1e-30));
   S parameter=dot(sub(p,left),edge)/norm2;
   if(parameter>=0&&parameter<=1)derivative=sub(direction_v,mul(edge,dot(edge,direction_v)/norm2));
  }
 }
 put(gradient,q,derivative);
 weights[3*q]=w[0];weights[3*q+1]=w[1];weights[3*q+2]=w[2];
}

extern "C" __global__ void wall_distances(const S*x,const S*tri,S*distance,int queries,int faces){
 int64_t j=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
 if(j>=(int64_t)queries*faces)return;
 int q=j/faces,f=j%faces;
 V p=get(x,q),foot=closest(p,get(tri,3*f),get(tri,3*f+1),get(tri,3*f+2));
 V delta=sub(p,foot);distance[j]=sqrt(dot(delta,delta));
}
