// Adaptive RK formulas adapted from Diffrax 0.7.2, Apache-2.0.
// See core/licenses/diffrax-Apache-2.0.txt. Forward CUDA solves only.
#pragma once
namespace cardiac_rk {
template<class R,class S> __device__ auto accepted_hook(R& rhs,double t,const S* y,int)
 ->decltype(rhs.accepted(t,y),void()){rhs.accepted(t,y);}
template<class R,class S> __device__ void accepted_hook(R&,double,const S*,long){}
struct Tsit5 {
 static constexpr int stages=7,order=5;
 __device__ static double a(int i,int j) {
  const double v[7][7]={
   {0},{.161},{-.008480655492356989,.335480655492357},
   {2.8971530571054935,-6.359448489975075,4.3622954328695815},
   {5.325864828439257,-11.748883564062828,7.4955393428898365,-.09249506636175525},
   {5.86145544294642,-12.92096931784711,8.159367898576159,-.07158497328140099,-.028269050394068383},
   {.09646076681806523,.01,.4798896504144996,1.379008574103742,-3.290069515436081,2.324710524099774}};
  return v[i][j];
 }
 __device__ static double b(int j){return a(6,j);}
 __device__ static double e(int j){const double v[7]={.0017800110522257773,.0008164344596567463,-.007880878010261994,.1447110071732629,-.5823571654525552,.45808210592918686,-.015151515151515152};return v[j];}
 __device__ static double c(int i){const double v[7]={0,.161,.327,.9,.9800255409045097,1,1};return v[i];}
};
template<class Method,int N,class S> __device__ void interpolate(
 double theta,double h,const S* y,const S* next,const S k[Method::stages][N],S* out) {
  double t=theta,b[7];
  b[0]=-1.0530884977290216*t*(t-1.3299890189751412)*(t*t-1.4364028541716351*t+.7139816917074209);
  b[1]=.1017*t*t*(t*t-2.1966568338249754*t+1.2949852507374631);
  b[2]=2.490627285651252793*t*t*(t*t-2.38535645472061657*t+1.57803468208092486);
  b[3]=-16.54810288924490272*(t-1.21712927295533244)*(t-.61620406037800089)*t*t;
  b[4]=47.37952196281928122*(t-1.203071208372362603)*(t-.658047292653547382)*t*t;
  b[5]=-34.87065786149660974*(t-1.2)*(t-.666666666666666667)*t*t;
  b[6]=2.5*(t-1)*(t-.6)*t*t;
  for(int i=0;i<N;i++){double v=0;for(int j=0;j<7;j++)v+=b[j]*h*k[j][i];out[i]=S((double)y[i]+v);}
}
// Circulation's small fixed state benefits from a compile-time stage index.
template<int Stage, class Method, int N, class S, class Rhs>
__device__ __forceinline__ void build_stages(
 double t,double h,const S* y,S* trial,S k[Method::stages][N],Rhs& rhs) {
 for(int i=0;i<N;i++) {
  S v=0;
  #pragma unroll
  for(int j=0;j<Stage;j++)v+=S(Method::a(Stage,j))*k[j][i];
  trial[i]=y[i]+S(h)*v;
 }
 rhs(t+h*Method::c(Stage),trial,k[Stage]);
 if constexpr(Stage+1<Method::stages)
  build_stages<Stage+1,Method,N,S>(t,h,y,trial,k,rhs);
}

// rhs supplies operator()(time,state,rate) and scale(component). Rejected
// attempts preserve state, derivative and PID history. No forced acceptance.
template<class Method,int N,class S,bool StaticStages=false,class Rhs> __device__ int solve(
 const S* initial,S* out,S* half,double target,double initial_dt,double max_dt,
 double rtol,double atol,bool displacement,Rhs rhs,long long* stats=nullptr,
 int budget=16384,bool clip_end=false) {
 S y[N],next[N],trial[N],k[Method::stages][N];
 for(int i=0;i<N;i++){y[i]=initial[i];out[i]=initial[i];if(half)half[i]=initial[i];}
 if(target==0){if(stats)for(int i=0;i<6;i++)stats[i]=0;return 0;}
 double t=0,dt=fmin(initial_dt,max_dt),prev=1,prevprev=1;
 int attempts=0,accepted=0,rejected=0,status=0;long long evaluations=1;
 rhs(t,y,k[0]);
 for(int i=0;i<N;i++)if(!isfinite(y[i])||!isfinite(k[0][i]))status=3;
 while(status==0&&t<target&&attempts<budget) {
  double h=fmin(dt,max_dt);if(clip_end)h=fmin(h,target-t);
  if(!(h>0)||!(t+h>t)||!isfinite(h)){status=2;break;}
  ++attempts;
  if constexpr(StaticStages) {
   build_stages<1,Method,N,S>(t,h,y,trial,k,rhs);
   evaluations+=Method::stages-1;
  } else {
   for(int stage=1;stage<Method::stages;stage++) {
    for(int i=0;i<N;i++) {
     S v=0;for(int j=0;j<stage;j++)v+=S(Method::a(stage,j))*k[j][i];
     trial[i]=y[i]+S(h)*v;
    }
    rhs(t+h*Method::c(stage),trial,k[stage]);++evaluations;
   }
  }
  // FSAL last-stage position is the advancing formula for both pairs.
  for(int i=0;i<N;i++)next[i]=trial[i];
  double squared=0;bool finite=true;
  for(int i=0;i<N;i++) {
   double error=0;for(int j=0;j<Method::stages;j++)error+=Method::e(j)*k[j][i];
   double base=displacement?(double)initial[i]:0;
   double scale=atol*rhs.scale(i)+rtol*fmax(fabs((double)y[i]-base),fabs((double)next[i]-base));
   double ratio=h*error/scale;squared+=ratio*ratio;
   finite=finite&&isfinite(next[i])&&isfinite(k[Method::stages-1][i])&&isfinite(ratio);
  }
  double norm=sqrt(squared/N);finite=finite&&isfinite(norm);
  bool keep=finite&&norm<1;
  double inv=finite?1/norm:0,factor=.2;
  if(finite) {
   factor=.9*pow(inv,.7/Method::order)*pow(prev,-.4/Method::order);
   factor=fmin(keep?10:.9,fmax(keep?1:.2,factor));
  }
  if(keep) {
   ++accepted;
   accepted_hook(rhs,t+h,next,0);
   if(half&&t<=target*.5&&t+h>=target*.5)
    interpolate<Method,N,S>((target*.5-t)/h,h,y,next,k,half);
   if(t+h>=target)interpolate<Method,N,S>((target-t)/h,h,y,next,k,out);
   for(int i=0;i<N;i++){y[i]=next[i];k[0][i]=k[Method::stages-1][i];}
   t+=h;prevprev=prev;prev=isfinite(inv)&&inv!=0?inv:1;
  } else ++rejected;
  dt=h*factor;
 }
 if(status==0&&t<target)status=1;
 for(int i=0;i<N;i++)if(status==0&&!isfinite(out[i]))status=4;
 if(status)for(int i=0;i<N;i++){out[i]=S(nan(""));if(half)half[i]=S(nan(""));}
 if(stats){stats[0]=attempts;stats[1]=accepted;stats[2]=rejected;stats[3]=status;stats[4]=evaluations;stats[5]=0;}
 return status;
}
} // namespace cardiac_rk
