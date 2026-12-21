// Shared integration loop for exact-stage ESDIRK547 and optional switching.
namespace right_shell {
template<class Method,int N,class Rhs>
__device__ __forceinline__ double error_norm(
    double h,double rtol,double atol,const double* y,const double* trial,
    const double rates[Method::stages][N],const Rhs& rhs) {
    double squared=0;
    for(int i=0;i<N;++i) {
        double error=0;
        #pragma unroll
        for(int j=1;j<Method::stages;++j)
            error+=Method::e(j)*(rates[j][i]-rates[0][i]);
        double scale=atol*rhs.scale(i)+rtol*fmax(fabs(y[i]),fabs(trial[i]));
        double ratio=h*error/scale;
        squared+=ratio*ratio;
        if(!isfinite(trial[i])) squared=nan("");
    }
    return sqrt(squared/N);
}

// Rates share the same ODE and therefore the same accepted or FSAL endpoint
// derivative. Rejected attempts do not change that state or derivative.
template<int N,bool EnableSwitch,class Rhs>
__device__ void solve(const double* initial,double* out,double target,double max_dt,
                      double rtol,double atol,Rhs rhs,long long* stats) {
    constexpr int stage_count=7;
    static_assert(cardiac_rk::Tsit5::stages==stage_count && ESDIRK547::stages==stage_count);
    double y[N], trial[N], rates[stage_count][N];
    double linear[2],slope[2],t=0,dt=fmin(2e-6,max_dt),previous=1;
    int attempts=0,accepted=0,rejected=0,status=0,evaluations=0,implicit_accepted=0;
    int capped_steps=0, safe_steps=0;
    bool implicit=!EnableSwitch;
    for(int i=0;i<N;++i)y[i]=initial[i];
    if constexpr(EnableSwitch) {
        for(int k=0;k<2;++k) {
            linear[k]=rhs.resistance[k]/rhs.inertia[k];
            slope[k]=2e-6*rhs.borda[k]/rhs.inertia[k];
        }
    }
    if(target>0) {
        rhs(0.,y,rates[0]);
        ++evaluations;
        for(int i=0;i<N;++i)if(!isfinite(y[i])||!isfinite(rates[0][i]))status=3;
    }
    while(!status && t<target && attempts<16384) {
        double remaining=target-t, requested=fmin(dt,remaining);
        double speed=0;
        bool limited=false;
        double h=requested;
        // Negative-real stability radius of the Tsit5 tableau, with margin.
        constexpr double limit=0.8*3.5068469938049445;
        if constexpr(EnableSwitch) {
            speed=fmax(linear[0]+slope[0]*fabs(y[9]),linear[1]+slope[1]*fabs(y[10]));
            const double proposed_load=requested*speed;
            if(!implicit && capped_steps>=2 && proposed_load>limit) {
                implicit=true;
                previous=1;
                safe_steps=0;
            } else if(implicit && safe_steps>=2 && proposed_load<0.6*limit) {
                implicit=false;
                previous=1;
                capped_steps=0;
            }
            limited=!implicit && proposed_load>limit;
            if(limited) h=limit/speed;
        }
        if(!(h>0)||!(t+h>t)||!isfinite(h)){status=2;break;}
        ++attempts;
        double norm;
        if(implicit) {
            const coupled_esdirk::ImplicitStage<Rhs> stage_solver(h*ESDIRK547::gamma,rhs);
            coupled_esdirk::build<1,ESDIRK547,N>(h,y,trial,rates,stage_solver);
            norm=error_norm<ESDIRK547,N>(h,rtol,atol,y,trial,rates,rhs);
        } else {
            cardiac_rk::build_stages<1,cardiac_rk::Tsit5,N,double>(t,h,y,trial,rates,rhs);
            norm=error_norm<cardiac_rk::Tsit5,N>(h,rtol,atol,y,trial,rates,rhs);
        }
        evaluations+=stage_count-1;
        const bool finite=isfinite(norm);
        const bool keep=finite&&norm<1;
        double factor=.2;
        if(finite) {
            factor=.9*pow(1/norm,.7/5)*pow(previous,-.4/5);
            factor=fmin(keep?10:.9,fmax(keep?1:.2,factor));
        }
        dt=fmin(h*factor,max_dt);
        if(keep) {
            ++accepted;
            implicit_accepted += implicit;
            if constexpr(EnableSwitch) {
                if(implicit) {
                    safe_steps=(dt*speed<0.6*limit)?safe_steps+1:0;
                } else {
                    capped_steps=(limited&&norm<0.25)?capped_steps+1:0;
                }
            }
            t=h==remaining?target:t+h;
            rhs.accepted(t,trial);
            for(int i=0;i<N;++i){y[i]=trial[i];rates[0][i]=rates[stage_count-1][i];}
            double inv=1/norm;
            previous=isfinite(inv)&&inv!=0?inv:1;
        } else {
            ++rejected;
            capped_steps=safe_steps=0;
        }
    }
    if(!status && t<target)status=1;
    for(int i=0;i<N;++i)out[i]=status?nan(""):y[i];
    stats[0]=attempts;stats[1]=accepted;stats[2]=rejected;
    stats[3]=status;stats[4]=evaluations;stats[5]=implicit_accepted;
}
} // namespace right_shell
