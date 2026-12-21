// Frozen-boundary right-shell circulation. Both momentum laws and the volume,
// work and opening states are advanced by the same ESDIRK tableau.
namespace coupled_esdirk {
struct PressurePair {
    double scale_a, scale_v, out_v, determinant;
    __device__ __forceinline__ PressurePair(double time, double r, double ca, double cv,
                                             double inv_out_r)
        : scale_a(time/(r*ca)), scale_v(time/(r*cv)), out_v(time*inv_out_r/cv),
          determinant(1+scale_a+scale_v+out_v+scale_a*out_v) {}
    __device__ __forceinline__ double arterial(double a, double v) const {
        return ((1+scale_v+out_v)*a+scale_a*v)/determinant;
    }
    __device__ __forceinline__ double venous(double a, double v) const {
        return (scale_v*a+(1+scale_a)*v)/determinant;
    }
};

template<class Rhs>
struct ImplicitStage {
    const Rhs& rhs;
    double t;
    PressurePair systemic, pulmonary;
    double mass[2], linear[2];
    __device__ __forceinline__ ImplicitStage(double diagonal_dt, const Rhs& r)
        : rhs(r), t(diagonal_dt),
          systemic(t,r.p[4],r.p[2],r.p[6],1/r.p[5]),
          pulmonary(t,r.p[11],r.p[9],r.p[13],0) {
        for(int k=0;k<2;++k) {
            mass[k]=r.inertia[k]/t;
            linear[k]=mass[k]+r.resistance[k];
        }
        // P_pa = intercept + slope * Q_pv. Convert mmHg per (mL/s) to Pa per (m^3/s).
        linear[1] += t*(1+pulmonary.scale_v)/(r.p[9]*pulmonary.determinant)*133.322*1e6;
    }

    __device__ __forceinline__ double flow(int k, double predictor, double drop) const {
        const double forcing=mass[k]*(predictor*1e-6)+drop*133.322;
        const double c=linear[k];
        return (2*forcing/(c+sqrt(c*c+4*rhs.borda[k]*fabs(forcing))))*1e6;
    }

    __device__ __forceinline__ void solve(double* s) const {
        const double* p=rhs.p;
        const double av=rhs.q[0]*1e6, mv=rhs.q[1]*1e6, pv=rhs.q[2]*1e6;
        const double ra=rhs.ch[1], rv=rhs.ch[2];
        double a=(s[1]-p[3]+t*av)/p[2];
        double v=(s[2]-p[7]+t*ra/p[5])/p[6];
        const double sys_per=(systemic.arterial(a,v)-systemic.venous(a,v))/p[4];
        const double sys_ven=(systemic.venous(a,v)-ra)/p[5];

        a=(s[5]-p[10])/p[9];
        v=(s[6]-p[14]-t*pv)/p[13];
        s[9]=flow(0,s[9],ra-rv);
        s[10]=flow(1,s[10],rv-pulmonary.arterial(a,v));
        a+=t*s[10]/p[9];
        const double pul_per=(pulmonary.arterial(a,v)-pulmonary.venous(a,v))/p[11];
        // Reconstruct as increments to preserve volume conservation to roundoff.
        s[0]+=t*(mv-av);
        s[1]+=t*(av-sys_per);
        s[2]+=t*(sys_per-sys_ven);
        s[3]+=t*(sys_ven-s[9]);
        s[4]+=t*(s[9]-s[10]);
        s[5]+=t*(s[10]-pul_per);
        s[6]+=t*(pul_per-pv);
        s[7]+=t*(pv-mv);
        s[16]+=t*(av-s[10]);

        const double pressure_drop[2]={ra-rv,rv-(s[5]-p[10])/p[9]};
        for(int k=0;k<2;++k) {
            const int opening=13+k;
            const double* valve=p+20+5*k;
            const double dp=pressure_drop[k];
            const double source=dp>0 ? dp*valve[3] : 0.;
            const double decay=dp>0 ? source : -dp*valve[4];
            s[opening]=(s[opening]+t*source)/(1+t*decay);
            const double q=s[9+k]*1e-6;
            s[17+2*k]+=t*dp*133.322*q;
            s[18+2*k]+=t*(rhs.resistance[k]*q*q+rhs.borda[k]*fabs(q)*q*q);
        }
    }
};

template<int Stage, class Method, int N, class Rhs>
__device__ __forceinline__ void build(
    double h,const double* y,double* trial,double rates[Method::stages][N],
    const ImplicitStage<Rhs>& implicit) {
    for(int i=0;i<N;++i) {
        double update=0;
        #pragma unroll
        for(int j=0;j<Stage;++j) update+=Method::a(Stage,j)*rates[j][i];
        trial[i]=y[i]+h*update;
    }
    implicit.solve(trial);
    implicit.rhs(0.,trial,rates[Stage]);
    if constexpr(Stage+1<Method::stages) build<Stage+1,Method,N>(h,y,trial,rates,implicit);
}
} // namespace coupled_esdirk
