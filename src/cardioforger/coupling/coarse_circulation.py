"""Native right/peripheral circulation with prescribed coarse left-heart flows.

Boundary q3=(aortic, mitral, pulmonary venous) is m3/s; the unchanged native
17-state vector uses ml and ml/s, chamber p4=(LV,RA,RV,LA) uses mmHg. Left
opening states remain stored but frozen and never drive these prescribed flows.
CUDA evolution uses adaptive Tsit5; NumPy independently evaluates the same ODEs.
"""

import numpy as np

_KERNEL = r"""
__device__ void right_rates_with_arterial_pressure(const double *s,const double *ch,
                            const double *p,const double *q,double sa,double *r) {
    const double sv=(s[2]-p[7])/p[6];
    const double pa=(s[5]-p[10])/p[9];
    const double sp=(sa-sv)/p[4],vs=(sv-ch[1])/p[5],pp=(pa-(s[6]-p[14])/p[13])/p[11];
    const double av=q[0]*1e6,mv=q[1]*1e6,pv=q[2]*1e6;
    r[0]=mv-av;r[1]=av-sp;r[2]=sp-vs;r[3]=vs-s[9];
    r[4]=s[9]-s[10];r[5]=s[10]-pp;r[6]=pp-pv;r[7]=pv-mv;
    r[8]=0.;r[11]=0.;r[12]=0.;r[15]=0.;
    const double dp[2]={ch[1]-ch[2],ch[2]-pa};
    for(int i=1;i<=2;++i){
        const double *v=p+15+5*i;
        const double z=s[12+i],flow=s[8+i];
        const double index=(v[0]-v[1])*z+v[1];
        const double area=v[2]*index/(1.-index);
        r[8+i]=0.;
        if(area>5e-3){
            const double inertia=6.28*p[0]/sqrt(area);
            const double borda=p[0]/(2.*area*area);
            r[8+i]=(dp[i-1]-(i==2?p[8]:0.)*flow-borda*flow*fabs(flow))/inertia;
        }
        r[12+i]=dp[i-1]>0. ? (1.-z)*v[3]*dp[i-1] : z*v[4]*dp[i-1];
    }
    r[16]=av-s[10];
}
__device__ void right_rates(const double *s,const double *ch,const double *p,
                           const double *q,double *r) {
    right_rates_with_arterial_pressure(s,ch,p,q,(s[1]-p[3])/p[2],r);
}
"""


def _cpu_rates(state, pressure, flow_si, parameters, arterial_pressure=None):
    """Independent NumPy oracle; no reuse of CUDA or native Torch rate code."""
    p = parameters
    lv, ra, rv, la = pressure
    del lv, la
    sa = (
        (state[1] - p["SysArtVolumeUnstr"]) / p["SysArtCompli"]
        if arterial_pressure is None
        else arterial_pressure
    )
    sv = (state[2] - p["SysVenVolumeUnstr"]) / p["SysVenCompli"]
    pa = (state[5] - p["PulArtVolumeUnstr"]) / p["PulArtCompli"]
    pv = (state[6] - p["PulVenVolumeUnstr"]) / p["PulVenCompli"]
    sys_per = (sa - sv) / p["SysPerResist"]
    sys_ven = (sv - ra) / p["SysVenResist"]
    pul_per = (pa - pv) / p["PulPerResist"]
    av, mv, pul_ven = flow_si * 1e6
    rate = np.zeros(17, dtype=np.float64)
    rate[:8] = (
        mv - av,
        av - sys_per,
        sys_per - sys_ven,
        sys_ven - state[9],
        state[9] - state[10],
        state[10] - pul_per,
        pul_per - pul_ven,
        pul_ven - mv,
    )
    for i, name, dp, resistance in (
        (1, "Rav", ra - rv, 0),
        (2, "PulArt", rv - pa, p["PulArtResist"]),
    ):
        z, q = state[12 + i], state[8 + i]
        index = p[name + "ValveMin"] + (p[name + "ValveMax"] - p[name + "ValveMin"]) * z
        area = p[name + "ValveAreaRef"] * index / (1 - index)
        if area > 5e-3:
            inertia = 6.28 * p["BloodDensity"] / np.sqrt(area)
            borda = p["BloodDensity"] / (2 * area * area)
            rate[8 + i] = (dp - resistance * q - borda * q * abs(q)) / inertia
        rate[12 + i] = (
            (1 - z) * p[name + "ValveRateOpening"] * dp
            if dp > 0
            else z * p[name + "ValveRateClosing"] * dp
        )
    rate[16] = av - state[10]
    return rate


def advance_prescribed_left(circulation, state, dt_s, p4, q3, *, arterial_pressure=None):
    """Adaptive Tsit5 with prescribed left flows and immutable accepted state."""
    circulation._check(state, 17, "state")
    circulation._check(p4, 4, "p4")
    circulation._check(q3, 3, "q3")
    from .adaptive_circulation import advance

    return advance(
        circulation,
        state,
        p4,
        dt_s,
        prescribed=q3,
        law="prescribed",
        arterial_pressure=arterial_pressure,
    )[0]
