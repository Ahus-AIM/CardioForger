/* Independent scalar reference harness, GPL-3.0.
 * Method bodies: KIT-IBT/CardioMechanics CBTensionModelLand17.cpp,
 * commit e8858d781ce12af1fca093a81a0a06522ad738bd.
 * Original project: Institute of Biomedical Engineering, KIT, https://www.ibt.kit.edu
 * https://github.com/KIT-IBT/CardioMechanics
 */
#include <algorithm>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <string>
using TFloat=double;
struct V { double x; double operator*(V other) {return x*other.x;} };
namespace math_pack { template<class T> struct Matrix3 {double lambda; V GetCol(int) const {return {lambda};}}; }
class CBTensionModelLand17 { public:
struct State { double t=0,delta_t=0,XS=0,XW=0,TRPN=0,TmBlocked=1,ZetaS=0,ZetaW=0,Cd=0,lambda=1,dlambdadt=0,Ta=0,Tension=0; } S_,S_prev_,S_curr_;
double Tmax_=1000,cai=0,cw_,cs_,kwu_,ksu_,A_,ktm_block_;
std::string calciumTransientType_="Elphy",rateDependancy_="ON";
void SaveStateVariablesAsNeeded(double) {S_=S_prev_;}
double Cai(std::string,double){return cai;}
double TRPNn_=2.0;
double TRPNk_=0.1;
double Ca50_=0.805;
double ku_=1.0;
double nTM_=5.0;
double TRPN50_=0.35;
double kuw_=0.182;
double kws_=0.012;
double rs_=0.25;
double rw_=0.5;
double gammas_=0.0085;
double gammaw_=0.615;
double phi_=2.23;
double Aeff_=25.0;
double beta0_=2.3;
double beta1_=-2.4;
double Tref_=120.0;
double a_=2.1;
double k_=7.0;
double eta_l_=200.0;
double eta_s_=20.0;
double xi_=1.0;
TFloat dXSdt(TFloat xb_ws, TFloat xb_su, TFloat xb_su_gamma);
TFloat dXWdt(TFloat xb_uw, TFloat xb_wu, TFloat xb_ws, TFloat xb_wu_gamma);
TFloat dTRPNdt(TFloat TRPNk, TFloat Cai, TFloat Ca50, TFloat TRPNn, TFloat TRPN);
TFloat dTmBlockeddt(TFloat ktm_block, TFloat TRPN_NP, TFloat XU, TFloat ku, TFloat TRPN,
                                          TFloat nTM, TFloat TmBlocked);
TFloat dZetaSdt(TFloat A, TFloat dlambdadt, TFloat cs, TFloat ZetaS);
TFloat dZetaWdt(TFloat A, TFloat dlambdadt, TFloat cw, TFloat ZetaW);
TFloat dC_ddt(TFloat k, TFloat eta, TFloat C_s);
TFloat Overlap(TFloat lambda);
double CalcActiveTension(const math_pack::Matrix3<double> &deformation, const double time);
};
TFloat CBTensionModelLand17::dXSdt(TFloat xb_ws, TFloat xb_su, TFloat xb_su_gamma) {
    return xb_ws - xb_su - xb_su_gamma;
}
TFloat CBTensionModelLand17::dXWdt(TFloat xb_uw, TFloat xb_wu, TFloat xb_ws, TFloat xb_wu_gamma) {
    return xb_uw - xb_wu - xb_ws - xb_wu_gamma;
}
TFloat CBTensionModelLand17::dTRPNdt(TFloat TRPNk, TFloat Cai, TFloat Ca50, TFloat TRPNn, TFloat TRPN) {
    return TRPNk * (pow((Cai/Ca50), TRPNn) * (1.0 - TRPN) - TRPN);
}
TFloat CBTensionModelLand17::dTmBlockeddt(TFloat ktm_block, TFloat TRPN_NP, TFloat XU, TFloat ku, TFloat TRPN,
                                          TFloat nTM, TFloat TmBlocked) {
    return ktm_block * TRPN_NP * XU - ku * pow(TRPN, nTM/2.0) * TmBlocked;
}
TFloat CBTensionModelLand17::dZetaSdt(TFloat A, TFloat dlambdadt, TFloat cs, TFloat ZetaS) {
    return A * dlambdadt - cs * ZetaS;
}
TFloat CBTensionModelLand17::dZetaWdt(TFloat A, TFloat dlambdadt, TFloat cw, TFloat ZetaW) {
    return A * dlambdadt - cw * ZetaW;
}
TFloat CBTensionModelLand17::dC_ddt(TFloat k, TFloat eta, TFloat C_s) {
    return k * C_s / eta;
}
TFloat CBTensionModelLand17::Overlap(TFloat lambda) {
    return 1.0 + beta0_ * (lambda + std::min(0.87, lambda) - 1.87);
}
double CBTensionModelLand17::CalcActiveTension(const math_pack::Matrix3<double> &deformation, const double time) {
    SaveStateVariablesAsNeeded(time);
    S_.t = time; // in s
    S_.delta_t = (S_.t - S_prev_.t) * 1000.0; // in s -> ms

    // compute / integrate variables
    // update extention ratio (lambda) and exention rate (dlambdadt)
    S_.lambda = sqrt(deformation.GetCol(0)*deformation.GetCol(0)); // in m/m
    if ((S_.delta_t == 0.0) || (rateDependancy_ == "OFF")) { // Avoid division by 0 in the first time-step
        S_.dlambdadt = 0.0;
    } else {
        S_.dlambdadt = ((S_.lambda - S_prev_.lambda) / S_.delta_t); // 1/ms
    }

    // XB model
    TFloat lambda_m = std::min(1.2, S_.lambda);
    TFloat h = std::max(0.0, Overlap(lambda_m));

    // unattached available xb = all - tm blocked - already prepowerstroke - already post-poststroke - no overlap
    TFloat XU = (1.0 - S_prev_.TmBlocked) - S_prev_.XW - S_prev_.XS;
    TFloat xb_ws = kws_ * S_prev_.XW;
    TFloat xb_uw = kuw_ * XU;
    TFloat xb_wu = kwu_ * S_prev_.XW;
    TFloat xb_su = ksu_ * S_prev_.XS;

    TFloat zs_pos = (S_prev_.ZetaS > 0.0) * S_prev_.ZetaS;
    TFloat zs_neg = (S_prev_.ZetaS < -1.0) * (-S_prev_.ZetaS-1.0);
    TFloat zs = std::max(zs_pos, zs_neg);
    TFloat gamma_rate = gammas_ * zs;
    TFloat xb_su_gamma = gamma_rate * S_prev_.XS;
    S_.XS = S_prev_.XS + S_.delta_t * dXSdt(xb_ws, xb_su, xb_su_gamma);

    TFloat gr_w = ((S_prev_.ZetaW < 0.0) ? -S_prev_.ZetaW : S_prev_.ZetaW); // use absolute value of ZetaW
    TFloat gamma_rate_w = gammaw_ * gr_w; // weak xbs don't like being strained
    TFloat xb_wu_gamma = gamma_rate_w * S_prev_.XW;
    S_.XW = S_prev_.XW + S_.delta_t * dXWdt(xb_uw, xb_wu, xb_ws, xb_wu_gamma);

    TFloat Ca50 = Ca50_ + beta1_ * (lambda_m - 1.0);
    S_.TRPN = S_prev_.TRPN + S_.delta_t * dTRPNdt(TRPNk_, Cai(calciumTransientType_, S_.t), Ca50, TRPNn_, S_prev_.TRPN);

    TFloat TRPN_NP = pow(S_.TRPN, (-nTM_/2.0));
    TFloat TRPN_NP_ = std::min(100.0, TRPN_NP);
    S_.TmBlocked = S_prev_.TmBlocked + S_.delta_t * dTmBlockeddt(ktm_block_, TRPN_NP_, XU, ku_, S_.TRPN, nTM_,
                                                                 S_prev_.TmBlocked);

    // velocity dependance - assumes distortion resets on W->S
    S_.ZetaS = S_prev_.ZetaS + S_.delta_t * dZetaSdt(A_, S_.dlambdadt, cs_, S_prev_.ZetaS);
    S_.ZetaW = S_prev_.ZetaW + S_.delta_t * dZetaWdt(A_, S_.dlambdadt, cw_, S_prev_.ZetaW);

    // ActiveTension in kPa
    // Tmax_ = 1000 should be used to do kPa -> Pa
    // don't allow negative values
    S_.Ta = std::max(0.0, h * (Tref_ / rs_) * ((S_.ZetaS + 1.0) * S_.XS + S_.ZetaW * S_.XW));

    // Minimal implementation of the passive cell model
    // Similar to a standard linear solid model. It is used for the viscoelastic response.
    TFloat C_s = (S_.lambda - 1.0) - S_prev_.Cd;
    TFloat eta = (C_s > 0.0) ? eta_l_ : eta_s_;
    S_.Cd = S_prev_.Cd + S_.delta_t * dC_ddt(k_, eta, C_s);
    TFloat F_d = a_ * k_ * C_s;

    // Total Tension
    // the sum should be non-negative as well
    S_.Tension = std::max(0.0, S_.Ta + F_d);

    S_curr_ = S_;

    return Tmax_ * S_.Tension;

    //  return Tmax_ * (S_.Tension + CalcActiveStiffness() * (S_.lambda - S_prev_.lambda));
}
int main(){std::cout<<std::setprecision(17);
{CBTensionModelLand17 model;
model.Ca50_=0.805;
model.beta0_=0.7;
model.beta1_=-1.2;
model.Tref_=440;
model.kws_ = model.xi_ * model.kws_;
model.cw_ = model.phi_ * model.kuw_ * ((1.0 - model.rs_) * (1.0 - model.rw_)) / ((1.0 - model.rs_) * model.rw_);
model.cs_ = model.phi_ * model.kws_ * ((1.0 - model.rs_) * model.rw_) / model.rs_;
model.kwu_ = model.kuw_ * (1.0 / model.rw_ - 1.0) - model.kws_;
model.ksu_ = (model.kws_ * model.rw_ * (1.0 / model.rs_ - 1.0));
model.A_ = model.Aeff_ * model.rs_ / ((1.0 - model.rs_) * model.rw_ + model.rs_);
double XSSS_ = model.rs_ * 0.5;
double XWSS_ = (1.0 - model.rs_) * model.rw_ * 0.5;
model.ktm_block_ = model.ku_ * pow(model.TRPN50_, model.nTM_) * 0.5 / (0.5 - XSSS_ - XWSS_);
for(int step=1;step<=60;++step){
double stretch=1.0+0.055*std::sin(step*.15+(30-30)*.7);
double calcium_mm=.0001+.0005*std::pow(std::sin(step*.03),2);
model.cai=calcium_mm*1000;
model.CalcActiveTension(math_pack::Matrix3<double>{stretch},step*.0005);
model.S_prev_=model.S_curr_;
if(step==1||step==4||step==20||step==60){auto s=model.S_curr_;std::cout<<30<<" "<<step;
for(double v:{s.XS,s.XW,s.TRPN,s.TmBlocked,s.ZetaS,s.ZetaW,s.Cd,s.lambda,s.Ta,s.Tension})std::cout<<" "<<v;
std::cout<<"\n";}
}}
{CBTensionModelLand17 model;
model.Ca50_=0.805;
model.beta0_=0.7;
model.beta1_=-1.2;
model.Tref_=400;
model.kws_ = model.xi_ * model.kws_;
model.cw_ = model.phi_ * model.kuw_ * ((1.0 - model.rs_) * (1.0 - model.rw_)) / ((1.0 - model.rs_) * model.rw_);
model.cs_ = model.phi_ * model.kws_ * ((1.0 - model.rs_) * model.rw_) / model.rs_;
model.kwu_ = model.kuw_ * (1.0 / model.rw_ - 1.0) - model.kws_;
model.ksu_ = (model.kws_ * model.rw_ * (1.0 / model.rs_ - 1.0));
model.A_ = model.Aeff_ * model.rs_ / ((1.0 - model.rs_) * model.rw_ + model.rs_);
double XSSS_ = model.rs_ * 0.5;
double XWSS_ = (1.0 - model.rs_) * model.rw_ * 0.5;
model.ktm_block_ = model.ku_ * pow(model.TRPN50_, model.nTM_) * 0.5 / (0.5 - XSSS_ - XWSS_);
for(int step=1;step<=60;++step){
double stretch=1.0+0.055*std::sin(step*.15+(31-30)*.7);
double calcium_mm=.0001+.0005*std::pow(std::sin(step*.03),2);
model.cai=calcium_mm*1000;
model.CalcActiveTension(math_pack::Matrix3<double>{stretch},step*.0005);
model.S_prev_=model.S_curr_;
if(step==1||step==4||step==20||step==60){auto s=model.S_curr_;std::cout<<31<<" "<<step;
for(double v:{s.XS,s.XW,s.TRPN,s.TmBlocked,s.ZetaS,s.ZetaW,s.Cd,s.lambda,s.Ta,s.Tension})std::cout<<" "<<v;
std::cout<<"\n";}
}}
{CBTensionModelLand17 model;
model.Ca50_=0.86;
model.beta0_=0.7;
model.beta1_=-1.2;
model.Tref_=160;
model.xi_=2.0;
model.kws_ = model.xi_ * model.kws_;
model.cw_ = model.phi_ * model.kuw_ * ((1.0 - model.rs_) * (1.0 - model.rw_)) / ((1.0 - model.rs_) * model.rw_);
model.cs_ = model.phi_ * model.kws_ * ((1.0 - model.rs_) * model.rw_) / model.rs_;
model.kwu_ = model.kuw_ * (1.0 / model.rw_ - 1.0) - model.kws_;
model.ksu_ = (model.kws_ * model.rw_ * (1.0 / model.rs_ - 1.0));
model.A_ = model.Aeff_ * model.rs_ / ((1.0 - model.rs_) * model.rw_ + model.rs_);
double XSSS_ = model.rs_ * 0.5;
double XWSS_ = (1.0 - model.rs_) * model.rw_ * 0.5;
model.ktm_block_ = model.ku_ * pow(model.TRPN50_, model.nTM_) * 0.5 / (0.5 - XSSS_ - XWSS_);
for(int step=1;step<=60;++step){
double stretch=1.0+0.055*std::sin(step*.15+(32-30)*.7);
double calcium_mm=.0001+.0005*std::pow(std::sin(step*.03),2);
model.cai=calcium_mm*1000;
model.CalcActiveTension(math_pack::Matrix3<double>{stretch},step*.0005);
model.S_prev_=model.S_curr_;
if(step==1||step==4||step==20||step==60){auto s=model.S_curr_;std::cout<<32<<" "<<step;
for(double v:{s.XS,s.XW,s.TRPN,s.TmBlocked,s.ZetaS,s.ZetaW,s.Cd,s.lambda,s.Ta,s.Tension})std::cout<<" "<<v;
std::cout<<"\n";}
}}
{CBTensionModelLand17 model;
model.Ca50_=0.86;
model.beta0_=0.7;
model.beta1_=-1.2;
model.Tref_=220;
model.xi_=2.0;
model.kws_ = model.xi_ * model.kws_;
model.cw_ = model.phi_ * model.kuw_ * ((1.0 - model.rs_) * (1.0 - model.rw_)) / ((1.0 - model.rs_) * model.rw_);
model.cs_ = model.phi_ * model.kws_ * ((1.0 - model.rs_) * model.rw_) / model.rs_;
model.kwu_ = model.kuw_ * (1.0 / model.rw_ - 1.0) - model.kws_;
model.ksu_ = (model.kws_ * model.rw_ * (1.0 / model.rs_ - 1.0));
model.A_ = model.Aeff_ * model.rs_ / ((1.0 - model.rs_) * model.rw_ + model.rs_);
double XSSS_ = model.rs_ * 0.5;
double XWSS_ = (1.0 - model.rs_) * model.rw_ * 0.5;
model.ktm_block_ = model.ku_ * pow(model.TRPN50_, model.nTM_) * 0.5 / (0.5 - XSSS_ - XWSS_);
for(int step=1;step<=60;++step){
double stretch=1.0+0.055*std::sin(step*.15+(33-30)*.7);
double calcium_mm=.0001+.0005*std::pow(std::sin(step*.03),2);
model.cai=calcium_mm*1000;
model.CalcActiveTension(math_pack::Matrix3<double>{stretch},step*.0005);
model.S_prev_=model.S_curr_;
if(step==1||step==4||step==20||step==60){auto s=model.S_curr_;std::cout<<33<<" "<<step;
for(double v:{s.XS,s.XW,s.TRPN,s.TmBlocked,s.ZetaS,s.ZetaW,s.Cd,s.lambda,s.Ta,s.Tension})std::cout<<" "<<v;
std::cout<<"\n";}
}}
}
