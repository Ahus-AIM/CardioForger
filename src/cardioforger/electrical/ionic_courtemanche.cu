// SPDX-License-Identifier: GPL-3.0-only
// Generated from KIT-IBT/CardioMechanics e8858d781ce12af1fca093a81a0a06522ad738bd: CourtemancheEtAl.cpp
// Scalar equations retained; one CUDA thread per cell, SoA state.
#define TRPN
#define ISAC
#define HF
#define HFM
#define DUTTA
#define PASSINI
extern "C" __global__ void ionic(int cell_count,double* state,const double* parameters,
const double* tables,int ntable,const double* voltage,const double* stimulation,
const double* stretches,double dt,double* out){
int cell_index=blockDim.x*blockIdx.x+threadIdx.x;if(cell_index>=cell_count)return;
const int DivisionTab=10,RangeTabhalf=200;
double tinc=dt,V=voltage[cell_index],i_external=stimulation[cell_index],stretch=stretches[cell_index];
double Na_i=state[0*cell_count+cell_index];
double K_i=state[1*cell_count+cell_index];
double m=state[2*cell_count+cell_index];
double oa=state[3*cell_count+cell_index];
double ua=state[4*cell_count+cell_index];
double d=state[5*cell_count+cell_index];
double f_Ca=state[6*cell_count+cell_index];
double Ca_i=state[7*cell_count+cell_index];
double Ca_up=state[8*cell_count+cell_index];
double Ca_rel=state[9*cell_count+cell_index];
double h=state[10*cell_count+cell_index];
double j=state[11*cell_count+cell_index];
double oi=state[12*cell_count+cell_index];
double ui=state[13*cell_count+cell_index];
double Xr=state[14*cell_count+cell_index];
double Xs=state[15*cell_count+cell_index];
double f=state[16*cell_count+cell_index];
double u=state[17*cell_count+cell_index];
double v=state[18*cell_count+cell_index];
double w=state[19*cell_count+cell_index];
double Ca_TRPN=state[20*cell_count+cell_index];
double I_SAC=0;

  tinc *= 1000.0;
  const  double V_int = V*1000.0;
  const int Vi             = (int)(DivisionTab*(RangeTabhalf+V_int)+.5);
 if(Vi<0 || Vi>=ntable){out[cell_index]=(0.0/0.0);return;}
  const double dNa_i       = 1.0/Na_i;
  const double VmE_Na      = V_int-((parameters[35])*log((parameters[33])*dNa_i));
  const double VmE_K       = V_int-((parameters[35])*log((parameters[31])/K_i));
  const double VmE_Ca      = V_int-((parameters[34])*log((parameters[1])/(double)Ca_i));
  const double m_m         = tables[24*ntable+Vi];
  m = m_m + (m - m_m) * tables[11*ntable+Vi];
  m=fmin(1.,fmax(0.,m));
  const double m_h = tables[22*ntable+Vi];
  h = m_h + (h - m_h) * tables[9*ntable+Vi];
  const double m_j = tables[23*ntable+Vi];
  j = m_j + (j - m_j) * tables[10*ntable+Vi];
  const double m_oa = tables[25*ntable+Vi];
  oa = m_oa + (oa - m_oa) * tables[12*ntable+Vi];
  const double m_oi = tables[26*ntable+Vi];
  oi = m_oi + (oi - m_oi) * tables[13*ntable+Vi];
  const double m_ua = tables[27*ntable+Vi];
  ua = m_ua + (ua - m_ua) * tables[14*ntable+Vi];
  const double m_ui = tables[28*ntable+Vi];
  ui = m_ui + (ui - m_ui) * tables[15*ntable+Vi];
  const double m_Xr = tables[18*ntable+Vi];
  Xr = m_Xr + (Xr - m_Xr) * tables[5*ntable+Vi];
  const double m_Xs = tables[19*ntable+Vi];
  Xs = m_Xs + (Xs - m_Xs) * tables[6*ntable+Vi];
  const double m_d = tables[20*ntable+Vi];
  d = m_d + (d - m_d) * tables[7*ntable+Vi];
  const double m_f = tables[21*ntable+Vi];
  f     = m_f + (f - m_f) * tables[8*ntable+Vi];
  f_Ca += (1.0/(1.0+Ca_i*2857.1429)-f_Ca)*0.5*tinc;
  const double m_w = tables[29*ntable+Vi];
  w = m_w + (w - m_w) * tables[16*ntable+Vi];

  const double I_Na  = (parameters[48])*m*m*m*h*j*VmE_Na;
  const double I_to  = (parameters[51])*oa*oa*oa*oi*VmE_K;
  const double I_Kur = tables[17*ntable+Vi]*ua*ua*ua*ui*VmE_K;

  const double I_Kr = tables[1*ntable+Vi]*Xr*VmE_K;
  const double I_Ks  = (parameters[47])*Xs*Xs*VmE_K;
  const double I_CaL = (parameters[46])*d*f*f_Ca*(V_int-(parameters[4]));

  const double I_K1 = tables[0*ntable+Vi]*VmE_K;
  const double I_bNa    = (parameters[50])*VmE_Na;
  const double I_bCa    = (parameters[49])*VmE_Ca;
  const double temp     = (parameters[53])*dNa_i;
  const double I_NaK    = tables[3*ntable+Vi]/(1.0+temp*sqrt(temp));
  const double I_pCa    = (parameters[8])*Ca_i/(Ca_i+(parameters[54]));
  const double I_NaCa   = tables[2*ntable+Vi]*((Na_i*Na_i*Na_i*(parameters[1]))-tables[4*ntable+Vi]*Ca_i);
  const double I_rel    = (parameters[55])*u*u*v*w*(Ca_rel-Ca_i);
  const double I_up     = (parameters[9])*Ca_i/(Ca_i+(parameters[56]));
  const double I_upleak = (parameters[63])*Ca_up;
  const double I_tr     = (Ca_up-Ca_rel)*(parameters[45]);

  /// stretch activated channel
#ifdef ISAC
  I_SAC = parameters[6] * (V_int - parameters[5]) / (1. + parameters[32] * exp(-parameters[41] * (stretch - 1.)));
  I_SAC *= parameters[7];
#endif  // ifdef ISAC

#ifdef TRPN
  double Ca_T50    = parameters[0]+parameters[42]*(fmin(1.2, stretch)-1.);
  double dCaTRPN   = parameters[52]*(pow(1000*Ca_i/Ca_T50, parameters[64])*(1.-Ca_TRPN)-Ca_TRPN);// needs muM with Land parameters
  Ca_TRPN += tinc*dCaTRPN;
#endif // ifdef TRPN

  Ca_up  += tinc*(I_up-I_tr*(parameters[39])-I_upleak);
  Ca_rel += tinc*((I_tr-I_rel)/(1.0+(parameters[44])/(Ca_rel*Ca_rel+Ca_rel*(parameters[61])+(parameters[58]))));

  Na_i   += tinc*(-3.0*I_NaK-3.0*I_NaCa-I_bNa-I_Na)*(parameters[3]);
  K_i    += tinc*(2.0*I_NaK-I_K1-I_to-I_Kur-I_Kr-I_Ks)*(parameters[3]);

  double B1 = ((2.0*I_NaCa-I_pCa-I_CaL-I_bCa)*.5*(parameters[3]))+
    ((I_upleak-I_up)*(parameters[40])+I_rel*(parameters[38]));

#ifdef TRPN
  B1 -= parameters[36]*dCaTRPN;
#endif // ifdef TRPN

#ifdef TRPN
  const double B2 =  1.0+((parameters[43])/((Ca_i*Ca_i)+(Ca_i*(parameters[60]))+(parameters[57])));
#else // ifdef TRPN
  const double B2 =  1.0+((parameters[65])/((Ca_i*Ca_i)+(Ca_i*(parameters[62]))+(parameters[59])))+
    ((parameters[43])/((Ca_i*Ca_i)+(Ca_i*(parameters[60]))+(parameters[57])));
#endif // ifdef TRPN
  const double dCa_i = B1 / B2;
  Ca_i += tinc * dCa_i;

  const double Fn  = exp(-((parameters[37])*I_rel-(0.5*I_CaL-0.2*I_NaCa)*(parameters[2]))*731.5289); // to reproduce Fig. 15 in the original publication, the first part of this equation needs to be divided by 100. Reason: unknown
  const double m_u = 1.0/(1.0+Fn*parameters[66]);
  u += (m_u-u)*0.125*tinc;
  const double m_v = 1.0-1.0/(1.0+Fn*parameters[67]);
  const double t_v = 1.91+2.09*m_u;
  v += (m_v-v)*tinc/t_v;
#ifdef ISAC
  double I_tot = I_Na+I_CaL+I_pCa+I_K1+I_to+I_Kur+I_Kr+I_Ks+I_bNa+I_bCa+I_NaK+I_NaCa+I_SAC-i_external;
#else // ifdef ISAC
  double I_tot = I_Na+I_CaL+I_pCa+I_K1+I_to+I_Kur+I_Kr+I_Ks+I_bNa+I_bCa+I_NaK+I_NaCa-i_external;
#endif // ifdef ISAC
  out[cell_index]=V+(-.001*I_tot*tinc);
state[0*cell_count+cell_index]=Na_i;
state[1*cell_count+cell_index]=K_i;
state[2*cell_count+cell_index]=m;
state[3*cell_count+cell_index]=oa;
state[4*cell_count+cell_index]=ua;
state[5*cell_count+cell_index]=d;
state[6*cell_count+cell_index]=f_Ca;
state[7*cell_count+cell_index]=Ca_i;
state[8*cell_count+cell_index]=Ca_up;
state[9*cell_count+cell_index]=Ca_rel;
state[10*cell_count+cell_index]=h;
state[11*cell_count+cell_index]=j;
state[12*cell_count+cell_index]=oi;
state[13*cell_count+cell_index]=ui;
state[14*cell_count+cell_index]=Xr;
state[15*cell_count+cell_index]=Xs;
state[16*cell_count+cell_index]=f;
state[17*cell_count+cell_index]=u;
state[18*cell_count+cell_index]=v;
state[19*cell_count+cell_index]=w;
state[20*cell_count+cell_index]=Ca_TRPN;  // *.001 to revert back from ms to s (conversion was done at the beginning of this function)

}
