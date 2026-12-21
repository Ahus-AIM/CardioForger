// SPDX-License-Identifier: GPL-3.0-only
// Generated from KIT-IBT/CardioMechanics e8858d781ce12af1fca093a81a0a06522ad738bd: OHaraRudy.cpp
// Scalar equations retained; one CUDA thread per cell, SoA state.
#define TRPN
#define ISAC
#define HF
#define HFM
#define DUTTA
#define PASSINI
extern "C" __global__ void ionic(int cell_count,double* state,const double* parameters,
const double* tables,int ntable,const double* voltage,const double* stimulation,
const double* stretches,double dt,int sr_release_mode,double* out){
int cell_index=blockDim.x*blockIdx.x+threadIdx.x;if(cell_index>=cell_count)return;
const int DivisionTab=10,RangeTabhalf=200;
double tinc=dt,V=voltage[cell_index],i_external=stimulation[cell_index],stretch=stretches[cell_index];
double m=state[0*cell_count+cell_index];
double h_fast=state[1*cell_count+cell_index];
double h_slow=state[2*cell_count+cell_index];
double j=state[3*cell_count+cell_index];
double h_CaMK_slow=state[4*cell_count+cell_index];
double j_CaMK=state[5*cell_count+cell_index];
double m_L=state[6*cell_count+cell_index];
double h_L=state[7*cell_count+cell_index];
double h_L_CaMK=state[8*cell_count+cell_index];
double a=state[9*cell_count+cell_index];
double i_fast=state[10*cell_count+cell_index];
double i_slow=state[11*cell_count+cell_index];
double a_CaMK=state[12*cell_count+cell_index];
double i_CaMK_fast=state[13*cell_count+cell_index];
double i_CaMK_slow=state[14*cell_count+cell_index];
double d=state[15*cell_count+cell_index];
double f_fast=state[16*cell_count+cell_index];
double f_slow=state[17*cell_count+cell_index];
double f_Ca_fast=state[18*cell_count+cell_index];
double f_Ca_slow=state[19*cell_count+cell_index];
double j_Ca=state[20*cell_count+cell_index];
double n=state[21*cell_count+cell_index];
double f_CaMK_fast=state[22*cell_count+cell_index];
double f_Ca_CaMK_fast=state[23*cell_count+cell_index];
double x_r_fast=state[24*cell_count+cell_index];
double x_r_slow=state[25*cell_count+cell_index];
double x_s1=state[26*cell_count+cell_index];
double x_s2=state[27*cell_count+cell_index];
double x_K1=state[28*cell_count+cell_index];
double Na_i=state[29*cell_count+cell_index];
double Na_ss=state[30*cell_count+cell_index];
double K_i=state[31*cell_count+cell_index];
double K_ss=state[32*cell_count+cell_index];
double Ca_i=state[33*cell_count+cell_index];
double Ca_ss=state[34*cell_count+cell_index];
double Ca_nsr=state[35*cell_count+cell_index];
double Ca_jsr=state[36*cell_count+cell_index];
double CaMK_trap=state[37*cell_count+cell_index];
double J_rel_NP=state[38*cell_count+cell_index];
double J_rel_CaMK=state[39*cell_count+cell_index];
double Ca_TRPN=state[40*cell_count+cell_index];
double h_CaMK_fast=0;
double I_Na_fast=0;
double I_Na_late=0;
double I_to=0;
double I_CaL=0;
double I_CaNa=0;
double I_CaK=0;
double I_Kr=0;
double I_Ks=0;
double I_K1=0;
double I_NaCa_i=0;
double I_NaCa_ss=0;
double I_NaK=0;
double I_Nab=0;
double I_Cab=0;
double I_Kb=0;
double I_pCa=0;
double I_SAC=0;

  tinc *= 1000.0;  // second to millisecond conversion
  double V_m = V * 1000.0;

  #if defined(TRPN) || defined(ISAC)
  double lambda_m = fmin(1.2, stretch);
  #endif  // if defined(TRPN) || defined(ISAC)

  const int Vi = (int)(DivisionTab*(RangeTabhalf+V_m)+.5);
 if(Vi<0 || Vi>=ntable){out[cell_index]=(0.0/0.0);return;}  // array position

  /// CaMK constants
  double KmCaMK = 0.15;
  double aCaMK  = 0.05;
  double bCaMK  = 0.00068;
  double CaMKo  = 0.05;
  double KmCaM  = 0.0015;

  /// update CaMK
  const double CaMK_bound  = CaMKo * ((1.0 - CaMK_trap) / (1.0 + (KmCaM / Ca_ss)));
  const double CaMK_active = (CaMK_bound + CaMK_trap)
  #ifdef HF
    * parameters[12] // 1.5
  #endif  // ifdef HF
  ;
  const double dCaMK_trap = aCaMK * CaMK_bound * (CaMK_bound + CaMK_trap) -
    (bCaMK * CaMK_trap);
  CaMK_trap += tinc * dCaMK_trap;

  /// reversal potentials
  const double E_Na = parameters[86] * log(parameters[78] / Na_i);
  const double E_K  = parameters[86] * log(parameters[75] / K_i);
  double PKNa            = 0.01833;
  const double E_Ks = parameters[86] * log((parameters[75] + PKNa * parameters[78]) / (K_i + PKNa * Na_i));

  // convenient shorthand calculations
  const double VFFoverRT = (V_m * parameters[8] * parameters[8]) / (parameters[85] * parameters[87]);
  const double VFoverRT  = (V_m * parameters[8]) / (parameters[85] * parameters[87]);
  const double util_1    = parameters[0] / (parameters[8] * parameters[109]);
  const double util_2    = parameters[111] / parameters[109];
  const double util_3    = parameters[0] / (parameters[8] * parameters[111]);

  /// calculate I_Na
  const double m_inf = 1.0 / (1.0 + exp(-(V_m + 39.57)/9.871));
  const double tau_m = 1.0 / (6.765 * exp((V_m + 11.64)/34.77) + 8.552 * exp(-(V_m + 77.42)/5.955));
  m = m_inf - (m_inf - m) * exp(-tinc / tau_m);


  #ifdef PASSINI
  const double h_inf = 1.0 / (1.0 + exp((V_m + 78.5)/6.22));  // Passini et al. 2016
#else  // ifdef PASSINI
  const double h_inf = 1.0 / (1.0 + exp((V_m + 82.9)/6.086));  // ORd
#endif  // ifdef PASSINI

#ifdef DUTTA
  const double tau_h_fast = 1.0 / (3.686e-6 * exp(-(V_m + 3.8875)/7.8579) + 16.0 * exp((V_m - 0.4963)/9.1843));  //
                                                                                                                      //
                                                                                                                      // Dutta
                                                                                                                      //
                                                                                                                      // et
                                                                                                                      //
                                                                                                                      // al.2017
#else  // ifdef DUTTA
  const double tau_h_fast = 1.0 / (1.432e-05 * exp(-(V_m + 1.196)/6.285) + 6.149 * exp((V_m + 0.5096)/20.27));  // ORd
#endif  // ifdef DUTTA

  const double tau_h_slow = 1.0 / (0.009794 * exp(-(V_m + 17.95)/28.05) + 0.3343 * exp((V_m + 5.730)/56.66));
  h_fast = h_inf - (h_inf - h_fast) * exp(-tinc / tau_h_fast);
  h_slow = h_inf - (h_inf - h_slow) * exp(-tinc / tau_h_slow);
  const double h     = parameters[3] * h_fast + parameters[4] * h_slow;
  const double j_inf = h_inf;

#ifdef DUTTA
  const double tau_j = 4.8590 + 1.0 /
    (0.8628 * exp(-(V_m + 116.7258)/7.6005) + 1.1096 * exp((V_m + 6.2719)/9.0358));  // Dutta 2017
#else  // ifdef DUTTA
  const double tau_j = 2.038 + 1.0 / (0.02136 * exp(-(V_m + 100.6)/8.281) + 0.3052 * exp((V_m + 0.9941)/38.45));  //
                                                                                                                       //
                                                                                                                       // ORd
#endif  // ifdef DUTTA

  j = j_inf - (j_inf - j) * exp(-tinc / tau_j);

#ifdef PASSINI
  const double h_CaMK_inf = 1.0 / (1.0 + exp((V_m + 84.7) / 6.22));  // Passini et al. 2016
#else  // ifdef PASSINI
  const double h_CaMK_inf = 1.0 / (1.0 + exp((V_m + 89.1) / 6.086));   // ORd
#endif  // ifdef PASSINI

  const double tau_h_CaMK_slow = 3.0 * tau_h_slow;
  h_CaMK_slow = h_CaMK_inf - (h_CaMK_inf - h_CaMK_slow) * exp(-tinc / tau_h_CaMK_slow);
  const double h_CaMK     = parameters[3] * h_fast + parameters[4] * h_CaMK_slow;
  const double j_CaMK_inf = j_inf;
  const double tau_j_CaMK = 1.46 * tau_j;
  j_CaMK = j_CaMK_inf - (j_CaMK_inf - j_CaMK) * exp(-tinc / tau_j_CaMK);
  const double phi_INa_CaMK = 1.0 / (1.0 + KmCaMK / CaMK_active);
  double G_Na_fast               = 75.0;
  I_Na_fast = parameters[27] * G_Na_fast * (V_m - E_Na) *m*m*m*
    ((1.0 - phi_INa_CaMK) * h * j + phi_INa_CaMK * h_CaMK * j_CaMK);

  /// calculate I_NaL
  double thL_mod = 1.0;
  #ifdef HF
  thL_mod *= parameters[13];
  #endif // ifdef HF
  const double m_L_inf = 1.0 / (1.0 + exp(-(V_m + 42.85) / 5.264));
  const double tau_m_L = tau_m;
  m_L = m_L_inf - (m_L_inf - m_L) * exp(-tinc / tau_m_L);
  const double h_L_inf = 1.0 / (1.0 + exp((V_m + 87.61) / 7.488));
  h_L = h_L_inf - (h_L_inf - h_L) * exp(-tinc / (thL_mod * parameters[107]));
  const double h_L_CaMK_inf = 1.0 / (1.0 + exp((V_m + 93.81) / 7.488));
  const double tau_h_L_CaMK = 3.0 * parameters[107] * thL_mod;
  h_L_CaMK = h_L_CaMK_inf - (h_L_CaMK_inf - h_L_CaMK) * exp(-tinc / tau_h_L_CaMK);
  const double phi_INaL_CaMK = phi_INa_CaMK;
  double G_Na_L                   = 0.0075;
  I_Na_late = parameters[29]
  #ifdef HF
    * parameters[14]
  #endif // ifdef HF
    * G_Na_L * (V_m - E_Na) * m_L *
    ((1.0 - phi_INaL_CaMK) * h_L + phi_INaL_CaMK * h_L_CaMK);

  /// calculate I_to
  const double a_inf = 1.0 / (1.0 + exp(-(V_m - 14.34) / 14.82));
  const double tau_a = 1.0515 /
    (1.0/(1.2089*(1.0 + exp(-(V_m - 18.4099) / 29.3814))) + 3.5/(1.0 + exp((V_m + 100.0) / 29.3814)));
  a = a_inf - (a_inf - a) * exp(-tinc / tau_a);
  const double i_inf           = 1.0 / (1.0 + exp((V_m + 43.94) / 5.711));
  const double delta_epi       = parameters[97] == 1.0 ? (1.0 - 0.95 / (1.0 + exp((V_m + 70.0) / 5.0))) : 1.0;
  const double tau_i_fast_base =  4.562 + 1.0 /
    (0.3933 * exp(-(V_m + 100.0) / 100.0) + 0.08004 * exp((V_m + 50.0) / 16.59));
  const double tau_i_slow_base = 23.62 + 1.0 /
    (0.001416 * exp(-(V_m + 96.52) / 59.05) + 1.7808e-08 * exp((V_m + 114.1) / 8.079));
  const double tau_i_fast = tau_i_fast_base * delta_epi;
  const double tau_i_slow = tau_i_slow_base * delta_epi;
  i_fast = i_inf - (i_inf - i_fast) * exp(-tinc / tau_i_fast);
  i_slow = i_inf - (i_inf - i_slow) * exp(-tinc / tau_i_slow);
  const double A_i_fast   = 1.0 / (1.0 + exp((V_m - 213.6) / 151.2));
  const double A_i_slow   = 1.0 - A_i_fast;
  const double i          = A_i_fast * i_fast + A_i_slow * i_slow;
  const double a_CaMK_inf = 1.0 / (1.0 + exp(-(V_m - 24.34) / 14.82));
  const double tau_a_CaMK = tau_a;
  a_CaMK = a_CaMK_inf - (a_CaMK_inf - a_CaMK) * exp(-tinc / tau_a_CaMK);
  const double i_CaMK_inf         = i_inf;
  const double delta_CaMK_develop = 1.354 + 1.0e-04 / (exp((V_m - 167.4) / 15.89) + exp(-(V_m - 12.23) / 0.2154));
  const double delta_CaMK_recover = 1.0 - 0.5 / (1.0 + exp((V_m + 70.0) / 20.0));
  const double tau_i_CaMK_fast    = tau_i_fast * delta_CaMK_develop * delta_CaMK_recover;
  const double tau_i_CaMK_slow    = tau_i_slow * delta_CaMK_develop * delta_CaMK_recover;
  i_CaMK_fast = i_CaMK_inf - (i_CaMK_inf - i_CaMK_fast) * exp(-tinc / tau_i_CaMK_fast);
  i_CaMK_slow = i_CaMK_inf - (i_CaMK_inf - i_CaMK_slow) * exp(-tinc / tau_i_CaMK_slow);
  const double i_CaMK       = A_i_fast * i_CaMK_fast + A_i_slow * i_CaMK_slow;
  const double phi_Ito_CaMK = phi_INa_CaMK;
  double G_to                    = 0.02;
  I_to = parameters[74]
  #ifdef HF
    * parameters[15]
  #endif // ifdef HF
    * G_to * (V_m - E_K) *
    ((1.0 - phi_Ito_CaMK) * a * i + phi_Ito_CaMK * a_CaMK * i_CaMK);

  /// calculate I_CaL, I_CaNa, I_CaK
  const double d_inf = 1.0 / (1.0 + exp(-(V_m + 3.940) / 4.230));
  const double tau_d = 0.6 + 1.0 / (exp(-0.05 * (V_m + 6.0)) + exp(0.09 * (V_m + 14.0)));
  d = d_inf - (d_inf -d) * exp(-tinc / tau_d);
  const double f_inf      = 1.0 / (1.0 + exp((V_m + 19.58) / 3.696));
  const double tau_f_fast = 7.0 + 1.0 / (0.0045 * exp(-(V_m + 20.0) / 10.0) + 0.0045 * exp((V_m + 20.0) / 10.0));
  const double tau_f_slow = 1000.0 + 1.0 / (3.5e-05 * exp(-(V_m + 5.0) / 4.0) + 3.5e-05 * exp((V_m + 5.0) / 6.0));
  f_fast = f_inf - (f_inf - f_fast) * exp(-tinc / tau_f_fast);
  f_slow = f_inf - (f_inf - f_slow) * exp(-tinc / tau_f_slow);
  const double f             = parameters[1] * f_fast + parameters[2] * f_slow;
  const double f_Ca_inf      = f_inf;
  const double tau_f_Ca_fast = 7.0 + 1.0 / (0.04 * exp(-(V_m - 4.0) / 7.0) + 0.04 * exp((V_m - 4.0) / 7.0));
  const double tau_f_Ca_slow = 100.0 + 1.0 / (0.00012 * exp(-V_m / 3.0) + 0.00012 * exp(V_m /7.0));
  f_Ca_fast = f_Ca_inf - (f_Ca_inf - f_Ca_fast) * exp(-tinc / tau_f_Ca_fast);
  f_Ca_slow = f_Ca_inf - (f_Ca_inf - f_Ca_slow) * exp(-tinc / tau_f_Ca_slow);
  const double A_f_Ca_fast = 0.3 + 0.6 / (1.0 + exp((V_m - 10.0) / 10.0));
  const double A_f_Ca_slow = 1.0 - A_f_Ca_fast;
  const double f_Ca        = A_f_Ca_fast * f_Ca_fast + A_f_Ca_slow * f_Ca_slow;
  const double j_Ca_inf    = f_Ca_inf;
  double tau_j_Ca               = 75.0;
  j_Ca = j_Ca_inf - (j_Ca_inf - j_Ca) * exp(-tinc / tau_j_Ca);
  const double f_CaMK_inf      = f_inf;
  const double tau_f_CaMK_fast = 2.5 * tau_f_fast;
  f_CaMK_fast = f_CaMK_inf - (f_CaMK_inf - f_CaMK_fast) * exp(-tinc / tau_f_CaMK_fast);
  const double f_CaMK             = parameters[1] * f_CaMK_fast + parameters[2] * f_slow;
  const double f_Ca_CaMK_inf      = f_inf;
  const double tau_f_Ca_CaMK_fast = 2.5 * tau_f_Ca_fast;
  f_Ca_CaMK_fast = f_Ca_CaMK_inf - (f_Ca_CaMK_inf - f_Ca_CaMK_fast) * exp(-tinc / tau_f_Ca_CaMK_fast);
  const double f_Ca_CaMK = A_f_Ca_fast * f_Ca_CaMK_fast + A_f_Ca_slow * f_Ca_slow;
  const double k_m2_n    = j_Ca * 1.0;
  double Kmn                  = 0.002;
  double k2n                  = 1000.0;
  const double alpha_n   = 1.0 / ((k2n / k_m2_n) + pow((1.0 + (Kmn / Ca_ss)), 4.0));
  n = alpha_n * (k2n / k_m2_n) - (alpha_n * (k2n / k_m2_n) - n) * exp(-k_m2_n * tinc);
  double z_Ca                = 2.0;
  double z_Na                = 1.0;
  double z_K                 = 1.0;
  const double exp_z_Ca = exp(z_Ca * VFoverRT);
  const double exp_z_Na = exp(z_Na * VFoverRT);
  const double exp_z_K  = exp(z_K * VFoverRT);
  double gamma_Cai           = 1.0;
  double gamma_Cao           = 0.341;
  double gamma_Nai           = 0.75;
  double gamma_Nao           = 0.75;
  double gamma_Ki            = 0.75;
  double gamma_Ko            = 0.75;
  const double Psi_Ca   = z_Ca * z_Ca * VFFoverRT*
    (gamma_Cai * Ca_ss * exp_z_Ca - gamma_Cao * parameters[6]) / (exp_z_Ca - 1.0);
  const double Psi_CaNa = z_Na * z_Na * VFFoverRT *
    (gamma_Nai * Na_ss * exp_z_Na - gamma_Nao * parameters[78]) / (exp_z_Na - 1.0);
  const double Psi_CaK = z_K * z_K * VFFoverRT *
    (gamma_Ki * K_ss * exp_z_K - gamma_Ko * parameters[75]) / (exp_z_K - 1.0);
  const double I_CaL_b       = parameters[79] * Psi_Ca;
  const double I_CaNa_b      = parameters[82] * Psi_CaNa;
  const double I_CaK_b       = parameters[80] * Psi_CaK;
  const double phi_ICaL_CaMK = phi_INa_CaMK;
  const double I_CaL_CaMK    = parameters[84] * Psi_Ca;
  const double I_CaNa_CaMK   = parameters[83] * Psi_CaNa;
  const double I_CaK_CaMK    = parameters[81] * Psi_CaK;
  I_CaL = I_CaL_b * d * (1.0 - phi_ICaL_CaMK) * (f * (1.0 - n) + f_Ca * n * j_Ca) +
    I_CaL_CaMK * d *
    phi_ICaL_CaMK * (f_CaMK * (1.0 - n) + f_Ca_CaMK * n * j_Ca);
  I_CaNa = I_CaNa_b * d * (1.0 - phi_ICaL_CaMK) * (f * (1.0 - n) + f_Ca * n * j_Ca) + I_CaNa_CaMK *
    d * phi_ICaL_CaMK * (f_CaMK * (1.0 - n) + f_Ca_CaMK * n * j_Ca);
  I_CaK = I_CaK_b * d * (1.0 - phi_ICaL_CaMK) * (f * (1.0 - n) + f_Ca * n * j_Ca) + I_CaK_CaMK * d *
    phi_ICaL_CaMK * (f_CaMK * (1.0 - n) + f_Ca_CaMK * n * j_Ca);

  /// calculate I_Kr
  const double x_r_inf      = 1.0 / (1.0 + exp((-(V_m + 8.337)) / 6.789));
  const double tau_x_r_fast = 12.98 + 1.0 /
    (0.3652 * exp((V_m - 31.66) / 3.869) + 4.123e-05 * exp((-(V_m - 47.78)) / 20.38));
  const double tau_x_r_slow = 1.865 + 1.0 /
    (0.06629 * exp((V_m - 34.7) / 7.355) + 1.128e-05 * exp((-(V_m - 29.74)) / 25.94));
  const double A_x_r_fast = 1.0 / (1.0 + exp((V_m + 54.81) / 38.21));
  const double A_x_r_slow = 1.0 - A_x_r_fast;
  x_r_fast = x_r_inf - (x_r_inf - x_r_fast) * exp(-tinc / tau_x_r_fast);
  x_r_slow = x_r_inf - (x_r_inf - x_r_slow) * exp(-tinc / tau_x_r_slow);
  const double x_r  = A_x_r_fast * x_r_fast + A_x_r_slow * x_r_slow;
  const double R_Kr = 1.0 / ((1.0 + exp((V_m + 55.0) / 75.0)) * (1.0 + exp((V_m - 10.0) / 30.0)));
  double G_Kr            = 0.046;
  I_Kr = parameters[24] * G_Kr * sqrt(parameters[75] / 5.4) * x_r * (V_m - E_K) * R_Kr;

  /// calculate I_Ks
  const double x_s1_inf = 1.0/(1.0 + exp(-(V_m + 11.6) / 8.932));
  const double tau_x_s1 = 817.3 + 1.0 /
    (2.326e-04 * exp((V_m + 48.28) / 17.80)+ 0.001292 * exp(-(V_m + 210.0) / 230.0));
  x_s1 = x_s1_inf - (x_s1_inf - x_s1) * exp(-tinc / tau_x_s1);
  const double x_s2_inf = x_s1_inf;
  const double tau_x_s2 = 1.0 / (0.01 * exp((V_m - 50.0) / 20.0) + 0.0193 * exp(-(V_m + 66.54) / 31.0));
  x_s2 = x_s2_inf - (x_s2_inf - x_s2) * exp(-tinc / tau_x_s2);
  double G_Ks = 0.0034;
  I_Ks = parameters[25] * G_Ks * (1.0 + 0.6 / (1.0 + pow((3.8e-05 / Ca_i), 1.4))) * x_s1 * x_s2 * (V_m - E_Ks);

  /// calculating I_K1
  const double x_K1_inf = 1.0 / (1.0 + exp(-(V_m + 2.5538 * parameters[75] + 144.59) / (1.5692 * parameters[75] + 3.8115)));
  const double tau_x_K1 = 122.2 / (exp(-(V_m + 127.2) / 20.36) + exp((V_m + 236.8) / 69.33));
  x_K1 = x_K1_inf - (x_K1_inf - x_K1) * exp(-tinc / tau_x_K1);
  const double R_K1 = 1.0 / (1.0 + exp((V_m + 105.8 - 2.6 * parameters[75]) / 9.493));
  double G_K1            = 0.1908;
  I_K1 = parameters[22]
  #ifdef HF
    * parameters[16]
  #endif // ifdef HF
    * G_K1 * sqrt(parameters[75]) * x_K1 * (V_m - E_K) * R_K1;

  /// calculate I_NaCa_i
  double kna3                   = 88.12;
  double wna                    = 6.0e4;
  double wca                    = 6.0e4;
  double wnaca                  = 5.0e3;
  double qna                    = 0.5224;
  double qca                    = 0.1670;
  const double h_Ca        = exp(qca * VFoverRT);
  const double h_Na        = exp(qna * VFoverRT);
  const double h_1_i       = 1.0 + (Na_i * (1.0 + h_Na)) / kna3;
  const double h_2_i       = (Na_i * h_Na) / (kna3 * h_1_i);
  const double h_3_i       = 1.0 / h_1_i;
  const double h_4_i       = 1.0 + (Na_i * (1.0 + Na_i / parameters[104])) / parameters[103];
  const double h_5_i       = (Na_i * Na_i) / (h_4_i * parameters[103] * parameters[104]);
  const double h_6_i       = 1.0 / h_4_i;
  const double h_7         = 1.0 + (parameters[78] * (1.0 + 1.0 / h_Na)) / kna3;
  const double h_8         = parameters[78] / (kna3 * h_Na * h_7);
  const double h_9         = 1.0 / h_7;
  const double k_3_d       = h_9 * wca;
  const double k_3_dd      = h_8 * wnaca;
  const double k_3         = k_3_d + k_3_dd;
  const double k_4_d_i     = (h_3_i * wca) / h_Ca;
  const double k_4_dd_i    = h_2_i * wnaca;
  const double k_4_i       = k_4_d_i + k_4_dd_i;
  const double k_6_i       = h_6_i * Ca_i * parameters[102];
  const double k_7_i       = h_5_i * h_2_i * wna;
  const double k_8         = h_8 * parameters[98] * wna;
  const double x_1_i       = parameters[100] * k_4_i * (k_7_i + k_6_i) + parameters[101] * k_7_i * (parameters[100] + k_3);
  const double x_2_i       = parameters[99] * k_7_i * (k_4_i + parameters[101]) + k_4_i * k_6_i * (parameters[99] + k_8);
  const double x_3_i       = parameters[99] * k_3 * (k_7_i + k_6_i) + k_8 * k_6_i * (parameters[100] + k_3);
  const double x_4_i       = parameters[100] * k_8 * (k_4_i + parameters[101]) + k_3 * parameters[101] * (parameters[99] + k_8);
  const double E_1_i       = x_1_i / (x_1_i + x_2_i + x_3_i + x_4_i);
  const double E_2_i       = x_2_i / (x_1_i + x_2_i + x_3_i + x_4_i);
  const double E_3_i       = x_3_i / (x_1_i + x_2_i + x_3_i + x_4_i);
  const double E_4_i       = x_4_i / (x_1_i + x_2_i + x_3_i + x_4_i);
  double KmCaAct                = 150.0e-6;
  const double allo_i      = 1.0 / (1.0 + (KmCaAct / Ca_i) * (KmCaAct / Ca_i));
  const double J_NaCa_Na_i = 3.0 * (E_4_i * k_7_i - E_1_i * k_8) + E_3_i * k_4_dd_i - E_2_i * k_3_dd;
  const double J_NaCa_Ca_i = E_2_i * parameters[100] - E_1_i * parameters[99];
  double G_NaCa                 = 0.0008;
  I_NaCa_i = parameters[26]
  #ifdef HF
    * parameters[17]
  #endif // ifdef HF
    * G_NaCa * 0.8 * allo_i * (z_Na * J_NaCa_Na_i + z_Ca * J_NaCa_Ca_i);

  /// calculate I_NaCa_ss
  const double h_1_ss       = 1.0 + (Na_ss * (1.0 + h_Na)) / kna3;
  const double h_2_ss       = (Na_ss * h_Na) / (kna3 * h_1_ss);
  const double h_3_ss       = 1.0 / h_1_ss;
  const double h_4_ss       = 1.0 + (Na_ss * (1.0 + Na_ss / parameters[104])) / parameters[103];
  const double h_5_ss       = (Na_ss * Na_ss) / (h_4_ss * parameters[103] * parameters[104]);
  const double h_6_ss       = 1.0 / h_4_ss;
  const double k_4_d_ss     = (h_3_ss * wca) / h_Ca;
  const double k_4_dd_ss    = h_2_ss * wnaca;
  const double k_4_ss       = k_4_d_ss + k_4_dd_ss;
  const double k_6_ss       = h_6_ss * Ca_ss * parameters[102];
  const double k_7_ss       = h_5_ss * h_2_ss * wna;
  const double x_1_ss       = parameters[100] * k_4_ss * (k_7_ss + k_6_ss) + parameters[101] * k_7_ss * (parameters[100] + k_3);
  const double x_2_ss       = parameters[99] * k_7_ss * (k_4_ss + parameters[101]) + k_4_ss * k_6_ss * (parameters[99] + k_8);
  const double x_3_ss       = parameters[99] * k_3 * (k_7_ss + k_6_ss) + k_8 * k_6_ss * (parameters[100] + k_3);
  const double x_4_ss       = parameters[100] * k_8 * (k_4_ss + parameters[101]) + k_3 * parameters[101] * (parameters[99] + k_8);
  const double E_1_ss       = x_1_ss / (x_1_ss + x_2_ss + x_3_ss + x_4_ss);
  const double E_2_ss       = x_2_ss / (x_1_ss + x_2_ss + x_3_ss + x_4_ss);
  const double E_3_ss       = x_3_ss / (x_1_ss + x_2_ss + x_3_ss + x_4_ss);
  const double E_4_ss       = x_4_ss / (x_1_ss + x_2_ss + x_3_ss + x_4_ss);
  const double allo_ss      = 1.0 / (1.0 + (KmCaAct / Ca_ss) * (KmCaAct / Ca_ss));
  const double J_NaCa_Na_ss = 3.0 * (E_4_ss * k_7_ss - E_1_ss * k_8) + E_3_ss * k_4_dd_ss - E_2_ss * k_3_dd;
  const double J_NaCa_Ca_ss = E_2_ss * parameters[100] - E_1_ss * parameters[99];
  I_NaCa_ss = parameters[26]
#ifdef HF
    * parameters[17]
#endif // ifdef HF
    * G_NaCa * 0.2 * allo_ss *
    (z_Na * J_NaCa_Na_ss + z_Ca * J_NaCa_Ca_ss);

  /// calculate I_NaK
  double k1p                = 949.5;
  double k2m                = 39.4;
  double k3p                = 1899.0;
  double k3m                = 79300.0;
  double k4m                = 40.0;
  double Knai0              = 9.073;
  double Knao0              = 27.78;
  double delta              = -0.1550;
  const double K_Nai   = Knai0 * exp(delta * VFoverRT * 1/3);
  const double K_Nao   = Knao0 * exp((1.0 - delta) * VFoverRT * 1/3);
  double Kki                = 0.5;
  double Kko                = 0.3582;
  double H                  = 1.0e-7;
  double eP                 = 4.2;
  double Khp                = 1.698e-7;
  double Knap               = 224.0;
  double Kxkur              = 292.0;
  const double P       = eP / (1.0 + H / Khp + Na_i / Knap + K_i / Kxkur);
  const double alpha_1 =
    (k1p *
     pow((Na_i / K_Nai), 3.0)) / (pow((1.0 + Na_i / K_Nai), 3.0) + pow((1.0 + K_i / Kki), 2.0) - 1.0);
  const double beta_2 =
    (k2m *
     pow((parameters[78] / K_Nao),
         3.0)) / (pow((1.0 + parameters[78] / K_Nao), 3.0) + pow((1.0 + parameters[75] / Kko), 2.0) - 1.0);
  const double alpha_3 =
    (k3p *
     pow((parameters[75] / Kko),
         2.0)) / (pow((1.0 + parameters[78] / K_Nao), 3.0) + pow((1.0 + parameters[75] / Kko), 2.0) - 1.0);
  const double beta_3 = (k3m * P * H) / (1.0 + parameters[77]);
  const double beta_4 =
    (k4m *
     pow((K_i / Kki), 2.0)) / (pow((1.0 + Na_i / K_Nai), 3.0) + pow((1.0 + K_i / Kki), 2.0) - 1.0);
  const double x_1 = parameters[90] * alpha_1 * parameters[89] + beta_2 * beta_4 * beta_3 + parameters[89] * beta_4 *
    beta_3 + beta_3 * alpha_1 * parameters[89];
  const double x_2 = beta_2 * parameters[94] * beta_4 + alpha_1 * parameters[89] * alpha_3 + alpha_3 * parameters[94] *
    beta_4 + parameters[89] * alpha_3 * beta_4;
  const double x_3 = parameters[89] * alpha_3 * parameters[90] + beta_3 * beta_2 * parameters[94] + beta_2 * parameters[94] * parameters[90] + alpha_3 * parameters[90] * parameters[94];
  const double x_4 = beta_4 * beta_3 * beta_2 + alpha_3 * parameters[90] * alpha_1 + beta_2 * parameters[90] *
    alpha_1 + beta_3 * beta_2 * alpha_1;
  const double E_1      = x_1 / (x_1 + x_2 + x_3 + x_4);
  const double E_2      = x_2 / (x_1 + x_2 + x_3 + x_4);
  const double E_3      = x_3 / (x_1 + x_2 + x_3 + x_4);
  const double E_4      = x_4 / (x_1 + x_2 + x_3 + x_4);
  const double J_NaK_Na = 3.0 * (E_1 * alpha_3 - E_2 * beta_3);
  const double J_NaK_K  = 2.0 * (E_4 * parameters[94] - E_3 * alpha_1);
  double P_NaK               = 30.0;
  I_NaK = parameters[28]
#ifdef HF
    * parameters[18]
#endif // ifdef HF
    * P_NaK * (z_Na * J_NaK_Na + z_K * J_NaK_K);

  /// calculate I_Kb
  const double x_Kb = 1.0 / (1.0 + exp(-(V_m - 14.48) / (18.34)));
  double G_Kb            = 0.003;
  I_Kb = parameters[23] * G_Kb * x_Kb * (V_m - E_K);

  /// calculate I_Nab
  double P_Nab = 3.75e-10;
  I_Nab = parameters[30] * P_Nab * z_Na * z_Na * VFFoverRT *
    ((Na_i * exp_z_Na - parameters[78]) / (exp_z_Na - 1.0));

  /// calculate I_Cab
  double P_Cab = 2.5e-8;
  I_Cab = parameters[21] * P_Cab * z_Ca * z_Ca * VFFoverRT *
    ((gamma_Cai * Ca_i * exp_z_Ca - gamma_Cao * parameters[6]) / (exp_z_Ca - 1.0));

  /// calculate I_pCa
  double G_pCa = 0.0005;
  I_pCa = parameters[73] * G_pCa * (Ca_i / (0.0005 + Ca_i));

  /// stretch activated channel
 #ifdef ISAC
  I_SAC = parameters[9] * (V_m - parameters[7]) / (1. + parameters[76] * exp(-parameters[88] * (stretch - 1.)));
  I_SAC *= parameters[31];
 #endif  // ifdef ISAC

  /// I_tot
  const double cur_I_tot =
    I_Na_fast + I_Na_late + I_to + I_CaL + I_CaNa + I_CaK + I_Kr + I_Ks + I_K1 + I_NaCa_i + I_NaCa_ss + I_NaK +
    I_Nab + I_Cab + I_Kb + I_pCa
  #ifdef ISAC
    + I_SAC
  #endif  // ifdef ISAC
    + i_external;
  const double I_tot = -cur_I_tot;

  /// diffusion fluxes J_diff_Na, J_diff_Ca, J_diff_K
  double tau_diff_Na          = 2.0;
  double tau_diff_Ca          = 0.2;
  double tau_diff_K           = 2.0;
  const double J_diff_Na = (Na_ss - Na_i) / tau_diff_Na;
  const double J_diff_Ca = (Ca_ss - Ca_i) / tau_diff_Ca;
  const double J_diff_K  = (K_ss - K_i) / tau_diff_K;

  /// SR Calcuim release flux J_rel
  double J_rel_NP_inf = (parameters[91] * (-I_CaL)) / (1.0 + pow((1.5
  #ifdef HF
                                                                        * parameters[19] // 0.8
  #endif  // ifdef HF
                                                                        / Ca_jsr), 8.0));
  double J_rel_CaMK_inf = (parameters[92] * (-I_CaL)) / (1.0 + pow((1.5
  #ifdef HF
                                                                               * parameters[19] // 0.8
  #endif  // ifdef HF
                                                                               / Ca_jsr), 8.0));
  if (parameters[97] == 2.0) {
    J_rel_NP_inf   *= 1.7;
    J_rel_CaMK_inf *= 1.7;
  }
  const double tau_rel_NP_b = parameters[95] / (1.0 + (0.0123 / Ca_jsr));
  const double tau_rel_NP   = tau_rel_NP_b < 0.001 ? 0.001 : tau_rel_NP_b;
  J_rel_NP = J_rel_NP_inf - (J_rel_NP_inf - J_rel_NP) * exp(-tinc / tau_rel_NP);
  const double tau_rel_CaMK_b = parameters[96] / (1.0 + (0.0123 / Ca_jsr));
  const double tau_rel_CaMK   = tau_rel_CaMK_b < 0.001 ? 0.001 : tau_rel_CaMK_b;
  J_rel_CaMK = J_rel_CaMK_inf - (J_rel_CaMK_inf - J_rel_CaMK) * exp(-tinc / tau_rel_CaMK);
  const double phi_rel_CaMK = phi_INa_CaMK;
  const double J_rel        = (1.0 - phi_rel_CaMK) * J_rel_NP + phi_rel_CaMK * J_rel_CaMK;

  /// J_up
  double J_up_NP   = (0.004375 * Ca_i) / (0.00092 + Ca_i);
  double DJ_up_CaMK     = 1.75;
  double DK_m_PLB       = 0.00017;
  double J_up_CaMK = (1.0 + DJ_up_CaMK) * (0.004375 * Ca_i) / (0.00092 - DK_m_PLB + Ca_i);
  if (parameters[97] == 1.0) {
    J_up_NP   *= 1.3;
    J_up_CaMK *= 1.3;
  }
  const double phi_up_CaMK = phi_INa_CaMK;
  const double J_leak      =
  #ifdef HF
    parameters[20] * // 1.3
  #endif  // ifdef HF
    (0.0039375 * Ca_nsr) / 15.0;

  const double J_up =
#ifdef HF
    parameters[11] *
#endif // ifdef HF
    ((1.0 - phi_up_CaMK) * J_up_NP + phi_up_CaMK * J_up_CaMK - J_leak);


  /// J_tr
  double tau_tr          = 100.0;
  const double J_tr = (Ca_nsr - Ca_jsr) / tau_tr;

  /// Concentrations
  const double cur_Nai = I_Na_fast + I_Na_late + 3.0 * I_NaCa_i + 3.0 * I_NaK + I_Nab;
  const double dNa_i = -(cur_Nai) * util_1 + J_diff_Na * util_2;
  Na_i += tinc * dNa_i;
  const double dNa_ss = -(I_CaNa + 3.0 * I_NaCa_ss) * util_3 - J_diff_Na;
  Na_ss += tinc * dNa_ss;

  const double cur_Ki = I_to + I_Kr + I_Ks + I_K1 + I_Kb + i_external - 2.0 * I_NaK;
  const double dK_i = -(cur_Ki) * util_1 + J_diff_K * util_2;
  K_i += tinc * dK_i;
  const double dK_ss = -(I_CaK * util_3) - J_diff_K;
  K_ss += tinc * dK_ss;

  /// Ca buffer constants
  double cmdnmax = 0.05;
  if (parameters[97] == 1) {
    cmdnmax *= 1.3;
  }
  double kmcmdn  = 0.00238;
  double trpnmax = 0.07;
  double kmtrpn  = 0.0005;
  double BSRmax  = 0.047;
  double KmBSR   = 0.00087;
  double BSLmax  = 1.124;
  double KmBSL   = 0.0087;
  double csqnmax = 10.0;
  double kmcsqn  = 0.8;
  #ifdef TRPN
  const double Ca_T50 = (parameters[5] + parameters[93] * (lambda_m - 1.0))
    # ifdef HFM
    * parameters[10]  // Change values for HF 0.6
    # endif  // ifdef HF
  ;
  const double dCaTRPN = parameters[105]*(pow(1000*Ca_i/Ca_T50, parameters[106])*(1.-Ca_TRPN)-Ca_TRPN);// needs muM with Land parameters
  Ca_TRPN += tinc * dCaTRPN;

  const double I_Trpn = trpnmax * dCaTRPN;
  #endif  // ifdef TRPN

  const double beta_Cai = 1.0 / (1.0 + ((cmdnmax * kmcmdn) / pow((kmcmdn + Ca_i), 2.0))
  #ifndef TRPN
                                      + ((trpnmax * kmtrpn) / pow((kmtrpn + Ca_i), 2.0))
  #endif  // ifndef TRPN
                                      );
  const double cur_Cai = I_pCa + I_Cab - 2.0 * I_NaCa_i;

  const double dCa_i = beta_Cai *
    (-(cur_Cai) * 0.5 * util_1 - J_up * (parameters[110] / parameters[109]) + J_diff_Ca * util_2
  #ifdef TRPN
     - I_Trpn
  #endif  // ifdef TRPN
    );
  Ca_i += tinc * dCa_i;

  if(sr_release_mode) {
    sr_buffered_transfer(Ca_jsr,Ca_ss,tinc,J_tr,
      -(I_CaL-2.0*I_NaCa_ss)*0.5*util_3-J_diff_Ca,
      J_rel,parameters[108]/parameters[111]);
    Ca_nsr += tinc*(J_up-J_tr*(parameters[108]/parameters[110]));
  } else {
  const double beta_Cass = 1.0 /
    (1.0 +
     ((BSRmax * KmBSR) /
      pow((KmBSR + Ca_ss), 2.0)) + ((BSLmax * KmBSL) / pow((KmBSL + Ca_ss), 2.0)));
  const double dCa_ss = beta_Cass *
    (-(I_CaL - 2.0 * I_NaCa_ss) * 0.5 * util_3 + J_rel * (parameters[108] / parameters[111]) - J_diff_Ca);
  Ca_ss += tinc * dCa_ss;
  const double dCa_nsr = J_up - (J_tr * (parameters[108] / parameters[110]));
  Ca_nsr += tinc * dCa_nsr;
  const double beta_Cajsr = 1.0 / (1.0 + ((csqnmax * kmcsqn) / pow((kmcsqn + Ca_jsr), 2.0)));
  const double dCa_jsr    = beta_Cajsr * (J_tr - J_rel);
  Ca_jsr += tinc * dCa_jsr;
  }


  out[cell_index]=V+(0.001 * tinc * I_tot);
state[0*cell_count+cell_index]=m;
state[1*cell_count+cell_index]=h_fast;
state[2*cell_count+cell_index]=h_slow;
state[3*cell_count+cell_index]=j;
state[4*cell_count+cell_index]=h_CaMK_slow;
state[5*cell_count+cell_index]=j_CaMK;
state[6*cell_count+cell_index]=m_L;
state[7*cell_count+cell_index]=h_L;
state[8*cell_count+cell_index]=h_L_CaMK;
state[9*cell_count+cell_index]=a;
state[10*cell_count+cell_index]=i_fast;
state[11*cell_count+cell_index]=i_slow;
state[12*cell_count+cell_index]=a_CaMK;
state[13*cell_count+cell_index]=i_CaMK_fast;
state[14*cell_count+cell_index]=i_CaMK_slow;
state[15*cell_count+cell_index]=d;
state[16*cell_count+cell_index]=f_fast;
state[17*cell_count+cell_index]=f_slow;
state[18*cell_count+cell_index]=f_Ca_fast;
state[19*cell_count+cell_index]=f_Ca_slow;
state[20*cell_count+cell_index]=j_Ca;
state[21*cell_count+cell_index]=n;
state[22*cell_count+cell_index]=f_CaMK_fast;
state[23*cell_count+cell_index]=f_Ca_CaMK_fast;
state[24*cell_count+cell_index]=x_r_fast;
state[25*cell_count+cell_index]=x_r_slow;
state[26*cell_count+cell_index]=x_s1;
state[27*cell_count+cell_index]=x_s2;
state[28*cell_count+cell_index]=x_K1;
state[29*cell_count+cell_index]=Na_i;
state[30*cell_count+cell_index]=Na_ss;
state[31*cell_count+cell_index]=K_i;
state[32*cell_count+cell_index]=K_ss;
state[33*cell_count+cell_index]=Ca_i;
state[34*cell_count+cell_index]=Ca_ss;
state[35*cell_count+cell_index]=Ca_nsr;
state[36*cell_count+cell_index]=Ca_jsr;
state[37*cell_count+cell_index]=CaMK_trap;
state[38*cell_count+cell_index]=J_rel_NP;
state[39*cell_count+cell_index]=J_rel_CaMK;
state[40*cell_count+cell_index]=Ca_TRPN;

}
