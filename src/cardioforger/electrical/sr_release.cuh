// Conservative paired SR transfer in total buffered calcium (mM).
__device__ double sr_jsr_total(double c) { return c + 10.0*c/(0.8+c); }
__device__ double sr_ss_total(double c) {
  return c + 0.047*c/(0.00087+c) + 1.124*c/(0.0087+c);
}
__device__ double sr_jsr_free(double t) {
  if(t==0.0) return 0.0;
  double a=10.8-t, d=sqrt(a*a+3.2*t);
  return a>=0.0 ? 1.6*t/(a+d) : 0.5*(d-a);
}
__device__ double sr_ss_free(double t) {
  if(t==0.0) return 0.0;
  // The inverse of an increasing concave buffer map is convex. Newton from
  // zero approaches its nonnegative root from below, without clipping calcium.
  double c=0.0;
  for(int k=0;k<24;++k) {
    double error=sr_ss_total(c)-t;
    if(fabs(error)<=2e-15*fmax(t,1e-12)) return c;
    double slope=1.0+0.047*0.00087/pow(0.00087+c,2)
                         +1.124*0.0087/pow(0.0087+c,2);
    c-=error/slope;
  }
  return fabs(sr_ss_total(c)-t)<=1e-13*fmax(t,1e-12) ? c : nan("");
}
__device__ void sr_buffered_transfer(double &jsr, double &ss, double h,
                                    double jtr, double external_ss,
                                    double release, double volume_ratio) {
  double donor_j=sr_jsr_total(jsr)+h*jtr;
  double donor_s=sr_ss_total(ss)+h*external_ss;
  if(jsr<0.0 || ss<0.0 || donor_j<0.0 || donor_s<0.0 ||
     !isfinite(donor_j) || !isfinite(donor_s)) {
    jsr=nan(""); ss=nan(""); return;
  }
  double lower=-donor_s/volume_ratio;
  double transfer=fmin(donor_j,fmax(lower,h*release));
  jsr=sr_jsr_free(donor_j-transfer);
  // An exactly exhausted reverse donor has zero storage algebraically.
  // Evaluate that branch directly to avoid cancellation below zero by one ulp.
  ss=sr_ss_free(transfer==lower ? 0.0 : donor_s+volume_ratio*transfer);
}
