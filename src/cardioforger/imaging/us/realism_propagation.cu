// Experimental point-element formation. KB geometry uses float64; weights/atomics float32.
// gaussian modes:0 physical FMC,1 chief Gaussian TX.
__device__ float sinc0(float x){if(x==0)return 1;float p=3.14159265358979323846f*x;return sinf(p)/p;}
__device__ float kb(double delta,const float* lut,int size){float x=fabsf((float)delta)*((size-1)/3.0f);int i=(int)x;if(i>=size-1)return lut[size-1];float u=x-i;return lut[i]+(lut[i+1]-lut[i])*u;}

__device__ void add_harmonic_sample(float2* bank, float2 value, float weight) {
#if __CUDA_ARCH__ >= 900
    atomicAdd(bank, make_float2(value.x * weight, value.y * weight));
#else
    atomicAdd(&bank->x, value.x * weight);
    atomicAdd(&bank->y, value.y * weight);
#endif
}

// Deposit both quadratures into one complex bank, preserving side visibility.
__device__ double harmonic_delay(const void* data, int index, int compact) {
    return compact ? (double)((const float*)data)[index] : ((const double*)data)[index];
}

extern "C" __global__ void form_harmonic_receiver(
    const float* q, const float* amplitude, const unsigned char* myo,
    const float* normal, const float* coefficient,
    const float* lens, const float* path, const void* delay, const void* chief,
    const float* shadow, const double* ranges, const float* element_x, const float* lut,
    float2* bank, int* errors, int n, int elements, int samples, int classes,
    int stored_classes, int lut_size, int pressure, int echo_tail, int has_ranges,
    double c, double fs, float directivity, float alpha, float slope, float maxpath,
    double kref, int compact_delay, int live_attenuation, const float* attenuation) {
    const int pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= n * elements) return;
    if (live_attenuation) { alpha = attenuation[0]; slope = attenuation[1]; }
    const int s = pair / elements, e = pair % elements;
    const float l = lens[s];
    if (!l) return;
    const float x = q[3*s], y = q[3*s+1], z = q[3*s+2];
    const double dx = (double)x - element_x[e];
    const double re = has_ranges ? ranges[pair] : sqrt(dx*dx + (double)y*y + (double)z*z);
    const double total = (double)path[s] + re;
    const double extra = harmonic_delay(delay,pair,compact_delay)
        + harmonic_delay(chief,s,compact_delay);
    const double centre = has_ranges ? extra : (total/c + extra) * fs * 2 + 6;
    if (!isfinite(centre)) { atomicAdd(errors+1, 1); return; }
    const long long base = (long long)ceil(centre - 3);
    const float d = (float)total, v = slope * d;
    const float loss = expf(-alpha*d + .5f*v*v);
    const float shadow_factor = shadow[s*(elements+1)+e+1];
    float common = l * loss * shadow_factor;
    if (!has_ranges) {
        const float pe = sinc0(directivity * (x-element_x[e]) / (float)re) * (.05f/(float)re);
        common = l * pe * loss * shadow_factor;
    }
    const float pos = fminf(fmaxf(d/maxpath, 0), 1) * (classes-1);
    const int lower = min((int)floorf(pos), classes-2);
    const float up = pos - lower;
    const long long stride = (long long)stored_classes * elements * samples;
    const long long address = ((long long)lower * samples + base) * elements + e;
    float first_values[2] = {0, 0}, second_values[2] = {0, 0};
    for (int quadrature=0; quadrature<2; ++quadrature) {
        float first = 0, second = 0;
        bool active = false;
        if (pressure) {
            const float nx = normal[3*s], ny = normal[3*s+1], nz = normal[3*s+2];
            const double reciprocal_range = 1.0 / re;
            const float ux = (float)(-dx*reciprocal_range);
            const float uy = (float)(-y*reciprocal_range), uz = (float)(-z*reciprocal_range);
            for (int half=0; half<2; ++half) {
                const float w = coefficient[4*s+2*half+quadrature];
                const float wx = amplitude[3*s]*w, wy = amplitude[3*s+1]*w;
                const float wz = amplitude[3*s+2]*w;
                active |= wx != 0 || wy != 0 || wz != 0;
                const float projection = ux*wx + uy*wy + uz*wz;
                const float sign = half == 0 ? 1.f : -1.f;
                const float incoming = (sign*nx)*wx + (sign*ny)*wy + (sign*nz)*wz;
                if ((incoming>0 && projection<0) || (incoming<0 && projection>0)) {
                    const float derivative = common * projection;
                    first += derivative / (float)(kref*re);
                    second += derivative;
                }
            }
        } else {
            const float weighted = amplitude[s] * coefficient[2*s+quadrature];
            active = weighted != 0;
            first = weighted * common;
        }
        if (!active) continue;
        if (base < 0 || base+6 > samples) { atomicAdd(errors, 1); continue; }
        if (!isfinite(first) || !isfinite(second)) { atomicAdd(errors+1, 1); continue; }
        first_values[quadrature] = first;
        second_values[quadrature] = second;
    }
    const bool first_nonzero = first_values[0] != 0 || first_values[1] != 0;
    const bool second_nonzero = second_values[0] != 0 || second_values[1] != 0;
    if (!first_nonzero && !second_nonzero) return;
    if (base+6 > samples-echo_tail) atomicExch(errors+2, 1);
    if (lower+1 >= stored_classes) { atomicExch(errors+3, 1); return; }
    const long long offset = (!pressure && myo[s]) * stride;
    const float2 first = make_float2(first_values[0], first_values[1]);
    const float2 second = make_float2(second_values[0], second_values[1]);
    for (int tap=0; tap<6; ++tap) {
        const float weight = kb((double)(base+tap)-centre, lut, lut_size);
        const long long low = offset + address + (long long)tap * elements;
        const long long high = low + (long long)elements * samples;
        if (first_nonzero) {
            add_harmonic_sample(bank+low, first, (1-up)*weight);
            add_harmonic_sample(bank+high, first, up*weight);
        }
        if (second_nonzero) {
            add_harmonic_sample(bank+low+stride, second, (1-up)*weight);
            add_harmonic_sample(bank+high+stride, second, up*weight);
        }
    }
}

extern "C" __global__ void form_row(
 const float* q,const float* A,const float* L,const unsigned char* myo,const float* W,
 const double* delay,const double* chief_delay,const float* shadow,const float* ex,const float* lut,
 const float* path,const float* txgain,const float* incident,
 float* bank,int* errors,long long n,int E,int j,int first,int R,int samples,int classes,int lutsize,int pressure,int gaussian,
 double c,double fs,float directivity,float alpha,float slope,float maxpath,double kref){
 long long pairs=n*(long long)R;
 for(long long pair=blockIdx.x*(long long)blockDim.x+threadIdx.x;pair<pairs;pair+=(long long)gridDim.x*blockDim.x){
  long long s=pair/R;int r=(int)(pair-s*R),e=first+r;
  float x=q[3*s],y=q[3*s+1],z=q[3*s+2];if(z<=0)continue;
  double dxj=(double)x-ex[j],dxe=(double)x-ex[e],yy=(double)y*y,zz=(double)z*z;
  double rj=sqrt(dxj*dxj+yy+zz),re=sqrt(dxe*dxe+yy+zz);if(!(rj>0&&re>0)){atomicAdd(errors+1,1);continue;}
  double total=(gaussian==1)?(double)path[s]+re:rj+re;
  double extra=delay[s*E+e]+((gaussian==1)?chief_delay[s]:delay[s*E+j]);
  double centre=(total/c+extra)*fs*2+6;long long base=(long long)ceil(centre-3);
  if(!isfinite(centre)){atomicAdd(errors+1,1);continue;}if(base<0||base+6>samples){atomicAdd(errors,1);continue;}
  float pj=(gaussian==1)?txgain[s]:sinc0(directivity*(x-ex[j])/(float)rj)*(.05f/(float)rj);
  float pe=sinc0(directivity*(x-ex[e])/(float)re)*(.05f/(float)re);
  float d=(float)total,v=slope*d,loss=expf(-alpha*d+.5f*v*v);
  float sh=shadow[s*(E+1)]*shadow[s*(E+1)+e+1];
  if(gaussian!=1)sh=shadow[s*(E+1)+j+1]*shadow[s*(E+1)+e+1];
  float common=L[s]*pj*pe*loss*sh;
  float pos=fminf(fmaxf(d/maxpath,0),1)*(classes-1);int lower=min((int)floorf(pos),classes-2);float up=pos-lower;
  float scalar=A[s]*common;float near=0,derivative=0;
  if(pressure){
   float wx=W[3*s],wy=W[3*s+1],wz=W[3*s+2];
   float projection=(float)(-dxe/re)*wx+(float)(-y/re)*wy+(float)(-z/re)*wz;
   float incoming=(gaussian==1)?(incident[3*s]*wx+incident[3*s+1]*wy+incident[3*s+2]*wz):((float)(dxj/rj)*wx+(float)(y/rj)*wy+(float)(z/rj)*wz);
   bool visible=(incoming>0&&projection<0)||(incoming<0&&projection>0);
   derivative=common*(visible?projection:0);near=derivative/(float)(kref*re);
  }
  if(!isfinite(scalar)||!isfinite(near)||!isfinite(derivative)){atomicAdd(errors+1,1);continue;}
  // Zero primals have no deposits; separate adjoints retain their dA/dcontrol.
  if(scalar==0&&near==0&&derivative==0)continue;
  int material=myo[s]?1:0;
  for(int tap=0;tap<6;tap++){
   float weight=kb((double)(base+tap)-centre,lut,lutsize);
   for(int split=0;split<2;split++){
    int cls=lower+split;float factor=(split?up:1-up)*weight;
    long long row=((long long)(material*classes+cls)*R+r)*samples;
    if(pressure!=2)atomicAdd(bank+row+base+tap,scalar*factor);
    if(pressure){
     long long pn=((long long)((pressure==2?0:2)*classes+cls)*R+r)*samples;
     long long pd=((long long)((pressure==2?1:3)*classes+cls)*R+r)*samples;
     atomicAdd(bank+pn+base+tap,near*factor);atomicAdd(bank+pd+base+tap,derivative*factor);
    }
   }
  }
 }
}
extern "C" __global__ void path_grid(const float* q,const float* ex,int n,int E,const unsigned char* grid,
 int nx,int ny,int nz,double ox,double oy,double oz,double spacing,double step,double delta_s,double* output){
 int row=blockIdx.x*blockDim.x+threadIdx.x;if(row>=n*E)return;int s=row/E,e=row%E;
 double o[3]={(double)ex[e],0,0},d[3]={(double)q[3*s]-ex[e],(double)q[3*s+1],(double)q[3*s+2]};
 double origins[3]={ox,oy,oz};int dims[3]={nx,ny,nz};double lo=0,hi=1;
 for(int k=0;k<3;k++){double lower=origins[k],upper=lower+dims[k]*spacing;
  if(d[k]==0){if(o[k]<lower||o[k]>upper){output[row]=0;return;}}
  else{double a=(lower-o[k])/d[k],b=(upper-o[k])/d[k];if(a>b){double t=a;a=b;b=t;}lo=fmax(lo,a);hi=fmin(hi,b);}}
 if(hi<=lo){output[row]=0;return;}double length=sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]);
 int count=max(1,(int)ceil((hi-lo)*length/step));double sum=0;
 for(int i=0;i<count;i++){double t=lo+(hi-lo)*(i+.5)/count;int ix[3];bool inside=true;
  for(int k=0;k<3;k++){ix[k]=(int)floor((o[k]+t*d[k]-origins[k])/spacing);inside&=ix[k]>=0&&ix[k]<dims[k];}
  if(inside&&grid[(ix[0]*ny+ix[1])*nz+ix[2]])sum+=1;}
 output[row]=sum/count*(hi-lo)*length*delta_s;
}

// Adjoint of the actual deposited KB LUT and class interpolation. Comparisons,
// integer bins and visibility are held fixed; casts have the usual real derivative.
__device__ float sinc0_grad(float x){
 if(fabsf(x)<1e-4f)return -3.289868133696453f*x;
 float p=3.14159265358979323846f*x;
 return 3.14159265358979323846f*(p*cosf(p)-sinf(p))/(p*p);
}
__device__ double kb_centre_grad(double delta,const float* lut,int size){
 float x=fabsf((float)delta)*((size-1)/3.0f);int i=(int)x;
 if(i>=size-1)return 0;
 return -(delta>0?1:delta<0?-1:0)*((size-1)/3.0f)*(lut[i+1]-lut[i]);
}
// VJP of form_harmonic_receiver. Its visibility, integer tap window and
// attenuation-class selection are held fixed at the forward values.
extern "C" __global__ void form_harmonic_receiver_backward(
    const float* q, const float* amplitude, const unsigned char* myo,
    const float* normal, const float* coefficient, const float* lens,
    const float* path, const void* delay, const void* chief, const float* shadow,
    const double* ranges, const float* element_x, const float* lut, const float2* grad,
    float* gq, float* ga, float* gw, float* gl, float* gp, void* gd, double* gc,
    float* gs, double* gr, float* ge, unsigned int which,
    int n, int elements, int samples, int classes, int stored_classes,
    int lut_size, int pressure, int echo_tail, int has_ranges, double c, double fs,
    float directivity, float alpha, float slope, float maxpath, double kref, int compact_delay,
    int live_attenuation, const float* attenuation, double* gattenuation) {
    const int pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= n * elements) return;
    if (live_attenuation) { alpha = attenuation[0]; slope = attenuation[1]; }
    const int s = pair / elements, e = pair % elements;
    const float l = lens[s];
    if (!l) return;
    const float x = q[3*s], y = q[3*s+1], z = q[3*s+2];
    const double dx = (double)x - element_x[e];
    const double re = has_ranges ? ranges[pair] : sqrt(dx*dx + (double)y*y + (double)z*z);
    const double total = (double)path[s] + re;
    const double extra = harmonic_delay(delay,pair,compact_delay)
        + harmonic_delay(chief,s,compact_delay);
    const double centre = has_ranges ? extra : (total/c + extra) * fs * 2 + 6;
    if (!isfinite(centre)) return;
    const long long base = (long long)ceil(centre - 3);
    if (base < 0 || base+6 > samples) return;
    const float d = (float)total, v = slope * d;
    const float loss = expf(-alpha*d + .5f*v*v);
    const int shadow_row = s*(elements+1)+e+1;
    const float sh = shadow[shadow_row];
    const float angle = directivity * (x-element_x[e]) / (float)re;
    const float pe = has_ranges ? 1.f : sinc0(angle) * (.05f/(float)re);
    const float common = l * pe * loss * sh;
    const float normalized = d/maxpath;
    const float pos = fminf(fmaxf(normalized, 0), 1) * (classes-1);
    const int lower = min((int)floorf(pos), classes-2);
    if (lower+1 >= stored_classes) return;
    const float up = pos - lower;
    const long long stride = (long long)stored_classes * elements * samples;
    const long long address = ((!pressure && myo[s]) ? stride : 0)
        + ((long long)lower * samples + base) * elements + e;

    float gcommon = 0;
    double gcentre = 0, gup = 0, grange = 0;
    float direction_grad[3] = {0, 0, 0};
    const float direction[3] = {(float)(-dx/re), (float)(-y/re), (float)(-z/re)};
    // Read both quadratures from each complex bank cell together. The tap
    // window, class blend, KB6 weight and time derivative are shared.
    const int channels = pressure ? 2 : 1;
    float2 gvalue[2] = {{0, 0}, {0, 0}};
    float2 gposition[2] = {{0, 0}, {0, 0}};
    double2 gtap_time[2] = {{0, 0}, {0, 0}};
    const long long class_stride = (long long)elements * samples;
    for (int tap=0; tap<6; ++tap) {
        const double delta = (double)(base+tap)-centre;
        const float weight = kb(delta, lut, lut_size);
        const double derivative = kb_centre_grad(delta, lut, lut_size);
        for (int channel=0; channel<channels; ++channel) {
            const long long row = address + (long long)tap * elements + channel*stride;
            const float2 low = grad[row], high = grad[row + class_stride];
            const float mixed_real = (1-up)*low.x + up*high.x;
            const float mixed_imag = (1-up)*low.y + up*high.y;
            gvalue[channel].x += weight*mixed_real;
            gvalue[channel].y += weight*mixed_imag;
            gposition[channel].x += weight*(high.x-low.x);
            gposition[channel].y += weight*(high.y-low.y);
            gtap_time[channel].x += derivative*mixed_real;
            gtap_time[channel].y += derivative*mixed_imag;
        }
    }
    const float2* coefficients = reinterpret_cast<const float2*>(coefficient);
    if (!pressure) {
        const float2 w = coefficients[s];
        const float a = amplitude[s];
        const float value_real = common*a*w.x;
        const float value_imag = common*a*w.y;
        if (which & 2) atomicAdd(ga+s, gvalue[0].x*common*w.x + gvalue[0].y*common*w.y);
        if (which & 4) {
            atomicAdd(gw+2*s, gvalue[0].x*common*a);
            atomicAdd(gw+2*s+1, gvalue[0].y*common*a);
        }
        gcommon = gvalue[0].x*a*w.x + gvalue[0].y*a*w.y;
        gcentre = gtap_time[0].x*value_real + gtap_time[0].y*value_imag;
        gup = (double)(gposition[0].x*value_real) + gposition[0].y*value_imag;
    } else {
        const float near_factor = 1.f/(float)(kref*re);
        const float* a = amplitude+3*s;
        const float projection = direction[0]*a[0]+direction[1]*a[1]+direction[2]*a[2];
        const float incident = normal[3*s]*a[0]+normal[3*s+1]*a[1]+normal[3*s+2]*a[2];
        if ((projection < 0 || projection > 0) && (incident < 0 || incident > 0)) {
            const int half = ((incident > 0) == (projection > 0));
            const int windex = 2*s+half;
            const float2 w = coefficients[windex];
            const float mix_real = gvalue[0].x*near_factor + gvalue[1].x;
            const float mix_imag = gvalue[0].y*near_factor + gvalue[1].y;
            if (which & 4) {
                atomicAdd(gw+2*windex, mix_real*common*projection);
                atomicAdd(gw+2*windex+1, mix_imag*common*projection);
            }
            const float gdir = mix_real*common*w.x + mix_imag*common*w.y;
            for (int axis=0; axis<3; ++axis) {
                if (which & 2) atomicAdd(ga+3*s+axis, gdir*direction[axis]);
                direction_grad[axis] = gdir*a[axis];
            }
            const float value_real = common*projection*w.x;
            const float value_imag = common*projection*w.y;
            gcommon = mix_real*projection*w.x + mix_imag*projection*w.y;
            grange = -((double)gvalue[0].x*value_real*near_factor
                + (double)gvalue[0].y*value_imag*near_factor)/re;
            gcentre = (gtap_time[0].x*near_factor+gtap_time[1].x)*value_real
                + (gtap_time[0].y*near_factor+gtap_time[1].y)*value_imag;
            gup = (double)((gposition[0].x*near_factor+gposition[1].x)*value_real)
                + (gposition[0].y*near_factor+gposition[1].y)*value_imag;
        }
    }

    double gtotal = (double)gcommon*common*(-alpha+slope*v);
    if (normalized > 0 && normalized < 1) gtotal += gup*(classes-1)/maxpath;
    if (!has_ranges) gtotal += gcentre*(2*fs/c);
    grange += gtotal;
    double gx = 0;
    if (!has_ranges) {
        const double angular = gcommon*l*loss*sh * sinc0_grad(angle) * (.05f/(float)re);
        gx += angular*directivity/re;
        grange -= (angular*angle + (double)gcommon*common)/re;
    }
    grange -= ((double)direction_grad[0]*direction[0]
        + (double)direction_grad[1]*direction[1]+(double)direction_grad[2]*direction[2])/re;
    const double gradient_x = gx - direction_grad[0]/re + (has_ranges ? 0 : grange*dx/re);
    if (which & 1) {
        atomicAdd(gq+3*s, (float)gradient_x);
        atomicAdd(gq+3*s+1, (float)((has_ranges ? 0 : grange*y/re)-direction_grad[1]/re));
        atomicAdd(gq+3*s+2, (float)((has_ranges ? 0 : grange*z/re)-direction_grad[2]/re));
    }
    if (which & 8) atomicAdd(gl+s, gcommon*pe*loss*sh);
    if (which & 16) atomicAdd(gp+s, (float)gtotal);
    const double gtime = gcentre*(has_ranges ? 1 : 2*fs);
    if (which & 32) {
        if (compact_delay) ((float*)gd)[pair] = (float)gtime;
        else ((double*)gd)[pair] = gtime;
    }
    if (which & 64) atomicAdd(gc+s, gtime);
    if (which & 128) gs[shadow_row] = gcommon*l*pe*loss;
    if (has_ranges && (which & 256)) gr[pair] = grange;
    if (which & 512) atomicAdd(ge+e, (float)-gradient_x);
    if (which & 1024) {
        const double gexponent = (double)gcommon * common;
        double ga = -gexponent * d;
        double gslope = gexponent * v * d;
        // Reduce full warps before touching the two scalar outputs.
        if (__activemask() == 0xffffffffu) {
            for (int shift=16; shift>0; shift>>=1) {
                ga += __shfl_down_sync(0xffffffffu, ga, shift);
                gslope += __shfl_down_sync(0xffffffffu, gslope, shift);
            }
            if (threadIdx.x % 32) return;
        }
        atomicAdd(gattenuation, ga);
        atomicAdd(gattenuation+1, gslope);
    }
}

extern "C" __global__ void form_row_backward(
 const float* q,const float* A,const float* L,const unsigned char* myo,const float* W,
 const double* delay,const double* chief_delay,const float* shadow,const float* ex,const float* lut,
 const float* path,const float* txgain,const float* incident,const float* bank_grad,
 float* gq,float* gA,float* gL,float* gW,double* gdelay,double* gchief,
 float* gshadow,float* gex,float* gpath,float* ggain,float* gincident,double* gconstants,
 long long n,int E,int j,int first,int R,int samples,int classes,int lutsize,int pressure,int gaussian,
 double c,double fs,float directivity,float alpha,float slope,float maxpath,double kref,unsigned int gradmask){
 long long pairs=n*(long long)R;
 double galpha=0,gslope=0;
 for(long long pair=blockIdx.x*(long long)blockDim.x+threadIdx.x;pair<pairs;pair+=(long long)gridDim.x*blockDim.x){
  long long s=pair/R;int r=(int)(pair-s*R),e=first+r;
  float x=q[3*s],y=q[3*s+1],z=q[3*s+2];if(z<=0)continue;
  double dxj=(double)x-ex[j],dxe=(double)x-ex[e],yy=(double)y*y,zz=(double)z*z;
  double rj=sqrt(dxj*dxj+yy+zz),re=sqrt(dxe*dxe+yy+zz);
  if(!(rj>0&&re>0))continue;
  double total=(gaussian==1)?(double)path[s]+re:rj+re;
  double extra=delay[s*E+e]+((gaussian==1)?chief_delay[s]:delay[s*E+j]);
  double centre=(total/c+extra)*fs*2+6;long long base=(long long)ceil(centre-3);
  if(!isfinite(centre)||base<0||base+6>samples)continue;
  float pj=(gaussian==1)?txgain[s]:sinc0(directivity*(x-ex[j])/(float)rj)*(.05f/(float)rj);
  float pe=sinc0(directivity*(x-ex[e])/(float)re)*(.05f/(float)re);
  float d=(float)total,v=slope*d,loss=expf(-alpha*d+.5f*v*v);
  int sj=(gaussian==1)?0:j+1,se=e+1;
  float shj=shadow[s*(E+1)+sj],she=shadow[s*(E+1)+se],sh=shj*she;
  float common=L[s]*pj*pe*loss*sh;
  float pos=fminf(fmaxf(d/maxpath,0),1)*(classes-1);int lower=min((int)floorf(pos),classes-2);float up=pos-lower;
  float scalar=A[s]*common,near=0,derivative=0,projection=0;bool visible=false;
  if(pressure){
   float wx=W[3*s],wy=W[3*s+1],wz=W[3*s+2];
   projection=(float)(-dxe/re)*wx+(float)(-y/re)*wy+(float)(-z/re)*wz;
   float incoming=(gaussian==1)?(incident[3*s]*wx+incident[3*s+1]*wy+incident[3*s+2]*wz):((float)(dxj/rj)*wx+(float)(y/rj)*wy+(float)(z/rj)*wz);
   visible=(incoming>0&&projection<0)||(incoming<0&&projection>0);
   derivative=common*(visible?projection:0);near=derivative/(float)(kref*re);
  }
  double gs=0,gn=0,gv=0,gup=0,gcentre=0;
  int material=myo[s]?1:0;
  for(int tap=0;tap<6;tap++){
   double delta=(double)(base+tap)-centre;float weight=kb(delta,lut,lutsize);
   for(int split=0;split<2;split++){
    int cls=lower+split;float splitw=split?up:1-up,factor=splitw*weight;
    long long row=((long long)(material*classes+cls)*R+r)*samples+base+tap;
    double bs=pressure==2?0:bank_grad[row],bn=0,bv=0;
    if(pressure){
     bn=bank_grad[((long long)((pressure==2?0:2)*classes+cls)*R+r)*samples+base+tap];
     bv=bank_grad[((long long)((pressure==2?1:3)*classes+cls)*R+r)*samples+base+tap];
    }
    gs+=bs*factor;gn+=bn*factor;gv+=bv*factor;
    double gf=bs*scalar+bn*near+bv*derivative;
    gup+=gf*(split?1:-1)*weight;
    gcentre+=gf*splitw*kb_centre_grad(delta,lut,lutsize);
   }
  }
  double grj=0,gre=0,gx=0,gy=0,gz=0,gxj=0,gxe=0;
  double gp=visible?(gv+gn/(float)(kref*re))*common:0;
  double gc=gs*A[s]+(visible?(gv+gn/(float)(kref*re))*projection:0);
  if(gradmask&(1u<<13)){galpha-=gc*common*d;gslope+=gc*common*slope*d*d;}
  gre-=gn*near/re;
  if(pressure){
   if(gradmask&(1u<<4)){atomicAdd(gW+3*s,(float)(-dxe/re*gp));atomicAdd(gW+3*s+1,(float)(-y/re*gp));atomicAdd(gW+3*s+2,(float)(-z/re*gp));}
   gx-=gp*W[3*s]/re;gy-=gp*W[3*s+1]/re;gz-=gp*W[3*s+2]/re;
   gxe+=gp*W[3*s]/re;gre-=gp*projection/re;
  }
  if(gradmask&(1u<<1))atomicAdd(gA+s,(float)(gs*common));
  if(gradmask&(1u<<2))atomicAdd(gL+s,(float)(gc*pj*pe*loss*sh));
  double gpj=gc*L[s]*pe*loss*sh,gpe=gc*L[s]*pj*loss*sh;
  double gsh=gc*L[s]*pj*pe*loss;
  if(gradmask&(1u<<7)){
   atomicAdd(gshadow+s*(E+1)+sj,(float)(gsh*she));
   atomicAdd(gshadow+s*(E+1)+se,(float)(gsh*shj));
  }
  double gt=gc*L[s]*pj*pe*sh*loss*(-alpha+slope*slope*d)+gcentre*fs*2/c;
  if(d>0&&d<maxpath)gt+=gup*(classes-1)/maxpath;
  if(gradmask&(1u<<5))atomicAdd(gdelay+s*E+e,gcentre*fs*2);
  if(gaussian==1){
   if(gradmask&(1u<<6))atomicAdd(gchief+s,gcentre*fs*2);
   if(gradmask&(1u<<10))atomicAdd(gpath+s,(float)gt);
   if(gradmask&(1u<<11))atomicAdd(ggain+s,(float)gpj);
  }
  else{if(gradmask&(1u<<5))atomicAdd(gdelay+s*E+j,gcentre*fs*2);grj+=gt;}
  gre+=gt;
  float te=directivity*(x-ex[e])/(float)re;
  double dxe_port=gpe*sinc0_grad(te)*directivity*.05/((float)re*(float)re);
  gx+=dxe_port;gxe-=dxe_port;
  gre+=gpe*.05*(-sinc0_grad(te)*te-sinc0(te))/((float)re*(float)re);
  if(gaussian!=1){
   float tj=directivity*(x-ex[j])/(float)rj;
   double dxj_port=gpj*sinc0_grad(tj)*directivity*.05/((float)rj*(float)rj);
   gx+=dxj_port;gxj-=dxj_port;
   grj+=gpj*.05*(-sinc0_grad(tj)*tj-sinc0(tj))/((float)rj*(float)rj);
  }
  gx+=grj*dxj/rj+gre*dxe/re;gy+=grj*y/rj+gre*y/re;gz+=grj*z/rj+gre*z/re;
  gxj-=grj*dxj/rj;gxe-=gre*dxe/re;
  if(gradmask&(1u<<0)){atomicAdd(gq+3*s,(float)gx);atomicAdd(gq+3*s+1,(float)gy);atomicAdd(gq+3*s+2,(float)gz);}
  if(gradmask&(1u<<8)){atomicAdd(gex+j,(float)gxj);atomicAdd(gex+e,(float)gxe);}
 }
 // Global material constants receive one update per block, avoiding a global
 // scalar atomic for every source-element pair. All lanes participate even
 // when their geometry/visibility branches skipped every pair.
 if(gradmask&(1u<<13)){
  __shared__ double alpha_block[256],slope_block[256];
  int lane=threadIdx.x;
  alpha_block[lane]=galpha;slope_block[lane]=gslope;
  __syncthreads();
  for(int stride=blockDim.x/2;stride>0;stride/=2){
   if(lane<stride){alpha_block[lane]+=alpha_block[lane+stride];slope_block[lane]+=slope_block[lane+stride];}
   __syncthreads();
  }
  if(lane==0){atomicAdd(gconstants+2,alpha_block[0]);atomicAdd(gconstants+3,slope_block[0]);}
 }
}
