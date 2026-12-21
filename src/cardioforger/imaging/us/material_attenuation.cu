// FP32 ownership traversal, with FP64 only for numerically ambiguous voxel faces.
// MATERIAL_REFERENCE keeps the independent original CUDA arithmetic for checks.
constexpr float FLOAT_EPSILON = 0x1p-23f;
constexpr float FLOAT_MIN_NORMAL = 0x1p-126f;
// FP32 attenuation sums failed the existing final-factor tolerance on actual
// anatomy. Keep those sums FP64; traversal and normal-range build-up stay FP32.
using Accum = double;

__device__ void segment(Accum a1, Accum a2, Accum length,
                       Accum &A1, Accum &A2, Accum &B
#ifdef MATERIAL_LENGTH_DERIVATIVE
                       , Accum fraction, Accum &derivative
#endif
                       ) {
    Accum d = a2 - Accum(2)*a1;
#ifndef MATERIAL_REFERENCE
    // Ordinary build-up can use FP32. Preserve the wider physical dynamic range
    // for unusually large negative D or accumulated B without clipping.
    float fd=float(d), fl=float(length), fb=float(B);
    if (fabsf(fd*fl)<40.0f && B<1e20 && B>=0.0) {
        float u=fd*fl;
        float factor=expf(-u);
        float phi=fabsf(u)<1e-4f ? fl*(1.0f-u*0.5f+u*u/6.0f)
                                      : -expm1f(-u)/fd;
#ifdef MATERIAL_LENGTH_DERIVATIVE
        float phi_prime=fabsf(u)<1e-4f ? 1.0f-u+0.5f*u*u : factor;
        derivative=double(float(derivative)*factor
            + float(fraction)*(phi_prime-fd*fb*factor));
#endif
        B=double(fb*factor+phi);
    } else
#endif
    {
    Accum factor = exp(-d*length);
    Accum phi = d == Accum(0) ? length : -expm1(-d*length)/d;
#ifdef MATERIAL_LENGTH_DERIVATIVE
    derivative=derivative*factor + fraction*factor*(1-d*B);
#endif
    B = B*factor + phi;
    }
    A1 += a1*length;
    A2 += a2*length;
}

__device__ bool face_ambiguous(float value, float error) {
    return fabsf(value - roundf(value)) <= error;
}

__device__ unsigned long long coefficient_bits(double value) {
    unsigned long long bits=(unsigned long long)__double_as_longlong(value);
    // Finite equal coefficients have equal bits, except signed zero. Compare
    // labels of equal laws using integer operations, not FP64 units per midpoint.
    return (bits & 0x7fffffffffffffffULL)==0 ? 0 : bits;
}

#ifdef MATERIAL_COEFFICIENT_ADJOINT
__device__ void coefficient_segment(
    int part, Accum a1, Accum a2, Accum length, Accum g1, Accum g2, Accum gb,
    Accum &remaining, Accum &suffix, Accum &B, double *grad) {
    Accum d=a2-2*a1, u=d*length;
    Accum decay=expm1(-u);
    Accum factor=u<4 ? 1+decay : exp(-u);
    Accum tail=remaining-u;
    // Carry the attenuation of the unprocessed suffix down the ray. Recover
    // directly from the optical depth outside the normal finite range.
    if (fabs(remaining)<40 && fabs(tail)<40 && fabs(u)<4)
        suffix/=factor;
    else
        suffix=exp(-tail);
    remaining=tail;
    if(part>=0) {
        // d/d(d) integral_0^length exp(-d*t) dt, evaluated at a stable zero limit.
        Accum local=fabs(u)<1e-4
            ? length*length*(-0.5+u/3-u*u/8)
            : (length*factor+decay/d)/d;
        Accum gradient=gb*suffix*(local-length*factor*B);
        atomicAdd(grad+2*part, g1*length-2*gradient);
        atomicAdd(grad+2*part+1, g2*length+gradient);
    }
    // This prefix is separate from the forward coalescing. Adjacent labels
    // with equal coefficients still receive separate table derivatives.
    B=B*factor+(d==0 ? length : -decay/d);
}
#endif

#ifdef MATERIAL_COMPACT_ENVIRONMENT
using EnvironmentID = short;
#else
using EnvironmentID = int;
#endif

extern "C" __global__ void material_rays(
    const double *q, const double *ex, int N, int E,
    const int *native, int nx, int ny, int nz,
    double ox, double oy, double oz, double spacing,
    const EnvironmentID *environment, int sx, int sy, int sz,
    const double *affine, const double *alpha, int K, int fallback,
    double ref1, double ref2, double step, double *out
#ifdef MATERIAL_COEFFICIENT_ADJOINT
    , const double *integrated1, const double *integrated2,
    const double *g1, const double *g2, const double *gb, double *grad_coefficients
#endif
    ) {
    long row = (long)blockIdx.x*blockDim.x + threadIdx.x;
    long size = (long)N*(E+1);
    if(row >= size) return;
    int i = row/(E+1), j = row%(E+1);
    double x = j == 0 ? 0.0 : ex[j-1];
    double dx=q[3*i]-x, dy=q[3*i+1], dz=q[3*i+2];
    // One FP64 length/count per ray preserves ceil() at path-step boundaries.
    double L=sqrt(dx*dx+dy*dy+dz*dz);
    int steps=max(1,(int)ceil(L/step));
    Accum ds=Accum(L/steps), A1=0, A2=0, B=0;
    Accum old1=Accum(ref1), old2=Accum(ref2);
    int run=0;
#ifdef MATERIAL_COEFFICIENT_ADJOINT
    int old_part=-1, part_run=0;
    Accum part_a1=ref1, part_a2=ref2, prefix_b=0;
    Accum remaining=integrated2[row]-2*integrated1[row];
    Accum suffix=fabs(remaining)<40 ? exp(-remaining) : 0;
#endif
#ifdef MATERIAL_LENGTH_DERIVATIVE
    Accum derivative=0;
#endif
#ifndef MATERIAL_REFERENCE
    float fx=float(x), fdx=float(dx), fdy=float(dy), fdz=float(dz);
    // Hoist invariant divisions. The existing ambiguity envelope covers the
    // reciprocal/multiply rounding; the exact FP64 midpoint remains the tie path.
    float scale=float(spacing), inv_scale=1.0f/scale;
    float inv_steps=1.0f/float(steps);
    float low[3]={float(ox),float(oy),float(oz)};
    // Conservative absolute forward-error bounds include casts/interpolation.
    float coordinate_error[3]={
        16*FLOAT_EPSILON*(fabsf(fx)+fabsf(fdx))+FLOAT_MIN_NORMAL,
        16*FLOAT_EPSILON*fabsf(fdy)+FLOAT_MIN_NORMAL,
        16*FLOAT_EPSILON*fabsf(fdz)+FLOAT_MIN_NORMAL};
    float affine32[12], affine_error[3];
    for(int a=0;a<3;++a) {
        for(int j=0;j<4;++j) affine32[4*a+j]=float(affine[4*a+j]);
        affine_error[a]=0;
        for(int j=0;j<3;++j)
            affine_error[a]+=fabsf(affine32[4*a+j])*coordinate_error[j];
    }
#endif
    for(int k=0;k<steps;++k) {
        int ix,iy,iz;
#ifdef MATERIAL_REFERENCE
        double t=(k+0.5)/steps;
        double px=x+t*dx, py=t*dy, pz=t*dz;
        ix=(int)floor((px-ox)/spacing);
        iy=(int)floor((py-oy)/spacing);
        iz=(int)floor((pz-oz)/spacing);
#else
        float ft=(float(k)+0.5f)*inv_steps;
        float p[3]={fx+ft*fdx,ft*fdy,ft*fdz};
        int voxel[3];
        bool ambiguous=false;
        for(int axis=0;axis<3;++axis) {
            float v=(p[axis]-low[axis])*inv_scale;
            float error=coordinate_error[axis]*inv_scale
                +8*FLOAT_EPSILON*((fabsf(p[axis])+fabsf(low[axis]))/scale+1);
            voxel[axis]=(int)floorf(v);
            ambiguous |= face_ambiguous(v,error);
        }
        if(ambiguous) {
            double t=(k+0.5)/steps;
            voxel[0]=(int)floor((x+t*dx-ox)/spacing);
            voxel[1]=(int)floor((t*dy-oy)/spacing);
            voxel[2]=(int)floor((t*dz-oz)/spacing);
        }
        ix=voxel[0];iy=voxel[1];iz=voxel[2];
#endif
        int part=-1;
        if(ix>=0 && ix<nx && iy>=0 && iy<ny && iz>=0 && iz<nz) {
            part=native[((long)ix*ny+iy)*nz+iz];
        } else {
#ifdef MATERIAL_REFERENCE
            ix=(int)floor(affine[0]*px+affine[1]*py+affine[2]*pz+affine[3]);
            iy=(int)floor(affine[4]*px+affine[5]*py+affine[6]*pz+affine[7]);
            iz=(int)floor(affine[8]*px+affine[9]*py+affine[10]*pz+affine[11]);
#else
            ambiguous=false;
            for(int axis=0;axis<3;++axis) {
                const float *a=affine32+4*axis;
                float terms[3]={a[0]*p[0],a[1]*p[1],a[2]*p[2]};
                float v=terms[0]+terms[1]+terms[2]+a[3];
                float error=32*FLOAT_EPSILON*(fabsf(terms[0])+fabsf(terms[1])
                    +fabsf(terms[2])+fabsf(a[3])+1)+affine_error[axis];
                voxel[axis]=(int)floorf(v);
                ambiguous |= face_ambiguous(v,error);
            }
            if(ambiguous) {
                double t=(k+0.5)/steps;
                double exact[3]={x+t*dx,t*dy,t*dz};
                for(int axis=0;axis<3;++axis) {
                    const double *a=affine+4*axis;
                    voxel[axis]=(int)floor(a[0]*exact[0]+a[1]*exact[1]
                                          +a[2]*exact[2]+a[3]);
                }
            }
            ix=voxel[0];iy=voxel[1];iz=voxel[2];
#endif
            if(ix>=0 && ix<sx && iy>=0 && iy<sy && iz>=0 && iz<sz)
                part=environment[((long)ix*sy+iy)*sz+iz];
        }
        Accum a1=Accum(ref1),a2=Accum(ref2);
        if (fallback >= 0 && (part < 0 || part >= fallback)) part = fallback;
        if(part>=0 && part<K) {a1=Accum(alpha[2*part]);a2=Accum(alpha[2*part+1]);}
#ifdef MATERIAL_COEFFICIENT_ADJOINT
        else part=-1;
        if(part_run && part!=old_part) {
            coefficient_segment(old_part,part_a1,part_a2,part_run*ds,g1[row],g2[row],gb[row],
                remaining,suffix,prefix_b,grad_coefficients);
            part_run=0;
        }
        old_part=part;part_a1=a1;part_a2=a2;++part_run;
#endif
#ifdef MATERIAL_REFERENCE
        bool changed=a1!=old1 || a2!=old2;
#else
        bool changed=coefficient_bits(a1)!=coefficient_bits(old1)
                  || coefficient_bits(a2)!=coefficient_bits(old2);
#endif
        if(run && changed) {
            segment(old1,old2,Accum(run)*ds,A1,A2,B
#ifdef MATERIAL_LENGTH_DERIVATIVE
                    , Accum(run)/steps, derivative
#endif
                    );
            run=0;
        }
        old1=a1;old2=a2;++run;
    }
#ifdef MATERIAL_COEFFICIENT_ADJOINT
    coefficient_segment(old_part,part_a1,part_a2,part_run*ds,g1[row],g2[row],gb[row],
        remaining,suffix,prefix_b,grad_coefficients);
#endif
    if(run) segment(old1,old2,Accum(run)*ds,A1,A2,B
#ifdef MATERIAL_LENGTH_DERIVATIVE
                   , Accum(run)/steps, derivative
#endif
                   );
#ifdef MATERIAL_LENGTH_DERIVATIVE
    out[row]=L>0 ? A1/L : 0;
    out[size+row]=L>0 ? A2/L : 0;
    out[2*size+row]=derivative;
    out[3*size+row]=L;
#else
    out[row]=double(A1);out[size+row]=double(A2);
    out[2*size+row]=double(B);out[3*size+row]=L;
#endif
}
