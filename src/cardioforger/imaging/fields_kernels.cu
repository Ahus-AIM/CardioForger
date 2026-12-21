// Unchanged float64 Fourier field and local anisotropy equations.
// Each point keeps only two feature sums; no N x M weights, phases or cosines.
extern "C" __global__ void fourier_field(
    const double* points, const double* omega, const double* phase,
    const double* axis, const double* outer, long long n, int count,
    int kind, double stretch, double scale, double* output) {
    const int lane=threadIdx.x&31;
    for (long long p=(long long)blockIdx.x*4+threadIdx.x/32;
         p<n; p+=(long long)gridDim.x*4) {
        const double x=points[3*p], y=points[3*p+1], z=points[3*p+2];
        // Named scalars avoid dynamically indexed local arrays in the compiled kernel.
        const double u=kind==1 ? axis[3*p] : 0;
        const double v=kind==1 ? axis[3*p+1] : 0;
        const double w=kind==1 ? axis[3*p+2] : 0;
        const double a00=kind==2 ? axis[9*p] : u*u;
        const double a01=kind==2 ? axis[9*p+1] : u*v;
        const double a02=kind==2 ? axis[9*p+2] : u*w;
        const double a10=kind==2 ? axis[9*p+3] : v*u;
        const double a11=kind==2 ? axis[9*p+4] : v*v;
        const double a12=kind==2 ? axis[9*p+5] : v*w;
        const double a20=kind==2 ? axis[9*p+6] : w*u;
        const double a21=kind==2 ? axis[9*p+7] : w*v;
        const double a22=kind==2 ? axis[9*p+8] : w*w;
        double value=0, square=0;
        for (int k=lane;k<count;k+=32) {
            double weight=1;
            if (kind!=0) {
                double quadratic=a00*outer[9*k];
                quadratic+=a01*outer[9*k+1];
                quadratic+=a02*outer[9*k+2];
                quadratic+=a10*outer[9*k+3];
                quadratic+=a11*outer[9*k+4];
                quadratic+=a12*outer[9*k+5];
                quadratic+=a20*outer[9*k+6];
                quadratic+=a21*outer[9*k+7];
                quadratic+=a22*outer[9*k+8];
                weight=exp(-stretch*quadratic);
            }
            double angle=((x*omega[3*k]+y*omega[3*k+1])+z*omega[3*k+2])+phase[k];
            value+=weight*cos(angle);
            square+=weight*weight;
        }
        #pragma unroll
        for (int step=16;step>0;step/=2) {
            value+=__shfl_down_sync(0xffffffff,value,step);
            square+=__shfl_down_sync(0xffffffff,square,step);
        }
        if (lane==0) {
            const double norm=kind==0 ? 1.0 : fmax(sqrt(square/count),1e-300);
            output[p]=scale*value/norm;
        }
    }
}
