// Retain the first nearest triangle, then apply its interpolated outward normal
// and free-rim predicate. A farther triangle cannot establish wall membership.
extern "C" __global__ void wall_contains(
    const double* points, const double* triangles, const double* normals,
    const bool* rims, const double* bounds, bool* out,
    long long count, int faces, double band) {
    for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x; i<count;
        i+=(long long)blockDim.x*gridDim.x) {
        const double* p=points+3*i;
        double best=band*band;
        bool found=false, inside=false;
        for(int j=0;j<faces;j++) {
            const double* box=bounds+6LL*j;
            bool candidate=true;
            for(int k=0;k<3;k++) {
                // Slack covers rounding in reconstruction of the closest point.
                double pad=band+64.0*2.220446049250313e-16*
                    (fmax(fabs(box[k]),fabs(box[k+3]))+band+1.0);
                candidate &= p[k]>=box[k]-pad && p[k]<=box[k+3]+pad;
            }
            if(!candidate)continue;
            const double* tri=triangles+9LL*j;
            double bary[3], delta[3], outward[3];
            closest(p,tri,tri+3,tri+6,bary);
            for(int k=0;k<3;k++)
                delta[k]=p[k]-((bary[0]*tri[k]+bary[2]*tri[6+k])+bary[1]*tri[3+k]);
            double distance=dot3(delta,delta);
            if(!(distance<best || (!found && distance==best)))continue;
            found=true;
            best=distance;
            const double* n=normals+9LL*j;
            bool rim=false;
            for(int k=0;k<3;k++) {
                outward[k]=(bary[0]*n[k]+bary[2]*n[6+k])+bary[1]*n[3+k];
                rim |= bary[k]<=0 && rims[3LL*j+k];
            }
            inside=dot3(delta,outward)<=0 && !rim;
        }
        out[i]=inside;
    }
}
