// Sum modulo two is XOR of the least significant bits. No integer overflow,
// long prefix buffers, remainder volume, or conversion pass is needed.
extern "C" __global__ void cavity_prefix(
    const int* count, int nx, long long columns, bool* parity) {
    for(long long col=(long long)blockIdx.x*blockDim.x+threadIdx.x;col<columns;
        col+=(long long)gridDim.x*blockDim.x) {
        bool odd=false;
        for(int x=0;x<nx;++x) {
            long long index=(long long)x*columns+col;
            odd ^= (count[index]&1)!=0;
            parity[index]=odd;
        }
    }
}

// Boolean box erosion need only be evaluated at voxels of a converted label.
// Occupancy is immutable: adjacent labels and earlier conversions cannot alter
// the joint region or create read/write races in the neighbourhood query.
extern "C" __global__ void convert_proxy_labels(
    const bool* proxy, int* part, const int* bands, int count,
    int nx, int ny, int nz, int offset) {
    long long n = (long long)nx * ny * nz;
    for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x; i<n;
        i+=(long long)gridDim.x*blockDim.x) {
        int label=part[i], r=-1;
        for(int j=0; j<count; ++j)
            if(label==bands[2*j]) {r=bands[2*j+1]; break;}
        if(r<0) continue;
        int z=i%nz, y=(i/nz)%ny, x=i/((long long)ny*nz);
        bool interior=x>=r && x<nx-r && y>=r && y<ny-r && z>=r && z<nz-r;
        for(int dx=-r; dx<=r && interior; ++dx)
            for(int dy=-r; dy<=r && interior; ++dy)
                for(int dz=-r; dz<=r; ++dz)
                    if(!proxy[i+((long long)dx*ny+dy)*nz+dz]) {interior=false;break;}
        if(interior) part[i]=offset+label;
    }
}

// Match the reference's separately rounded float64 centre/subtraction and
// float32 conversion. Barycentric products and their reduction stay in Torch.
extern "C" __global__ void tet_relative(
    const long long* first, const double* corner, long long n,
    int by, int bz, long long per, double spacing, float* relative) {
    for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;i<n;
        i+=(long long)gridDim.x*blockDim.x) {
        long long e=i/per,o=i%per;
        long long x=first[3*e]+o/((long long)by*bz);
        long long y=first[3*e+1]+(o/bz)%by;
        long long z=first[3*e+2]+o%bz;
        relative[3*i]=float((double(x)+0.5)*spacing-corner[3*e]);
        relative[3*i+1]=float((double(y)+0.5)*spacing-corner[3*e+1]);
        relative[3*i+2]=float((double(z)+0.5)*spacing-corner[3*e+2]);
    }
}

// Shared predicate/scatter keeps the original Torch barycentric inputs and ties.
__device__ __forceinline__ long long tet_scatter_row(
    const long long* first, const long long* last, const float* bary, const float* lam0,
    const int* labels, const bool* tracked, long long i, long long per,
    long long bs0, long long bs1, long long bs2, int by, int bz, int ny, int nz,
    float tolerance, int* part) {
    long long e=i/per,o=i%per;
    long long x=first[3*e]+o/((long long)by*bz);
    long long y=first[3*e+1]+(o/bz)%by;
    long long z=first[3*e+2]+o%bz;
    if(x>last[3*e] || y>last[3*e+1] || z>last[3*e+2]) return -1;
    long long b=e*bs0+o*bs1;
    if(!(bary[b]>=-tolerance && bary[b+bs2]>=-tolerance &&
         bary[b+2*bs2]>=-tolerance && lam0[i]>=-tolerance)) return -1;
    long long voxel=(x*ny+y)*nz+z;
    atomicMax(part+voxel,labels[e]);
    return tracked && tracked[e] ? voxel : -1;
}
extern "C" __global__ void tet_scatter(
    const long long* first, const long long* last, const float* bary, const float* lam0,
    const int* labels, const bool* tracked, long long n, long long per,
    long long bs0, long long bs1, long long bs2, int by, int bz, int ny, int nz,
    float tolerance, int* part, long long* hit) {
    for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;i<n;
        i+=(long long)gridDim.x*blockDim.x) {
        long long value=tet_scatter_row(first,last,bary,lam0,labels,tracked,i,per,
            bs0,bs1,bs2,by,bz,ny,nz,tolerance,part);
        if(hit)hit[i]=value;
    }
}
// Every lane reaches the ballot, including lanes beyond a final partial word.
extern "C" __global__ void tet_scatter_bits(
    const long long* first, const long long* last, const float* bary, const float* lam0,
    const int* labels, const bool* tracked, long long n, long long per,
    long long bs0, long long bs1, long long bs2, int by, int bz, int ny, int nz,
    float tolerance, int* part, unsigned* masks, int* count) {
    for(long long base=(long long)blockIdx.x*blockDim.x;base<n;
        base+=(long long)gridDim.x*blockDim.x) {
        long long i=base+threadIdx.x;
        bool hit=false;
        if(i<n)hit=tet_scatter_row(first,last,bary,lam0,labels,tracked,i,per,
            bs0,bs1,bs2,by,bz,ny,nz,tolerance,part)>=0;
        unsigned bits=__ballot_sync(0xffffffff,hit);
        if((threadIdx.x&31)==0 && i<n) {
            masks[i/32]=bits;
            if(bits)atomicAdd(count,__popc(bits));
        }
    }
}
// One launch decodes every chunk; output order is immaterial to the caller's
// sorted voxel/max-element reduction. Each chunk owns a disjoint output range.
extern "C" __global__ void tet_unpack_bits(
    const unsigned* masks, const long long* table, const long long* ends,
    int* counters, int jobs, int ny, int nz, long long* voxel, long long* element) {
    for(int job=blockIdx.x;job<jobs;job+=gridDim.x) {
        const long long* row=table+8*job;
        long long offset=row[0],words=row[1],per=row[2];
        const long long* first=(const long long*)row[3];
        const long long* elements=(const long long*)row[4];
        int by=(int)row[5],bz=(int)row[6];
        long long output=job ? ends[job-1] : 0;
        for(long long word=(long long)blockIdx.y*blockDim.x+threadIdx.x;word<words;
            word+=(long long)gridDim.y*blockDim.x) {
            unsigned bits=masks[offset+word];
            if(!bits)continue;
            int start=atomicAdd(counters+job,__popc(bits));
            while(bits) {
                int bit=__ffs(bits)-1;bits&=bits-1;
                long long i=word*32+bit,e=i/per,o=i%per;
                long long x=first[3*e]+o/((long long)by*bz);
                long long y=first[3*e+1]+(o/bz)%by;
                long long z=first[3*e+2]+o%bz;
                voxel[output+start]=(x*ny+y)*nz+z;
                element[output+start]=elements[e];++start;
            }
        }
    }
}
