// SPDX-License-Identifier: GPL-3.0-only
// Refitted bounding boxes prune an exact search for the closest triangle
// feature. The reference tree affects traversal cost only.
struct V3 {
    double x, y, z;
    __device__ V3 operator+(V3 b) const { return {x+b.x,y+b.y,z+b.z}; }
    __device__ V3 operator-(V3 b) const { return {x-b.x,y-b.y,z-b.z}; }
    __device__ V3 operator*(double a) const { return {x*a,y*a,z*a}; }
};

__device__ double dot3(V3 a, V3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
__device__ V3 load3(const double* x, long long i) { return {x[3*i],x[3*i+1],x[3*i+2]}; }
__device__ double infinite_distance() { return __longlong_as_double(0x7ff0000000000000LL); }

extern "C" __global__ void refit_sliding_contact(
    int count, const double* x, const long long* slave, const int* tree,
    const int* leaves, const int* face_order, int* arrivals, volatile double* bounds
) {
    const int q = blockIdx.x*blockDim.x+threadIdx.x;
    if (q >= count) return;
    int node = leaves[q];
    const double inf = infinite_distance();
    double lo[3] = {inf,inf,inf};
    double hi[3] = {-inf,-inf,-inf};
    for (int k=tree[5*node+3]; k<tree[5*node+4]; ++k) {
        const long long* face = slave + 3LL*face_order[k];
        for (int n=0; n<3; ++n) {
            const double* position = x + 3*face[n];
            for (int axis=0; axis<3; ++axis) {
                lo[axis] = fmin(lo[axis], position[axis]);
                hi[axis] = fmax(hi[axis], position[axis]);
            }
        }
    }
    while (true) {
        for (int axis=0; axis<3; ++axis) {
            bounds[6*node+axis] = lo[axis];
            bounds[6*node+axis+3] = hi[axis];
        }
        const int parent = tree[5*node];
        if (parent < 0) return;
        // Publish a child before the second arrival reduces both child boxes.
        __threadfence();
        if (atomicAdd(arrivals+parent, 1) == 0) return;
        const int left = tree[5*parent+1];
        const int right = tree[5*left+2];
        for (int axis=0; axis<3; ++axis) {
            lo[axis] = fmin(bounds[6*left+axis], bounds[6*right+axis]);
            hi[axis] = fmax(bounds[6*left+axis+3], bounds[6*right+axis+3]);
        }
        node = parent;
    }
}

__device__ double point_distance2(V3 p, V3 q) {
    V3 v = p-q;
    return dot3(v,v);
}

__device__ double triangle_distance2(const double* x, const long long* face, V3 p) {
    const V3 a=load3(x,face[0]), b=load3(x,face[1]), c=load3(x,face[2]);
    const V3 ab=b-a, ac=c-a, ap=p-a;
    const double d1=dot3(ab,ap), d2=dot3(ac,ap);
    if (d1<=0 && d2<=0) return point_distance2(p,a);

    const V3 bp=p-b;
    const double d3=dot3(ab,bp), d4=dot3(ac,bp);
    if (d3>=0 && d4<=d3) return point_distance2(p,b);
    const double vc=d1*d4-d3*d2;
    if (vc<=0 && d1>=0 && d3<=0)
        return point_distance2(p,a+ab*(d1/(d1-d3)));

    const V3 cp=p-c;
    const double d5=dot3(ab,cp), d6=dot3(ac,cp);
    if (d6>=0 && d5<=d6) return point_distance2(p,c);
    const double vb=d5*d2-d1*d6;
    if (vb<=0 && d2>=0 && d6<=0)
        return point_distance2(p,a+ac*(d2/(d2-d6)));

    const double va=d3*d6-d5*d4;
    if (va<=0 && d4-d3>=0 && d5-d6>=0)
        return point_distance2(p,b+(c-b)*((d4-d3)/(d4-d3+d5-d6)));

    const double sum=va+vb+vc;
    if (sum==0) return infinite_distance();
    return point_distance2(p,a+ab*(vb/sum)+ac*(vc/sum));
}

extern "C" __global__ void search_sliding_contact(
    int queries, const double* x, const long long* master, const long long* slave,
    const int* tree, const int* face_order, const double* bounds,
    long long* matches, double max_distance
) {
    const int q=blockIdx.x*blockDim.x+threadIdx.x;
    if (q>=queries) return;
    const long long* face=master+3LL*(q/3);
    const int g=q%3;
    V3 a=load3(x,face[0]), b=load3(x,face[1]), c=load3(x,face[2]);
    V3 p=a*(g==0?2.0/3.0:1.0/6.0)+b*(g==1?2.0/3.0:1.0/6.0)+c*(g==2?2.0/3.0:1.0/6.0);
    const double coordinates[3]={p.x,p.y,p.z};
    int best=-1;
    double distance2=max_distance*max_distance;
    const long long seed=matches[q];
    if (seed>=0) {
        const double candidate=triangle_distance2(x,slave+3*seed,p);
        if (candidate<=distance2) { best=seed; distance2=candidate; }
    }
    const int stop=tree[2];
    for (int node=0; node<stop;) {
        const int* entry=tree+5*node;
        const double* box=bounds+6*node;
        double lower_bound=0;
        for (int k=0; k<3; ++k) {
            const double outside=fmax(0.0,fmax(box[k]-coordinates[k],coordinates[k]-box[k+3]));
            lower_bound+=outside*outside;
        }
        // Guard absolute-coordinate roundoff on very close configurations.
        if (lower_bound>distance2+1e-18) {
            node=entry[2];
        } else if (entry[1]>=0) {
            node=entry[1];
        } else {
            for (int j=entry[3]; j<entry[4]; ++j) {
                const int candidate=face_order[j];
                const double d2=triangle_distance2(x,slave+3LL*candidate,p);
                if (d2<distance2 || (d2==distance2 && (best<0 || candidate<best))) {
                    best=candidate;
                    distance2=d2;
                }
            }
            node=entry[2];
        }
    }
    matches[q]=best;
}
