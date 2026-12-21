// Same Ericson region tests and precedence as paint.closest_point_barycentric.
// No fast math or fused multiply-add: the reference uses separate Torch operations.
template<typename T> __device__ T dot3(const T* a, const T* b) {
    return (a[0]*b[0] + a[2]*b[2]) + a[1]*b[1];
}
template<typename T> __device__ T safe(T x) { return x == 0.0 ? 1.0 : x; }
template<typename T> __device__ void closest(const T* p, const T* a, const T* b,
                        const T* c, T* w) {
    T ab[3], ac[3], ap[3], bp[3], cp[3];
    for (int k=0;k<3;++k) {
        ab[k]=b[k]-a[k]; ac[k]=c[k]-a[k]; ap[k]=p[k]-a[k];
        bp[k]=p[k]-b[k]; cp[k]=p[k]-c[k];
    }
    T d1=dot3(ab,ap), d2=dot3(ac,ap), d3=dot3(ab,bp), d4=dot3(ac,bp);
    T d5=dot3(ab,cp), d6=dot3(ac,cp);
    T vc=d1*d4-d3*d2, vb=d5*d2-d1*d6, va=d3*d6-d5*d4;
    T total=safe((va+vb)+vc), v=vb/total, z=vc/total;
    w[0]=(T(1)-v)-z; w[1]=v; w[2]=z;
    if (va<=0 && d4-d3>=0 && d5-d6>=0) {
        T t=(d4-d3)/safe((d4-d3)+(d5-d6)); w[0]=0; w[1]=1-t; w[2]=t;
    }
    if (vb<=0 && d2>=0 && d6<=0) {
        T t=d2/safe(d2-d6); w[0]=1-t; w[1]=0; w[2]=t;
    }
    if (d6>=0 && d5<=d6) { w[0]=0; w[1]=0; w[2]=1; }
    if (vc<=0 && d1>=0 && d3<=0) {
        T t=d1/safe(d1-d3); w[0]=1-t; w[1]=t; w[2]=0;
    }
    if (d3>=0 && d4<=d3) { w[0]=0; w[1]=1; w[2]=0; }
    if (d1<=0 && d2<=0) { w[0]=1; w[1]=0; w[2]=0; }
}
