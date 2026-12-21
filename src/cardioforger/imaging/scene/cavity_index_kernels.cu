// The grid expands each projected box by one cell on both sides. It can add
// false positives but never replaces the exact-coordinate narrow phase.
__device__ void projected_box(const double* tri,double oy,double oz,double hy,double hz,
                             int ny,int nz,int* lo,int* hi) {
    double origin[2]={oy,oz},spacing[2]={hy,hz};int shape[2]={ny,nz};
    for(int k=0;k<2;++k) {
        double low=fmin(tri[1+k],fmin(tri[4+k],tri[7+k]));
        double high=fmax(tri[1+k],fmax(tri[4+k],tri[7+k]));
        lo[k]=max(0,(int)floor((low-origin[k])/spacing[k])-1);
        hi[k]=min(shape[k]-1,(int)floor((high-origin[k])/spacing[k])+1);
    }
}
extern "C" __global__ void count_faces(const double* tri,int nt,double oy,double oz,
    double hy,double hz,int ny,int nz,int* counts) {
    for(int t=blockIdx.x*blockDim.x+threadIdx.x;t<nt;t+=gridDim.x*blockDim.x) {
        int lo[2],hi[2];projected_box(tri+9*t,oy,oz,hy,hz,ny,nz,lo,hi);
        for(int y=lo[0];y<=hi[0];++y)for(int z=lo[1];z<=hi[1];++z)
            atomicAdd(counts+y*nz+z,1);
    }
}
extern "C" __global__ void fill_faces(const double* tri,int nt,double oy,double oz,
    double hy,double hz,int ny,int nz,const long long* offsets,int* counts,int* faces) {
    for(int t=blockIdx.x*blockDim.x+threadIdx.x;t<nt;t+=gridDim.x*blockDim.x) {
        int lo[2],hi[2];projected_box(tri+9*t,oy,oz,hy,hz,ny,nz,lo,hi);
        for(int y=lo[0];y<=hi[0];++y)for(int z=lo[1];z<=hi[1];++z) {
            int bin=y*nz+z;int slot=atomicAdd(counts+bin,1);faces[offsets[bin]+slot]=t;
        }
    }
}
extern "C" __global__ void indexed_contains(const double* points,long long n,const double* triangles,
    double oy,double oz,double hy,double hz,int ny,int nz,
    const long long* offsets,const int* faces,bool* out) {
    for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=(long long)gridDim.x*blockDim.x) {
        const double* p=points+3*i;unsigned int count=0;out[i]=false;
        double fy=floor((p[1]-oy)/hy),fz=floor((p[2]-oz)/hz);
        if(!(fy>=0 && fy<ny && fz>=0 && fz<nz))continue;
        int bin=(int)fy*nz+(int)fz;
        for(long long slot=offsets[bin];slot<offsets[bin+1];++slot) {
            const double* a=triangles+9*faces[slot];const double *b=a+3,*c=a+6;
            if(p[0]>fmax(a[0],fmax(b[0],c[0])) ||
               p[1]<fmin(a[1],fmin(b[1],c[1])) || p[1]>fmax(a[1],fmax(b[1],c[1])) ||
               p[2]<fmin(a[2],fmin(b[2],c[2])) || p[2]>fmax(a[2],fmax(b[2],c[2])))continue;
            double dy1=b[1]-a[1],dz1=b[2]-a[2],dy2=c[1]-a[1],dz2=c[2]-a[2];
            double det=dy1*dz2-dz1*dy2;
            if(det==0)continue;
            if(det<0){const double* swap=b;b=c;c=swap;}
            const double* starts[3]={a,b,c};const double* ends[3]={b,c,a};bool inside=true;
            for(int e=0;e<3;++e) {
                const double *f=starts[e],*s=ends[e];
                double cross=(f[1]-p[1])*(s[2]-p[2])-(f[2]-p[2])*(s[1]-p[1]);
                double ey=s[1]-f[1],ez=s[2]-f[2];bool closed=ez>0 || (ez==0 && ey<0);
                if(!(cross>0 || (cross==0 && closed))){inside=false;break;}
            }
            if(!inside)continue;
            double uy=b[1]-a[1],uz=b[2]-a[2],vy=c[1]-a[1],vz=c[2]-a[2];
            double ry=p[1]-a[1],rz=p[2]-a[2],denom=uy*vz-uz*vy;
            double wb=(ry*vz-rz*vy)/denom,wc=(uy*rz-uz*ry)/denom;
            double hit=(a[0]+wb*(b[0]-a[0]))+wc*(c[0]-a[0]);count+=hit>p[0];
        }
        out[i]=(count&1)!=0;
    }
}
