template<bool OrderProof>
__device__ __forceinline__ void nearest_incident_row(
    const double* points, const double* triangles, const long long* near,
    const long long* incident, int i, int nearest, int width,
    long long* output, double* bary, double* depth, bool* safe_output) {
    double p[3]={points[3*i],points[3*i+1],points[3*i+2]};
    double best=__longlong_as_double(0x7ff0000000000000ULL), bestw[3]={0,0,0}; long long chosen=0;
    bool unique=true;
    for (int v=0;v<nearest;++v) for (int s=0;s<width;++s) {
        long long t=incident[near[i*nearest+v]*width+s];
        if (t<0) continue;
        const double* tri=triangles+9*t;
        double w[3], delta[3]; closest(p,tri,tri+3,tri+6,w);
        for (int k=0;k<3;++k)
            delta[k]=p[k]-((w[0]*tri[k]+w[1]*tri[3+k])+w[2]*tri[6+k]);
        double d2=dot3(delta,delta);
        // Strict comparison preserves argmin's first candidate on exact ties.
        if (d2<best) {
            best=d2; chosen=t;
            if constexpr(!OrderProof)for(int k=0;k<3;++k)bestw[k]=w[k];
            if constexpr(OrderProof)unique=true;
        } else if constexpr(OrderProof) {
            if(d2==best && t!=chosen)unique=false;
        }
    }
    if constexpr(OrderProof) safe_output[i]=unique && isfinite(best);
    else {
        output[i]=chosen; depth[i]=sqrt(best);
        for(int k=0;k<3;++k)bary[3*i+k]=bestw[k];
    }
}
template<bool OrderProof>
__device__ __forceinline__ void nearest_incident_impl(
    const double* points, const double* triangles, const long long* near,
    const long long* incident, int n, int nearest, int width,
    long long* output, double* bary, double* depth, const bool* membership, const bool* known_order, bool* safe_output) {
    for (int i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=gridDim.x*blockDim.x) {
        if constexpr(OrderProof) {
            if(!membership[i]) {safe_output[i]=false;continue;}
            if(known_order[i]) {safe_output[i]=true;continue;}
        }
        nearest_incident_row<OrderProof>(points,triangles,near,incident,i,nearest,width,
            output,bary,depth,safe_output);
    }
}
extern "C" __global__ void nearest_incident(
    const double* points,const double* triangles,const long long* near,const long long* incident,
    int n,int nearest,int width,long long* output,double* bary,double* depth) {
    nearest_incident_impl<false>(points,triangles,near,incident,n,nearest,width,output,bary,depth,
        nullptr,nullptr,nullptr);
}
extern "C" __global__ void incident_order_safe(
    const double* points,const double* triangles,const long long* near,const long long* incident,
    int n,int nearest,int width,const bool* membership,const bool* known_order,bool* safe) {
    nearest_incident_impl<true>(points,triangles,near,incident,n,nearest,width,nullptr,nullptr,nullptr,
        membership,known_order,safe);
}

// Compact only unknown-order rows inside a bounded tile. Each result still uses
// the original per-point FP64 face order/math; no global queue or new host sync.
// Every lane reaches both barriers, including partial and all-known tiles.
extern "C" __global__ void incident_order_safe_compact(
    const double* points,const double* triangles,const long long* near,const long long* incident,
    int n,int nearest,int width,const bool* membership,const bool* known_order,bool* safe) {
    constexpr int Tile=1024;
    __shared__ int count;
    __shared__ int rows[Tile];
    for(int first=blockIdx.x*Tile;first<n;first+=gridDim.x*Tile) {
        if(threadIdx.x==0)count=0;
        __syncthreads();
        for(int i=first+threadIdx.x;i<n && i<first+Tile;i+=blockDim.x) {
            const bool member=membership[i];
            const bool known=known_order[i];
            safe[i]=member && known;
            if(member && !known)rows[atomicAdd(&count,1)]=i;
        }
        __syncthreads();
        for(int slot=threadIdx.x;slot<count;slot+=blockDim.x)
            nearest_incident_row<true>(points,triangles,near,incident,rows[slot],nearest,width,
                nullptr,nullptr,nullptr,safe);
        __syncthreads();
    }
}

// All candidate geometry and physical band tables are prepared by the caller.
// Retain Torch's (x+z)+y contiguous reduction and (x+y)+z strided-axis reduction.
__device__ float triangle_distance(const float* p, long long t,
    const long long* triangles, const float* positions, float* weights) {
    const float *a=positions+3*triangles[3*t],
                *b=positions+3*triangles[3*t+1],
                *c=positions+3*triangles[3*t+2];
    closest(p,a,b,c,weights);
    float delta[3];
    for(int j=0;j<3;++j)
        delta[j]=p[j]-((weights[0]*a[j]+weights[1]*b[j])+weights[2]*c[j]);
    return dot3(delta,delta);
}
__device__ float block_centroid_gap(const float* centre, const float* centroid, long long t) {
    float delta[3];
    for(int j=0;j<3;++j)delta[j]=centre[j]-centroid[3*t+j];
    return sqrtf(dot3(delta,delta));
}
extern "C" __global__ void block_candidate_counts(
    const float* centres, const float* centroid, const float* radius, const float* tri_depth,
    const long long* block_super, const long long* super_start, const long long* super_count,
    const long long* super_flat, long long n, float depth, float block_radius, float slack,
    float* upper, long long* count) {
    for(long long b=(long long)blockIdx.x*blockDim.x+threadIdx.x;b<n;b+=(long long)gridDim.x*blockDim.x) {
        long long s=block_super[b],first=super_start[s],last=first+super_count[s];
        float closest_gap=__int_as_float(0x7f800000);
        const float* centre=centres+3*b;
        for(long long k=first;k<last;++k)
            closest_gap=fminf(closest_gap,block_centroid_gap(centre,centroid,super_flat[k]));
        upper[b]=closest_gap;
        float reach=fminf(closest_gap+block_radius,depth);
        float near=__int_as_float(0x7f800000),deep=0;
        long long kept=0;
        for(long long k=first;k<last;++k) {
            long long t=super_flat[k];
            float floor=(block_centroid_gap(centre,centroid,t)-radius[t])-block_radius;
            if(floor<=reach+slack) {
                ++kept;near=fminf(near,floor);deep=fmaxf(deep,tri_depth[t]);
            }
        }
        count[b]=near<deep+slack ? kept : 0;
    }
}
extern "C" __global__ void block_candidate_emit(
    const float* centres, const float* centroid, const float* radius, const float* tri_depth,
    const long long* block_super, const long long* super_start, const long long* super_count,
    const long long* super_flat, long long n, float depth, float block_radius, float slack,
    const float* upper, const long long* count, const long long* start, long long* flat) {
    for(long long b=(long long)blockIdx.x*blockDim.x+threadIdx.x;b<n;b+=(long long)gridDim.x*blockDim.x) {
        if(count[b]==0)continue;
        long long s=block_super[b],first=super_start[s],last=first+super_count[s],slot=start[b];
        const float* centre=centres+3*b;
        float reach=fminf(upper[b]+block_radius,depth);
        for(long long k=first;k<last;++k) {
            long long t=super_flat[k];
            float floor=(block_centroid_gap(centre,centroid,t)-radius[t])-block_radius;
            if(floor<=reach+slack)flat[slot++]=t;
        }
    }
}
extern "C" __global__ void pericardial_assignment(
    const float* centres, const long long* triangles, const float* positions,
    const float* normals, const float* cumulative, const long long* block,
    const long long* start, const long long* count, const long long* flat,
    const float* near, const float* boxes, const int* ids, long long n,
    float slack, float slack_squared, float side_slack, int* assigned,
    const bool* contact_tri, int has_contact, bool* on_contact) {
    for(long long pindex=(long long)blockIdx.x*blockDim.x+threadIdx.x;
        pindex<n;pindex+=(long long)gridDim.x*blockDim.x) {
        assigned[pindex]=0;on_contact[pindex]=false;
        const float* p=centres+3*pindex;
        long long row=block[pindex],first=start[row],last=first+count[row];
        float nearest=__int_as_float(0x7f800000),floor=nearest,reach=0;
        long long centroid_first=0x7fffffffffffffffLL;
        for(long long k=first;k<last;++k) {
            long long t=flat[k];float delta[3];
            for(int j=0;j<3;++j)delta[j]=p[j]-near[5*t+j];
            float gap=sqrtf(dot3(delta,delta));
            floor=fminf(floor,gap-near[5*t+3]);reach=fmaxf(reach,near[5*t+4]);
            if(gap<nearest || (gap==nearest && t<centroid_first)) {
                nearest=gap;centroid_first=t;
            }
        }
        if(!(floor<reach+slack))continue;
        float weights[3];
        float upper=triangle_distance(p,centroid_first,triangles,positions,weights);
        float best=__int_as_float(0x7f800000);
        long long winner=0x7fffffffffffffffLL;
        for(long long k=first;k<last;++k) {
            long long t=flat[k];float outside[3];
            for(int j=0;j<3;++j)
                outside[j]=fmaxf(boxes[6*t+j]-p[j],0.0f)+fmaxf(p[j]-boxes[6*t+3+j],0.0f);
            if(dot3(outside,outside)>upper*(1.0f+1e-5f)+slack_squared)continue;
            float d2=triangle_distance(p,t,triangles,positions,weights);
            if(d2<best || (d2==best && t<winner)) {best=d2;winner=t;}
        }
        if(winner==0x7fffffffffffffffLL)continue;
        triangle_distance(p,winner,triangles,positions,weights);
        long long a=triangles[3*winner],b=triangles[3*winner+1],c=triangles[3*winner+2];
        float delta[3],normal[3],threshold[4];
        for(int j=0;j<3;++j) {
            float q=(weights[0]*positions[3*a+j]+weights[1]*positions[3*b+j])+weights[2]*positions[3*c+j];
            delta[j]=p[j]-q;
            normal[j]=(weights[0]*normals[3*a+j]+weights[1]*normals[3*b+j])+weights[2]*normals[3*c+j];
        }
        for(int j=0;j<4;++j)
            threshold[j]=(weights[0]*cumulative[4*a+j]+weights[1]*cumulative[4*b+j])+weights[2]*cumulative[4*c+j];
        float distance=sqrtf(best),side=dot3(delta,normal);
        if(distance<threshold[3] && side>=-side_slack) {
            for(int j=0;j<4;++j)if(distance<threshold[j]) {assigned[pindex]=ids[j];break;}
            on_contact[pindex]=has_contact && contact_tri[winner];
        }
    }
}
extern "C" __global__ void cavity_contains(
    const double* points, const double* triangles, int n, int nt, bool* out) {
    for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x) {
        const double *p=points+3*i; unsigned int count=0;
        for(int t=0;t<nt;++t) {
            const double* a=triangles+9*t;
            const double *b=a+3,*c=a+6;
            // Conservative exact-coordinate bounds only; boundary candidates are retained.
            if (p[0]>fmax(a[0],fmax(b[0],c[0])) ||
                p[1]<fmin(a[1],fmin(b[1],c[1])) || p[1]>fmax(a[1],fmax(b[1],c[1])) ||
                p[2]<fmin(a[2],fmin(b[2],c[2])) || p[2]>fmax(a[2],fmax(b[2],c[2]))) continue;
            double dy1=b[1]-a[1], dz1=b[2]-a[2], dy2=c[1]-a[1], dz2=c[2]-a[2];
            double det=dy1*dz2-dz1*dy2;
            if(det==0)continue;
            if(det<0) { const double* swap=b;b=c;c=swap; }
            const double* starts[3]={a,b,c}; const double* ends[3]={b,c,a};
            bool inside=true;
            for(int e=0;e<3;++e) {
                const double *f=starts[e],*s=ends[e];
                double cross=(f[1]-p[1])*(s[2]-p[2])-(f[2]-p[2])*(s[1]-p[1]);
                double ey=s[1]-f[1],ez=s[2]-f[2];
                bool closed=ez>0 || (ez==0 && ey<0);
                if(!(cross>0 || (cross==0 && closed))) { inside=false;break; }
            }
            if(!inside)continue;
            double uy=b[1]-a[1],uz=b[2]-a[2],vy=c[1]-a[1],vz=c[2]-a[2];
            double ry=p[1]-a[1],rz=p[2]-a[2],denom=uy*vz-uz*vy;
            double wb=(ry*vz-rz*vy)/denom,wc=(uy*rz-uz*ry)/denom;
            double hit=(a[0]+wb*(b[0]-a[0]))+wc*(c[0]-a[0]);
            count += hit>p[0];
        }
        out[i]=(count&1)!=0;
    }
}
extern "C" __global__ void apply_classes(
    const int* part, const unsigned char* cls, const int* ids,
    long long n, int nc, int* output, long long* totals) {
    extern __shared__ unsigned int counts[];
    for(int k=threadIdx.x;k<nc;k+=blockDim.x)counts[k]=0;
    __syncthreads();
    for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;i<n;
        i+=(long long)gridDim.x*blockDim.x) {
        int p=part[i]; bool writable=p==0 || p==60 || p==61;
        output[i]=writable ? ids[cls[i]] : p;
        unsigned live=__activemask();
        unsigned painted=__ballot_sync(live,writable);
        if(writable) {
            unsigned same=__match_any_sync(painted,(int)cls[i]);
            if((threadIdx.x&31)==__ffs(same)-1)atomicAdd(counts+cls[i],__popc(same));
        }
    }
    __syncthreads();
    for(int k=threadIdx.x;k<nc;k+=blockDim.x)
        atomicAdd((unsigned long long*)(totals+k),(unsigned long long)counts[k]);
}

// Broadcasted (...,3) inputs, at most two leading axes; strides are in scalar elements.
template<typename T> __device__ void closest_pairs_impl(
    const T* p, const T* a, const T* b, const T* c, long long n, int cols,
    long long p0,long long p1,long long p2, long long a0,long long a1,long long a2,
    long long b0,long long b1,long long b2, long long c0,long long c1,long long c2,
    T* weights) {
    for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;i<n;
        i+=(long long)gridDim.x*blockDim.x) {
        long long row=i/cols,col=i%cols;
        T pp[3],aa[3],bb[3],cc[3],w[3];
        for(int k=0;k<3;++k) {
            pp[k]=p[row*p0+col*p1+k*p2]; aa[k]=a[row*a0+col*a1+k*a2];
            bb[k]=b[row*b0+col*b1+k*b2]; cc[k]=c[row*c0+col*c1+k*c2];
        }
        closest(pp,aa,bb,cc,w);
        for(int k=0;k<3;++k)weights[3*i+k]=w[k];
    }
}
#define CLOSEST_KERNEL(NAME, TYPE) \
extern "C" __global__ void NAME( \
    const TYPE* p,const TYPE* a,const TYPE* b,const TYPE* c,long long n,int cols, \
    long long p0,long long p1,long long p2,long long a0,long long a1,long long a2, \
    long long b0,long long b1,long long b2,long long c0,long long c1,long long c2,TYPE* out) { \
    closest_pairs_impl(p,a,b,c,n,cols,p0,p1,p2,a0,a1,a2,b0,b1,b2,c0,c1,c2,out); }
CLOSEST_KERNEL(closest_pairs_f32, float)
CLOSEST_KERNEL(closest_pairs_f64, double)
extern "C" __global__ void mark_triangle_band_boxes(
    const double* triangles,int nt,double reach,double ox,double oy,double oz,
    double h,int nx,int ny,int nz,int* mask) {
    for(int t=blockIdx.x;t<nt;t+=gridDim.x) {
        const double* tri=triangles+9*t; double origin[3]={ox,oy,oz};
        int shape[3]={nx,ny,nz},lo[3],hi[3];
        for(int k=0;k<3;++k) {
            double a=fmin(tri[k],fmin(tri[3+k],tri[6+k]))-reach;
            double b=fmax(tri[k],fmax(tri[3+k],tri[6+k]))+reach;
            // One extra cell on both sides makes the broad phase conservative at rounding ties.
            lo[k]=max(0,(int)floor((a-origin[k])/h)-1);
            hi[k]=min(shape[k]-1,(int)floor((b-origin[k])/h)+1);
        }
        int sy=hi[1]-lo[1]+1,sz=hi[2]-lo[2]+1;
        long long total=(long long)(hi[0]-lo[0]+1)*sy*sz;
        for(long long j=threadIdx.x;j<total;j+=blockDim.x) {
            int z=lo[2]+j%sz,y=lo[1]+(j/sz)%sy,x=lo[0]+j/(sy*sz);
            atomicExch(mask+((long long)x*ny+y)*nz+z,1);
        }
    }
}
template<typename T> __device__ void query_triangle_band_boxes_impl(
    const T* points,long long n,const int* mask,double ox,double oy,double oz,
    double h,int nx,int ny,int nz,double lx,double ly,double lz,
    double hx,double hy,double hz,bool* candidate) {
    for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;i<n;
        i+=(long long)gridDim.x*blockDim.x) {
        double x=floor((double(points[3*i])-ox)/h),y=floor((double(points[3*i+1])-oy)/h),
               z=floor((double(points[3*i+2])-oz)/h);
        bool inside=x>=0 && y>=0 && z>=0 && x<nx && y<ny && z<nz
            && points[3*i]>=lx && points[3*i]<=hx
            && points[3*i+1]>=ly && points[3*i+1]<=hy
            && points[3*i+2]>=lz && points[3*i+2]<=hz;
        candidate[i]=inside && mask[((long long)x*ny+(int)y)*nz+(int)z]!=0;
    }
}

#define BAND_QUERY_KERNEL(NAME, TYPE) \
extern "C" __global__ void NAME(const TYPE* p,long long n,const int* m, \
    double ox,double oy,double oz,double h,int nx,int ny,int nz, \
    double lx,double ly,double lz,double hx,double hy,double hz,bool* out) { \
    query_triangle_band_boxes_impl(p,n,m,ox,oy,oz,h,nx,ny,nz,lx,ly,lz,hx,hy,hz,out); }
BAND_QUERY_KERNEL(query_triangle_band_boxes_f32, float)
BAND_QUERY_KERNEL(query_triangle_band_boxes_f64, double)

extern "C" __global__ void box_overlap(
    const float* low,const float* high,const float* box_low,const float* box_high,
    long long rows,long long triangles,bool* output) {
    for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;i<rows*triangles;
        i+=(long long)gridDim.x*blockDim.x) {
        long long row=i/triangles,tri=i%triangles;
        bool near=true;
        for(int axis=0;axis<3;axis++)near &= box_low[tri*3+axis]<=high[row*3+axis]
            && box_high[tri*3+axis]>=low[row*3+axis];
        output[i]=near;
    }
}
