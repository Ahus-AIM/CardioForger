// Stable unique face IDs in per-thread slot-major shared storage.
__device__ __forceinline__ void packed_evaluate_face(
    const double* p,const double* triangles,long long t,double& best,long long& chosen,double* bestw){
    const double* tri=triangles+9*t;
    double w[3], delta[3]; closest(p,tri,tri+3,tri+6,w);
    for (int k=0;k<3;++k)
        delta[k]=p[k]-((w[0]*tri[k]+w[1]*tri[3+k])+w[2]*tri[6+k]);
    double d2=dot3(delta,delta);
    // Strict comparison preserves argmin's first candidate on exact ties.
    if(d2<best){best=d2;chosen=t;for(int k=0;k<3;++k)bestw[k]=w[k];}
}
extern "C" __global__ void occupancy_nearest_packed24(
    const double* points,const double* triangles,const long long* near,
    const long long* incident,const long long* local,int n,int nearest,int width,
    long long* output,double* bary,double* depth){
    // Each thread owns its column; no cross-thread shared-memory dependency.
    // Volatile prevents a compiler-created private/local candidate array.
    volatile __shared__ int faces[24*128];
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x){
        const unsigned int mask=__activemask();int count=0;bool overflow=false;
        for(int v=0;v<nearest&&!overflow;++v){
            long long vertex=near[i*nearest+v];bool repeated=false;
            for(int earlier=0;earlier<v;++earlier)if(near[i*nearest+earlier]==vertex)repeated=true;
            if(repeated)continue;
            for(int s=0;s<width;++s){
                long long t=incident[vertex*width+s];if(t<0)continue;
                const long long* nodes=local+3*t;bool visited=false;
                for(int earlier=0;earlier<v;++earlier){
                    long long old=near[i*nearest+earlier];
                    if(nodes[0]==old||nodes[1]==old||nodes[2]==old)visited=true;
                }
                if(visited)continue;
                if(count==24){overflow=true;break;}
                faces[count*128+threadIdx.x]=int(t);++count;
            }
        }
        // Any overflow sends this warp through the original ordered traversal,
        // avoiding serialized compact/old paths for mixed overflowing warps.
        bool old_path=__any_sync(mask,overflow);
        double p[3]={points[3*i],points[3*i+1],points[3*i+2]};
        double best=__longlong_as_double(0x7ff0000000000000ULL),bestw[3]={0,0,0};long long chosen=0;
        if(old_path){
            for(int v=0;v<nearest;++v)for(int s=0;s<width;++s){
                long long t=incident[near[i*nearest+v]*width+s];if(t<0)continue;
                packed_evaluate_face(p,triangles,t,best,chosen,bestw);
            }
        }else{
            for(int slot=0;slot<count;++slot){
                long long t=faces[slot*128+threadIdx.x];
                packed_evaluate_face(p,triangles,t,best,chosen,bestw);
            }
        }
        output[i]=chosen;depth[i]=sqrt(best);
        for(int k=0;k<3;++k)bary[3*i+k]=bestw[k];
    }
}
