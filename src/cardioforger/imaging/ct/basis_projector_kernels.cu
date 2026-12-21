// Detached categorical basis only: preserve Joseph samples and material controls.
extern "C" __global__ void basis_forward(
    const int* labels, const int* lut, const float* texture,
    const double* plans, const long long* destinations, OUTPUT* output,
    int nx,int ny,int nz,int rows,int cols,int material_channels,
    double ox,double oy,double oz,double spacing,double sdd,
    double pu,double pv,double step,double lower,double upper) {
    int ray=blockIdx.x, view=blockIdx.y, tid=threadIdx.x;
    const double* plan=plans+view*7;
    double c=plan[0],s=plan[1],sx=plan[2],sy=plan[3],sz=plan[4],start=plan[5];
    int steps=int(plan[6]);
    __shared__ double direction[3];
    __shared__ int first_step,last_step;
    __shared__ float origin32[3],delta32[3];
    if(tid==0) {
        double u=(ray%cols-(cols-1)/2.0)*pu,v=(ray/cols-(rows-1)/2.0)*pv;
        double dx=-sdd*c-u*s,dy=-sdd*s+u*c,dz=v;
        double length=sqrt(dx*dx+dy*dy+dz*dz);
        direction[0]=dx/length;direction[1]=dy/length;direction[2]=dz/length;
        // Reject only samples beyond a full-voxel halo of the interpolation support.
        // Keep each thread's original k modulo 128 and the original reduction tree.
        double enter=start,leave=start+steps*step;
        double source[3]={sx,sy,sz}, origin[3]={ox,oy,oz};
        int shape[3]={nx,ny,nz};
        for(int axis=0;axis<3;axis++) {
            double low=origin[axis]-spacing, high=origin[axis]+(shape[axis]+1)*spacing;
            if(direction[axis]!=0) {
                double a=(low-source[axis])/direction[axis],b=(high-source[axis])/direction[axis];
                enter=fmax(enter,fmin(a,b));leave=fmin(leave,fmax(a,b));
            } else if(source[axis]<low||source[axis]>high) leave=enter-step;
        }
        first_step=max(0,int(floor(fmax(0.0,fmin(double(steps),(enter-start)/step))))-2);
        last_step=min(steps,int(ceil(fmax(0.0,fmin(double(steps),(leave-start)/step))))+2);
        #if COORD32
        first_step=0;last_step=steps;
        #endif
        double first=start+0.5*step;
        origin32[0]=float((sx+first*direction[0]-ox)*(2.0/(nx*spacing))-1.0);
        origin32[1]=float((sy+first*direction[1]-oy)*(2.0/(ny*spacing))-1.0);
        origin32[2]=float((sz+first*direction[2]-oz)*(2.0/(nz*spacing))-1.0);
        delta32[0]=float(step*direction[0]*(2.0/(nx*spacing)));
        delta32[1]=float(step*direction[1]*(2.0/(ny*spacing)));
        delta32[2]=float(step*direction[2]*(2.0/(nz*spacing)));
    }
    __syncthreads();
    ACCUM totals[CHANNELS];
    #pragma unroll
    for(int channel=0;channel<CHANNELS;channel++)totals[channel]=0;
    long long voxels=(long long)nx*ny*nz;
    for(int k=tid+max(0,(first_step-tid+127)/128)*128;k<last_step;k+=128) {
        double t=start+(k+0.5)*step;
        double pz=sz+t*direction[2];
        if(pz<lower||pz>=upper)continue;
        float a,b,d;
        #if COORD32
        a=origin32[0]+float(k)*delta32[0];
        b=origin32[1]+float(k)*delta32[1];
        d=origin32[2]+float(k)*delta32[2];
        #else
        double px=sx+t*direction[0],py=sy+t*direction[1];
        a=float((px-ox)*(2.0/(nx*spacing))-1.0);
        b=float((py-oy)*(2.0/(ny*spacing))-1.0);
        d=float((pz-oz)*(2.0/(nz*spacing))-1.0);
        #endif
        // Retain legacy align_corners=false float unnormalization.
        float x=((a+1.0f)*nx-1.0f)/2.0f;
        float y=((b+1.0f)*ny-1.0f)/2.0f;
        float z=((d+1.0f)*nz-1.0f)/2.0f;
        int ix=int(floorf(x)),iy=int(floorf(y)),iz=int(floorf(z));
        float wx=x-ix,wy=y-iy,wz=z-iz;
        float values[CHANNELS];
        #pragma unroll
        for(int channel=0;channel<CHANNELS;channel++)values[channel]=0;
        #pragma unroll
        for(int i=0;i<2;i++) {
            #pragma unroll
            for(int j=0;j<2;j++) {
                #pragma unroll
                for(int h=0;h<2;h++) {
                    int vx=ix+i,vy=iy+j,vz=iz+h;
                    if(vx<0||vx>=nx||vy<0||vy>=ny||vz<0||vz>=nz)continue;
                    long long index=((long long)vx*ny+vy)*nz+vz;
                    int owner=labels[index];
                    float az=h?wz:1.0f-wz,ay=j?wy:1.0f-wy,ax=i?wx:1.0f-wx;
                    switch(owner) { MATERIAL_CASES }
                    #pragma unroll
                    for(int channel=MATERIALS;channel<CHANNELS;channel++) {
                        float v=texture[(channel-MATERIALS)*voxels+index];
                        values[channel]+=v*az*ay*ax;
                    }
                }
            }
        }
        #pragma unroll
        for(int channel=0;channel<CHANNELS;channel++)totals[channel]+=ACCUM(values[channel]);
    }
    __shared__ ACCUM partials[CHANNELS][128];
    #pragma unroll
    for(int channel=0;channel<CHANNELS;channel++)partials[channel][tid]=totals[channel];
    __syncthreads();
    // Same reduction tree as joseph_forward: stride64,32,16,...,1.
    int lane=tid%32,warp=tid/32;
    {
        #pragma unroll
        for(int channel=warp;channel<CHANNELS;channel+=4) {
            ACCUM value=(partials[channel][lane]+partials[channel][lane+64])
                +(partials[channel][lane+32]+partials[channel][lane+96]);
            for(int stride=16;stride;stride/=2)value+=__shfl_down_sync(0xffffffff,value,stride);
            if(lane==0)output[(destinations[view]*CHANNELS+channel)*rows*cols+ray]
                +=OUTPUT(double(value)*step);
        }
    }
}
