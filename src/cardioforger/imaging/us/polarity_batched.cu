extern "C" __global__ void scene_normals(const unsigned long long* records,bool* output,int* topology) {
 const unsigned long long* row=records+12*blockIdx.x;
 const double* p=(const double*)row[0];const long long* tri=(const long long*)row[1];const long long* current=(const long long*)row[2];
 for(unsigned long long f=threadIdx.x;f<row[3];f+=blockDim.x) {
  long long a=tri[f*row[8]],b=tri[f*row[8]+row[9]],c=tri[f*row[8]+2*row[9]];
  if(a!=current[f*row[10]]||b!=current[f*row[10]+row[11]]||c!=current[f*row[10]+2*row[11]]){atomicExch(topology+blockIdx.x,0);output[row[4]+f]=false;continue;}
  long long nv=row[5];if(a<0)a+=nv;if(b<0)b+=nv;if(c<0)c+=nv;
  if(a<0||b<0||c<0||a>=nv||b>=nv||c>=nv){atomicExch(topology+blockIdx.x,0);output[row[4]+f]=false;continue;}
  double x[3],y[3];for(int k=0;k<3;k++){x[k]=p[b*row[6]+k*row[7]]-p[a*row[6]+k*row[7]];y[k]=p[c*row[6]+k*row[7]]-p[a*row[6]+k*row[7]];}
  double cx=x[1]*y[2]-x[2]*y[1],cy=x[2]*y[0]-x[0]*y[2],cz=x[0]*y[1]-x[1]*y[0];
  double n=0;n+=cx*cx;n+=cy*cy;n+=cz*cz;
  output[row[4]+f]=isfinite(cx)&&isfinite(cy)&&isfinite(cz)&&n>0;
 }
}
extern "C" __global__ void summarize(const unsigned long long* records,signed char* output,double* counts) {
 const unsigned long long* row=records+7*blockIdx.x;
 const bool* eligible=(const bool*)row[0];const long long* chosen=(const long long*)row[1];const signed char* orientation=(const signed char*)row[2];const double* area=(const double*)row[3];
 double a[7]={0,0,0,0,0,0,0};
 for(unsigned long long i=threadIdx.x;i<row[4];i+=blockDim.x){if(eligible[i]){a[0]+=1;a[4]+=area[i];}else{a[1]+=1;a[5]+=area[i];}}
 for(unsigned long long i=threadIdx.x;i<row[5];i+=blockDim.x){long long face=chosen[i];if(face<0)face+=row[4];if(face<0||face>=row[4]){a[6]+=1;continue;}bool keep=eligible[face];output[row[6]+i]=keep?orientation[face]:0;if(keep)a[2]+=1;else a[3]+=1;}
 __shared__ double data[7][128];for(int k=0;k<7;k++)data[k][threadIdx.x]=a[k];__syncthreads();
 for(int step=64;step;step/=2){if(threadIdx.x<step)for(int k=0;k<7;k++)data[k][threadIdx.x]+=data[k][threadIdx.x+step];__syncthreads();}
 if(threadIdx.x==0)for(int k=0;k<7;k++)counts[7*blockIdx.x+k]=data[k][0];
}
