// SPDX-License-Identifier: GPL-3.0-only
// Equations from CBacCELLerate.cpp, KIT-IBT/CardioMechanics e8858d781ce12af1fca093a81a0a06522ad738bd.
__device__ double determinant(const double* a){
return a[0]*(a[4]*a[8]-a[5]*a[7])-a[1]*(a[3]*a[8]-a[5]*a[6])+a[2]*(a[3]*a[7]-a[4]*a[6]);}
__device__ void inverse(const double* a,double* b){double d=determinant(a);
b[0]=(a[4]*a[8]-a[5]*a[7])/d;b[1]=(a[2]*a[7]-a[1]*a[8])/d;b[2]=(a[1]*a[5]-a[2]*a[4])/d;
b[3]=(a[5]*a[6]-a[3]*a[8])/d;b[4]=(a[0]*a[8]-a[2]*a[6])/d;b[5]=(a[2]*a[3]-a[0]*a[5])/d;
b[6]=(a[3]*a[7]-a[4]*a[6])/d;b[7]=(a[1]*a[6]-a[0]*a[7])/d;b[8]=(a[0]*a[4]-a[1]*a[3])/d;}
__device__ void product(const double* a,const double* b,double* c){for(int r=0;r<3;r++)for(int s=0;s<3;s++){c[3*r+s]=0;for(int k=0;k<3;k++)c[3*r+s]+=a[3*r+k]*b[3*k+s];}}
__device__ void transpose(const double* a,double* b){for(int r=0;r<3;r++)for(int s=0;s<3;s++)b[3*r+s]=a[3*s+r];}
__device__ double gradients(const double* x,const int* p,double* g){double edge[9],inv[9];
for(int r=0;r<3;r++)for(int s=0;s<3;s++)edge[3*r+s]=x[3*p[s+1]+r]-x[3*p[0]+r];
inverse(edge,inv);for(int r=0;r<3;r++){g[r]=-inv[r]-inv[3+r]-inv[6+r];for(int s=0;s<3;s++)g[3*(s+1)+r]=inv[3*s+r];}return determinant(edge)/6.;}
__device__ void deformation(const double* x,const int* p,const double* g,const double* q,double* f){double global[9]={0},qt[9],qi[9],qit[9],tmp[9];
for(int r=0;r<3;r++)for(int s=0;s<3;s++)for(int k=0;k<4;k++)global[3*r+s]+=x[3*p[k]+r]*g[3*k+s];
transpose(q,qt);inverse(q,qi);transpose(qi,qit);product(qt,global,tmp);product(tmp,qit,f);}
extern "C" __global__ void prepare_feedback(int count,const int* cells,const double* original,const double* reference,const double* basis,double* data,int* invalid){
int e=blockDim.x*blockIdx.x+threadIdx.x;if(e>=count)return;const int* p=cells+4*e;
double g[12],q[9],f[9],moved[9],vol=gradients(original,p,g);for(int k=0;k<9;k++)q[k]=basis[9*e+k];
deformation(reference,p,g,q,f);product(f,q,moved);
// Preserve upstream normalization-before-projection (sheet/normal are not renormalized).
for(int col=0;col<3;col++){double norm=0;for(int r=0;r<3;r++)norm+=moved[3*r+col]*moved[3*r+col];norm=sqrt(norm);for(int r=0;r<3;r++)moved[3*r+col]/=norm;for(int earlier=0;earlier<col;earlier++){double dot=0;for(int r=0;r<3;r++)dot+=moved[3*r+col]*moved[3*r+earlier];for(int r=0;r<3;r++)moved[3*r+col]-=dot*moved[3*r+earlier];}}
vol=gradients(reference,p,g);invalid[e]=(!isfinite(vol)||vol<=0);for(int k=0;k<12;k++)data[22*e+k]=g[k];for(int k=0;k<9;k++)data[22*e+12+k]=moved[k];data[22*e+21]=vol;
}
extern "C" __global__ void assemble_feedback(int count,const int* cells,const double* current,const double* data,const double* conductivity,const int* materials,const int* indptr,const int* indices,double* stiffness,double* mass,int* invalid){
int e=blockDim.x*blockIdx.x+threadIdx.x;if(e>=count)return;const int* p=cells+4*e;const double* g=data+22*e;const double* q=g+12;double f[9],moved[9];deformation(current,p,g,q,f);double jac=determinant(f);
if(jac<=0 || !isfinite(jac)){jac=1.;for(int k=0;k<9;k++)f[k]=(k%4==0);invalid[e]=1;}else invalid[e]=0;
product(f,q,moved);double coeff[3],projection[12];
for(int k=0;k<3;k++){double norm=0;for(int r=0;r<3;r++)norm+=moved[3*r+k]*moved[3*r+k];coeff[k]=jac*conductivity[3*materials[e]+k]/norm;for(int i=0;i<4;i++){projection[3*i+k]=0;for(int r=0;r<3;r++)projection[3*i+k]+=g[3*i+r]*q[3*r+k];}}
for(int i=0;i<4;i++)for(int j=0;j<4;j++){
int low=indptr[p[i]],high=indptr[p[i]+1];while(low<high){int mid=low+(high-low)/2;if(indices[mid]<p[j])low=mid+1;else high=mid;}
if(low>=indptr[p[i]+1] || indices[low]!=p[j]){invalid[e]=2;continue;}
double value=0;for(int k=0;k<3;k++)value+=coeff[k]*projection[3*i+k]*projection[3*j+k];atomicAdd(stiffness+low,g[21]*value);if(mass)atomicAdd(mass+low,g[21]*(i==j?.1:.05));}
}
