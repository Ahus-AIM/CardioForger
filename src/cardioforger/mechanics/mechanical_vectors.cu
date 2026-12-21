// FP64 BiCGSTAB vector passes. Dot products, stopping and true-residual checks
// remain in the reference graph. Compile without FMA contraction/fast math.
__device__ double divide_guarded(double numerator, double denominator) {
  return fabs(denominator)>1e-100 ? numerator/denominator : 0.;
}

extern "C" __global__ void direction_precondition(
    int nodes, const double* residual, const double* previous_product,
    const double* inverse, const double* rho, const double* rho_previous,
    const double* alpha, const double* omega, double* direction, double* output) {
  int node=blockIdx.x*blockDim.x+threadIdx.x;
  if(node>=nodes)return;
  double beta=divide_guarded(rho[0],rho_previous[0])*divide_guarded(alpha[0],omega[0]);
  double value[3];
  for(int j=0;j<3;++j) {
    int i=3*node+j;
    value[j]=residual[i]+beta*(direction[i]-omega[0]*previous_product[i]);
    direction[i]=value[j];
  }
  for(int j=0;j<3;++j) {
    const double* row=inverse+9*node+3*j;
    output[3*node+j]=(row[0]*value[0]+row[1]*value[1])+row[2]*value[2];
  }
}

extern "C" __global__ void intermediate_precondition(
    int nodes, const double* residual, const double* product, const double* inverse,
    const double* alpha, double* intermediate, double* output) {
  int node=blockIdx.x*blockDim.x+threadIdx.x;
  if(node>=nodes)return;
  double value[3];
  for(int j=0;j<3;++j) {
    int i=3*node+j;
    value[j]=residual[i]-alpha[0]*product[i];
    intermediate[i]=value[j];
  }
  for(int j=0;j<3;++j) {
    const double* row=inverse+9*node+3*j;
    output[3*node+j]=(row[0]*value[0]+row[1]*value[1])+row[2]*value[2];
  }
}

extern "C" __global__ void update_solution_residual(
    int count, const double* preconditioned, const double* second,
    const double* intermediate, const double* product, const double* second_product,
    const double* alpha, const double* omega, double* solution, double* residual,
    double* previous_product) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=count)return;
  solution[i]=(solution[i]+alpha[0]*preconditioned[i])+omega[0]*second[i];
  residual[i]=intermediate[i]-omega[0]*second_product[i];
  previous_product[i]=product[i];
}
