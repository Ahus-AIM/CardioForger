/* Independent scalar reference harness, GPL-3.0.
 * Method bodies: KIT-IBT/CardioMechanics CBCircWholeHeartValvesDynamic.cpp,
 * commit e8858d781ce12af1fca093a81a0a06522ad738bd.
 * Original project: Institute of Biomedical Engineering, KIT, https://www.ibt.kit.edu
 * https://github.com/KIT-IBT/CardioMechanics
 */
#include <cmath>
#include <iostream>
#include <iomanip>
using TFloat=double;
class CBCircWholeHeartValvesDynamic {public:
double bloodDensity_=0.000795;
double lavValveAreaRef_=15.0;
double lavValveMax_=0.7;
double lavValveMin_=0.001;
double lavValveRateClosing_=6.0;
double lavValveRateOpening_=20.0;
double pulArtCompli_=10.0;
double pulArtPressure_=0;
double pulArtResist_=0.02;
double pulArtValveAreaRef_=7.0;
double pulArtValveMax_=0.95;
double pulArtValveMin_=0.001;
double pulArtValveRateClosing_=6.0;
double pulArtValveRateOpening_=10.0;
double pulArtVolumeUnstr_=150.0;
double pulPerFlow_=0;
double pulPerResist_=0.07;
double pulVenCompli_=15.0;
double pulVenFlow_=0;
double pulVenPressure_=0;
double pulVenResist_=0.03;
double pulVenVolumeUnstr_=200.0;
double ravValveAreaRef_=15.0;
double ravValveMax_=0.7;
double ravValveMin_=0.001;
double ravValveRateClosing_=6.0;
double ravValveRateOpening_=20.0;
double sysArtCompli_=2.5;
double sysArtPressure_=0;
double sysArtResist_=0.05;
double sysArtValveAreaRef_=7.0;
double sysArtValveMax_=0.95;
double sysArtValveMin_=0.001;
double sysArtValveRateClosing_=6.0;
double sysArtValveRateOpening_=10.0;
double sysArtVolumeUnstr_=800.0;
double sysPerFlow_=0;
double sysPerResist_=0.6;
double sysVenCompli_=100.0;
double sysVenFlow_=0;
double sysVenPressure_=0;
double sysVenResist_=0.03;
double sysVenVolumeUnstr_=2850.0;
void Algebraics(double[],double[]);void Rates(double[],double[],double[]);
};
void CBCircWholeHeartValvesDynamic::Algebraics(TFloat cavityPressures[], TFloat stateVars[])
{
    TFloat raPressure = cavityPressures[1];
    TFloat laPressure = cavityPressures[3];

    TFloat sysArtVolume = stateVars[ 1];
    TFloat sysVenVolume = stateVars[ 2];
    TFloat pulArtVolume = stateVars[ 5];
    TFloat pulVenVolume = stateVars[ 6];
    TFloat sysArtFlow   = stateVars[ 8];
    TFloat pulArtFlow   = stateVars[10];

    TFloat sysArtCompliPressure = (sysArtVolume-sysArtVolumeUnstr_)/sysArtCompli_;
    sysArtPressure_ = sysArtCompliPressure + sysArtFlow * sysArtResist_;
    sysVenPressure_ = (sysVenVolume-sysVenVolumeUnstr_)/sysVenCompli_;

    TFloat pulArtCompliPressure = (pulArtVolume-pulArtVolumeUnstr_)/pulArtCompli_;
    pulArtPressure_ = pulArtCompliPressure + pulArtFlow * pulArtResist_;
    pulVenPressure_ = (pulVenVolume-pulVenVolumeUnstr_)/pulVenCompli_;

    sysPerFlow_ = (sysArtCompliPressure-sysVenPressure_)/sysPerResist_;
    sysVenFlow_ = (sysVenPressure_-raPressure)/sysVenResist_;

    pulPerFlow_ = (pulArtCompliPressure-pulVenPressure_)/pulPerResist_;
    pulVenFlow_ = (pulVenPressure_-laPressure)/pulVenResist_;
}
void CBCircWholeHeartValvesDynamic::Rates(TFloat cavityPressures[], TFloat stateVars[], TFloat stateVarsDot[])
{
    TFloat lvPressure = cavityPressures[0];
    TFloat raPressure = cavityPressures[1];
    TFloat rvPressure = cavityPressures[2];
    TFloat laPressure = cavityPressures[3];

    Algebraics(cavityPressures, stateVars);

    TFloat sysArtVolume     = stateVars[ 1];
    TFloat pulArtVolume     = stateVars[ 5];
    TFloat sysArtFlow       = stateVars[ 8];
    TFloat ravFlow          = stateVars[ 9];
    TFloat pulArtFlow       = stateVars[10];
    TFloat lavFlow          = stateVars[11];
    TFloat sysArtValveState = stateVars[12];
    TFloat ravValveState    = stateVars[13];
    TFloat pulArtValveState = stateVars[14];
    TFloat lavValveState    = stateVars[15];

    TFloat sysArtCompliPressure = (sysArtVolume-sysArtVolumeUnstr_)/sysArtCompli_;
    TFloat pulArtCompliPressure = (pulArtVolume-pulArtVolumeUnstr_)/pulArtCompli_;

    //---------- SysArtValve ----------

    TFloat sysArtValveIndex = (sysArtValveMax_-sysArtValveMin_)*sysArtValveState + sysArtValveMin_;

    TFloat sysArtValveAreaEff = sysArtValveAreaRef_ * sysArtValveIndex / (1.0-sysArtValveIndex);

    TFloat sysArtFlowDot = 0;
    if(sysArtValveAreaEff > 5e-3) // make sure not to divide by zero
    {
        TFloat sysArtValveInert = 6.28 * bloodDensity_ / sqrt(sysArtValveAreaEff);
        TFloat sysArtValveBorda = bloodDensity_ / (2 * sysArtValveAreaEff*sysArtValveAreaEff);
        sysArtFlowDot = (lvPressure - sysArtCompliPressure - sysArtResist_*sysArtFlow - sysArtValveBorda*sysArtFlow*std::abs(sysArtFlow)) / sysArtValveInert;
    }

    TFloat sysArtValveStateDot;
    if(lvPressure > sysArtCompliPressure)
        sysArtValveStateDot = (1-sysArtValveState) * sysArtValveRateOpening_ * (lvPressure-sysArtCompliPressure);
    else
        sysArtValveStateDot = sysArtValveState * sysArtValveRateClosing_ * (lvPressure-sysArtCompliPressure);

    //---------- RavValve ----------

    TFloat ravValveIndex = (ravValveMax_-ravValveMin_)*ravValveState + ravValveMin_;

    TFloat ravValveAreaEff = ravValveAreaRef_ * ravValveIndex / (1.0-ravValveIndex);

    TFloat ravFlowDot = 0;
    if(ravValveAreaEff > 5e-3)
    {
        TFloat ravValveInert = 6.28 * bloodDensity_ / sqrt(ravValveAreaEff);
        TFloat ravValveBorda = bloodDensity_ / (2 * ravValveAreaEff*ravValveAreaEff);
        ravFlowDot = (raPressure - rvPressure - ravValveBorda*ravFlow*std::abs(ravFlow) - 0.000*ravFlow) / ravValveInert;
    }

    TFloat ravValveStateDot;
    if(raPressure > rvPressure)
        ravValveStateDot = (1-ravValveState) * ravValveRateOpening_ * (raPressure-rvPressure);
    else
        ravValveStateDot = ravValveState * ravValveRateClosing_ * (raPressure-rvPressure);

    //---------- PulArtValve ----------

    TFloat pulArtValveIndex = (pulArtValveMax_-pulArtValveMin_)*pulArtValveState + pulArtValveMin_;

    TFloat pulArtValveAreaEff = pulArtValveAreaRef_ * pulArtValveIndex / (1.0-pulArtValveIndex);

    TFloat pulArtFlowDot = 0;
    if(pulArtValveAreaEff > 5e-3)
    {
        TFloat pulArtValveInert = 6.28 * bloodDensity_ / sqrt(pulArtValveAreaEff);
        TFloat pulArtValveBorda = bloodDensity_ / (2 * pulArtValveAreaEff*pulArtValveAreaEff);
        pulArtFlowDot = (rvPressure - pulArtCompliPressure - pulArtResist_*pulArtFlow - pulArtValveBorda*pulArtFlow*std::abs(pulArtFlow)) / pulArtValveInert;
    }

    TFloat pulArtValveStateDot;
    if(rvPressure > pulArtCompliPressure)
        pulArtValveStateDot = (1-pulArtValveState) * pulArtValveRateOpening_ * (rvPressure-pulArtCompliPressure);
    else
        pulArtValveStateDot = pulArtValveState * pulArtValveRateClosing_ * (rvPressure-pulArtCompliPressure);

    //---------- LavValve ----------

    TFloat lavValveIndex = (lavValveMax_-lavValveMin_)*lavValveState + lavValveMin_;

    TFloat lavValveAreaEff = lavValveAreaRef_ * lavValveIndex / (1.0-lavValveIndex);

    TFloat lavFlowDot = 0;
    if(lavValveAreaEff > 5e-3)
    {
        TFloat lavValveInert = 6.28 * bloodDensity_ / sqrt(lavValveAreaEff);
        TFloat lavValveBorda = bloodDensity_ / (2 * lavValveAreaEff*lavValveAreaEff);
        lavFlowDot = (laPressure - lvPressure - lavValveBorda*lavFlow*std::abs(lavFlow)) / lavValveInert;
    }

    TFloat lavValveStateDot;
    if(laPressure > lvPressure)
        lavValveStateDot = (1-lavValveState) * lavValveRateOpening_ * (laPressure-lvPressure);
    else
        lavValveStateDot = lavValveState * lavValveRateClosing_ * (laPressure-lvPressure);

    //----------

    stateVarsDot[ 0] =    lavFlow  - sysArtFlow;
    stateVarsDot[ 1] = sysArtFlow  - sysPerFlow_;
    stateVarsDot[ 2] = sysPerFlow_ - sysVenFlow_;
    stateVarsDot[ 3] = sysVenFlow_ -    ravFlow;
    stateVarsDot[ 4] =    ravFlow  - pulArtFlow;
    stateVarsDot[ 5] = pulArtFlow  - pulPerFlow_;
    stateVarsDot[ 6] = pulPerFlow_ - pulVenFlow_;
    stateVarsDot[ 7] = pulVenFlow_ -    lavFlow;
    stateVarsDot[ 8] = sysArtFlowDot;
    stateVarsDot[ 9] =    ravFlowDot;
    stateVarsDot[10] = pulArtFlowDot;
    stateVarsDot[11] =    lavFlowDot;
    stateVarsDot[12] = sysArtValveStateDot;
    stateVarsDot[13] =    ravValveStateDot;
    stateVarsDot[14] = pulArtValveStateDot;
    stateVarsDot[15] =    lavValveStateDot;
    stateVarsDot[16] = sysArtFlow - pulArtFlow;
}
int main(){std::cout<<std::setprecision(17); CBCircWholeHeartValvesDynamic model; double u[17]={120.0,985.0,3514.0,75.0,130.0,301.0,310.0,65.0,0.0,50.0,0.0,100.0,0.0,0.1,0.0,0.1,0.0};
double p[4]={92.,4.5,25.,8.25};
double first[17];model.Rates(p,u,first);for(double v:first)std::cout<<v<<" ";std::cout<<"\n";
for(int step=1;step<=100;++step){double a[17],b[17],c[17],d[17],v[17];double dt=.0001;
model.Rates(p,u,a);for(int i=0;i<17;++i)v[i]=u[i]+dt*a[i]/2.;model.Rates(p,v,b);
for(int i=0;i<17;++i)v[i]=u[i]+dt*b[i]/2.;model.Rates(p,v,c);
for(int i=0;i<17;++i)v[i]=u[i]+dt*c[i];model.Rates(p,v,d);
for(int i=0;i<17;++i)u[i]+=dt*(a[i]+2*b[i]+2*c[i]+d[i])/6.;
if(step==1||step==10||step==100){std::cout<<step;for(double v:u)std::cout<<" "<<v;std::cout<<"\n";}}
}
