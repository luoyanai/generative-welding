// Reduced-order unfolded surface conduction with variable mass and enthalpy.
// Not a free-surface/momentum solver. All inputs SI; heat/mass sources integrate
// exactly to the supplied resolved electrical-power and wire-flow histories.
#include <vector>
#include <cmath>
#include <algorithm>
static constexpr double Ta=293.15,Ts=1720.,Tl=1780.,rho=7850.,L=270000.;
static double h_of_t(double t){
 const double ds=Ts-Ta,dl=Tl-Ts,cp0=470.,slope=.15;
 const double hs=cp0*ds+.5*slope*ds*ds;
 const double hl=hs+(cp0+slope*ds)*dl+.5*slope*dl*dl+L;
 if(t<=Ts){double d=t-Ta;return cp0*d+.5*slope*d*d;}
 if(t<=Tl){double d=t-Ts;return hs+(cp0+slope*ds+L/dl)*d+.5*slope*d*d;}
 return hl+760.*(t-Tl);
}
static double t_of_h(double h){
 const double ds=Ts-Ta,dl=Tl-Ts,cp0=470.,slope=.15;
 const double hs=cp0*ds+.5*slope*ds*ds;
 const double hl=hs+(cp0+slope*ds)*dl+.5*slope*dl*dl+L;
 if(h<=hs)return Ta+2*h/(cp0+std::sqrt(cp0*cp0+2*slope*std::max(h,-1.e5)));
 if(h<=hl){double b=cp0+slope*ds+L/dl;return Ts+2*(h-hs)/(b+std::sqrt(b*b+2*slope*(h-hs)));}
 return Tl+(h-hl)/760.;
}
extern "C" int solve_v6(int nx,int ny,double dx,double thickness,double dt,int nsteps,
 const double* centers,const double* across_centers,const double* powers,const double* mdots,double sigma_x,double sigma_y,
 int periodic,int stride,int ns,float* output,float* peaks,float* areas,float* moments,double* ledger){
 const int n=nx*ny;const double area=dx*dx,hdrop=h_of_t(1850.);
 std::vector<double>E(n,0.),mass(n,rho*thickness),T(n,Ta),peak(n,Ta),conduct(n),next(n),gx(nx),gy(ny),gw(ny);
 double Ein=0,Eout=0,Min=0,Espill=0;int sample=0;
 auto save=[&](double time){
  double stored=0,tmax=0,liquid=0;
  for(int z=0;z<n;z++){output[sample*n+z]=float(T[z]);peaks[sample*n+z]=float(peak[z]);stored+=E[z]*area;tmax=std::max(tmax,T[z]);liquid+=std::clamp((T[z]-Ts)/(Tl-Ts),0.,1.)*mass[z]*area;}
  for(int i=0;i<nx;i++){double deposited=0;for(int j=0;j<ny;j++)deposited+=(mass[i*ny+j]/rho-thickness)*dx;areas[sample*nx+i]=float(deposited);double first=0,second=0;for(int j=0;j<ny;j++){double y=(j-(ny-1)*.5)*dx,vol=(mass[i*ny+j]/rho-thickness)*dx;first+=vol*y;second+=vol*y*y;}double center=deposited>1e-15?first/deposited:0.;moments[(sample*nx+i)*2]=float(center);moments[(sample*nx+i)*2+1]=float(deposited>1e-15?std::sqrt(std::max(0.,second/deposited-center*center)):.00165);}
  double* q=ledger+sample*8;q[0]=time;q[1]=Ein;q[2]=Eout;q[3]=stored;q[4]=tmax;q[5]=liquid;q[6]=Min;q[7]=Espill;sample++;
 };
 for(int j=0;j<ny;j++){double y=(j-(ny-1)*.5)*dx;gy[j]=std::exp(-.5*y*y/(sigma_y*sigma_y));gw[j]=std::exp(-.5*y*y/(.00165*.00165));}
 save(0.);
 int last_source=0;for(int i=0;i<nsteps;i++)if(powers[i]>1e-12 || mdots[i]>1e-15)last_source=i;
 const int cold_jump=std::max(1,std::min(3,int(.8*dx*dx*rho*470./(4*54.*dt))));
 for(int step=0;step<nsteps;){
  int jump=step>last_source?cold_jump:1;
  jump=std::min(jump,std::min(nsteps-step,stride-step%stride));double localdt=dt*jump;
  double norm=0,normw=0;
  for(int j=0;j<ny;j++){double y=(j-(ny-1)*.5)*dx-across_centers[step];gy[j]=std::exp(-.5*y*y/(sigma_y*sigma_y));gw[j]=std::exp(-.5*y*y/(.00165*.00165));}
  for(int i=0;i<nx;i++){double x=i*dx-centers[step];if(periodic)x-=std::round(x/(nx*dx))*(nx*dx);gx[i]=std::exp(-.5*x*x/(sigma_x*sigma_x));for(int j=0;j<ny;j++){norm+=gx[i]*gy[j]*area;normw+=gx[i]*gw[j]*area;}}
  // The wire is heated/melted by the same electrical energy budget. Add its
  // hot enthalpy locally and subtract that quantity from direct arc heating.
  double wireheat=std::min(powers[step],mdots[step]*hdrop);
  double direct=std::max(0.,powers[step]-wireheat),loss=0;
  const double pi=3.14159265358979323846;
  double heatnorm=periodic?norm:std::max(norm,2*pi*sigma_x*sigma_y);
  double spill=direct*(1-norm/std::max(heatnorm,1e-30));
  for(int z=0;z<n;z++){double k=std::clamp(54.-.022*(T[z]-Ta),24.,54.);conduct[z]=k*mass[z]/rho;}
  for(int i=0;i<nx;i++)for(int j=0;j<ny;j++){
   int z=i*ny+j;double t=T[z],flux=0;
   const int inds[4]={(i?i-1:(periodic?nx-1:0))*ny+j,(i+1<nx?i+1:(periodic?0:nx-1))*ny+j,i*ny+(j?j-1:0),i*ny+(j+1<ny?j+1:ny-1)};
   for(int a:inds){double face=2*conduct[z]*conduct[a]/std::max(1e-12,conduct[z]+conduct[a]);flux+=face*(T[a]-t)/area;}
   double radiation=2*(15.*(t-Ta)+.65*5.670374419e-8*(std::pow(t,4)-std::pow(Ta,4)));
   double source=direct*gx[i]*gy[j]/std::max(heatnorm,1e-30)+wireheat*gx[i]*gw[j]/std::max(normw,1e-30);
   next[z]=E[z]+localdt*(flux+source-radiation);
   mass[z]+=localdt*mdots[step]*gx[i]*gw[j]/std::max(normw,1e-30);
   loss+=radiation*area;
  }
  E.swap(next);Ein+=powers[step]*localdt;Eout+=(loss+spill)*localdt;Espill+=spill*localdt;Min+=mdots[step]*localdt;
  for(int z=0;z<n;z++){T[z]=t_of_h(E[z]/mass[z]);peak[z]=std::max(peak[z],T[z]);if(!std::isfinite(T[z]))return -1;}
  step+=jump;
  if(step%stride==0 || step==nsteps){if(sample>=ns)return -2;save(step*dt);}
 }
 return sample;
}
