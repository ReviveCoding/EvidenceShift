#include <array>
#include <cmath>
#include <algorithm>
struct Gauss{double mu[6]={};double P[6][6]={};};
static constexpr double bins[3]={-1.090799324,0.,1.090799324};
struct Tree{
 int h; const double *jobs;double cap,fee=1.2,delay=1.05;
 double bestgap=0;int root_query=-1,root_myopic=-1;long leaves=0;
 void update(Gauss& g,int j,double obs,double noise){
  const double innovation=obs-g.mu[j]; double c[6],div=std::max(1.e-12,g.P[j][j]+noise);for(int i=0;i<2*h;i++)c[i]=g.P[i][j];
  for(int i=0;i<2*h;i++){g.mu[i]+=c[i]/div*innovation;}
  for(int i=0;i<2*h;i++)for(int k=0;k<2*h;k++)g.P[i][k]-=c[i]*c[k]/div;
 }
 double decisions(int j,int budget,double qm,double qv,const Gauss& g,double wait,int depth,int* selected=nullptr){
  double best=1e14;double work=jobs[j*4],dl=std::max(0.,jobs[j*4+1]-wait),amp=jobs[j*4+2],rc=jobs[j*4+3];
  for(int a=0;a<3;a++){double rate=a==1?.75:1.;double dur=std::min(work/rate,dl),mult=a==2?0:(a==1?.66:1);
   double expected=0.;
   if(a==2){double q1=std::min(cap,qm+rc);expected=20+4*(qm-q1);if(depth>1)expected+=node(j+1,budget,q1,std::min(.09,qv+.045*.045),g,depth-1,false);}
   else for(double bz:bins){double z=g.mu[j]+bz*std::sqrt(std::max(0.,g.P[j][j]));double need=dur*amp*mult*std::exp(z)/60.;
    Gauss next=g;if(need>0)update(next,j,z,1e-9);
    for(double bq:bins){double q=std::clamp(qm+bq*std::sqrt(qv),0.,cap),used=std::min(q,need);double progress=need>0?std::min(1.,used/need*dur*rate/work):0.;
     double nextq=std::clamp(q-used+rc,0.,cap);double val=20*(1-progress)+100*(need>q+1e-9)+.2*used+4*(q-nextq);
     if(depth>1){double estim=std::clamp(qm-used+rc,0.,cap);val+=node(j+1,budget,estim,std::min(.09,qv+.045*.045),next,depth-1,false);}else leaves++;
     expected+=val/9.;
    }}
   if(expected<best){best=expected;if(selected)*selected=a;}
  }return best;
 }
 double evaltype(int j,int t,int budget,double qm,double qv,const Gauss& g,int depth){
  if(!t)return decisions(j,budget,qm,qv,g,0,depth);double ev=fee;
  for(double b:bins){
   Gauss next=g;double m=qm,var=qv;
   if(t==1){double s=.033*.033;double gain=qv/(qv+s);m=std::clamp(qm+gain*std::sqrt(qv+s)*b,0.,cap);var=qv*(1-gain);}
   else{int pos=h+j;double s=.15*.15;update(next,pos,g.mu[pos]+b*std::sqrt(g.P[pos][pos]+s),s);}
   ev+=decisions(j,budget-1,m,var,next,delay,depth)/3.;
  }return ev;
 }
 double node(int j,int budget,double qm,double qv,const Gauss& g,int depth,bool root){
  double v[3]={};int top=0;int k=budget>0?3:1;
  for(int t=0;t<k;t++){v[t]=evaltype(j,t,budget,qm,qv,g,depth);if(v[t]<v[top])top=t;}
  if(root){root_query=top;double shortv[3];root_myopic=0;for(int t=0;t<k;t++){shortv[t]=evaltype(j,t,budget,qm,qv,g,1);if(shortv[t]<shortv[root_myopic])root_myopic=t;}bestgap=v[root_myopic]-v[top];}
  return v[top];
 }
};
extern "C" void solve(int n,int h,const double *all,const double *cap,const double *prior,double *out){
 for(int i=0;i<n;i++){Tree t;t.h=h;t.jobs=all+i*h*4;t.cap=cap[i];Gauss g;
  for(int j=0;j<h;j++)for(int k=0;k<h;k++){double d=(j-k)/2.8,K=.035*std::exp(-d*d/2)+.011*(j==k);g.P[j][k]=K;g.P[j+h][k+h]=g.P[j][k+h]=g.P[j+h][k]=.5*K;}
  double v=t.node(0,1,prior[i],.21*.21,g,h,true);out[i*5]=v;out[i*5+1]=t.root_query;out[i*5+2]=t.root_myopic;out[i*5+3]=t.bestgap;out[i*5+4]=t.leaves;
 }
}

extern "C" void recourse(int n,int h,int j,int actionmode,const double* jobs,const double* cap,const double* mean,const double* var,const double* mu,const double* P,const int* budget,const double* wait,int* result){
 for(int i=0;i<n;i++){Tree t;t.h=h;t.jobs=jobs+i*h*4;t.cap=cap[i];Gauss g;for(int a=0;a<2*h;a++){g.mu[a]=mu[i*2*h+a];for(int b=0;b<2*h;b++)g.P[a][b]=P[(i*2*h+a)*2*h+b];}
 if(actionmode){int a=0;t.decisions(j,budget[i],mean[i],var[i],g,wait[i],h-j,&a);result[i]=a;}else{t.node(j,budget[i],mean[i],var[i],g,h-j,true);result[i]=t.root_query;}}
}
