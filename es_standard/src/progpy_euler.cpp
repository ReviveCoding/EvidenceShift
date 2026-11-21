#include <cmath>
#include <algorithm>

// Euler integration of the NASA ProgPy BatteryElectroChemEOD equations for many
// independent initial states. Parameter values and the initial states come from
// the installed reference model. No fitted or data-dependent coefficients.
struct Param {
    double vb, vs, diffusion, qsmax, alpha, sn, sp, kn, kp, ro, to, tsn, tsp;
    double temp0, un, up, r, f, mc, tau, threshold;
};
static double redlich(double x, const double *a) {
    const double u = 2*x-1;
    double p = a[12], dp = 0;
    for (int k=11;k>=0;--k) { dp = dp*u+p; p = p*u+a[k]; }
    return u*p - 2*x*(1-x)*dp;
}
static double voltage(const double *s, const Param& p, const double *an, const double *ap) {
    const double n = s[5]/p.qsmax, b = s[7]/p.qsmax;
    if (!(0<n && n<1 && 0<b && b<1)) return NAN;
    const double thermal = p.r*s[0]/p.f;
    return (p.up + thermal*std::log((1-b)/b) + redlich(b,ap)/p.f)
         - (p.un + thermal*std::log((1-n)/n) + redlich(n,an)/p.f)
         - s[1]-s[2]-s[3];
}
extern "C" void run_euler(int rows, const double *initial, const double *load,
        const double *params, const double *an, const double *ap,
        int dt, int horizon, double *times, int *status) {
    const Param p = {params[0],params[1],params[2],params[3],params[4],params[5],
        params[6],params[7],params[8],params[9],params[10],params[11],params[12],
        params[13],params[14],params[15],params[16],params[17],params[18],params[19],params[20]};
    for (int k=0;k<rows;++k) {
        double s[8];
        std::copy(initial+8*k,initial+8*(k+1),s);
        const double i = load[k];
        double prior = voltage(s,p,an,ap);
        times[k]=horizon; status[k]=2;
        if (!std::isfinite(prior)) { status[k]=3; continue; }
        if (prior<=p.threshold) { times[k]=0; status[k]=1; continue; }
        for (int t=0;t<horizon;t+=dt) {
            const double n=s[5]/p.qsmax, b=s[7]/p.qsmax;
            const double jn = p.kn*std::pow((1-n)*n,p.alpha);
            const double jp = p.kp*std::pow((1-b)*b,p.alpha);
            const double part = p.r*s[0]/(p.f*p.alpha);
            const double sn = part*std::asinh(i/(p.sn*(jn+jn)));
            const double sp = part*std::asinh(i/(p.sp*(jp+jp)));
            const double dn=(s[4]/p.vb - s[5]/p.vs)/p.diffusion;
            const double dp=(s[6]/p.vb - s[7]/p.vs)/p.diffusion;
            const double heat=(s[1]+s[2]+s[3])*i/p.mc+(p.temp0-s[0])/p.tau;
            s[0]+=dt*heat; s[1]+=dt*(i*p.ro-s[1])/p.to;
            s[2]+=dt*(sn-s[2])/p.tsn; s[3]+=dt*(sp-s[3])/p.tsp;
            s[4]-=dt*dn; s[5]+=dt*(dn-i); s[6]-=dt*dp; s[7]+=dt*(i+dp);
            const double v=voltage(s,p,an,ap);
            if (!std::isfinite(v)) { status[k]=3; break; }
            if (v<=p.threshold) {
                times[k]=t+dt*(prior-p.threshold)/(prior-v); status[k]=0; break;
            }
            prior=v;
        }
    }
}
