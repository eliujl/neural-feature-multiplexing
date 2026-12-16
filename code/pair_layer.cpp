// Gaussian support integrator with a two-dimensional posterior derivative. In coordinates
// scaled by 1/sigma, drop the shared Gaussian normalization and empty prior.
// A common exponent shift prevents underflow far from all two-column regions.
#include <cmath>
#include <algorithm>
#include <array>
#include <vector>
#include <limits>
#if defined(_WIN32)
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif
namespace {
constexpr int MAXL=16, MAXN=6;
constexpr double root2pi=2.5066282746310005;
inline double sq(double a){return a*a;}
inline double clip(double x,double a,double b){return std::max(a,std::min(b,x));}
inline double tail(double x){return .5*std::erfc(x*.70710678118654752);}
inline double mills(double x){
    // Integral of exp(-xt-t^2/2) on the positive half-line.
    if(x<8.)return root2pi*std::exp(.5*x*x)*tail(x);
    double r=0; for(int i=12;i>0;i--) r=i/(x+r);
    return 1/(x+r);
}
struct Trunc { double mass,mean; };
// integral on b in [0,1] of exp(-((b*l-h)^2 - distance^2)/2)
inline Trunc line(double h,double l){
    if(l<1e-12) return {1.,.5};
    bool flip=h>l*.5;
    double x=flip?l-h:h;
    double m,r;
    if(x>=0){
        double f=x>8.6?0.:tail(x),g=l-x>8.6?0.:tail(l-x);
        m=root2pi*(1.-f-g);
        r=(x+((f==0.?0.:std::exp(-.5*x*x))-(g==0.?0.:std::exp(-.5*sq(l-x))))/m)/l;
    }else{
        double d=-x;
        double e=(d+.5*l)*l;
        double t=e>40.?0.:std::exp(-e);
        m=mills(d)-(t? t*mills(d+l):0.);
        r=(-d-std::expm1(-e)/m)/l;
    }
    r=clip(r,0.,1.);
    return {m/l,flip?1-r:r};
}
struct Pair{int i,j;double par,cross,nb,na,axis[MAXN];};
struct Term{double d,hp,he,r;};
inline double cost(double a,double c,double p,double l,double hp,double he){
    double b=he-p*a;
    return sq(hp-c*a)+sq(b-clip(b,0,l));
}
// nearest point in a parallelogram (a segment for rank one).
inline double nearest(double hp,double he,const Pair& q){
    double c=q.cross,p=q.par,l=q.nb;
    if(c>0 && hp>=0 && hp<=c){
        double x=he-p*hp/c;
        if(x>=0 && x<=l)return 0.;
    }
    double best=std::min(cost(0,c,p,l,hp,he),cost(1,c,p,l,hp,he));
    double dot=hp*c+he*p;
    double norm=c*c+p*p;
    if(norm>0)for(int k=0;k<2;k++){
        double x=clip((dot-k*(l*p))/norm,0.,1.);
        best=std::min(best,sq(hp-c*x)+sq(he-l*k-p*x));
    }
    return best;
}
struct Integral { double mass,ma,mb; };
// Use the longitudinal column as the closed-form inner integral.
// Split into outside / transition / interior pieces in the other amplitude.
// In the interior, integrate the first amplitude analytically too.
inline Integral integrate(const Pair& q,const Term& t,double shift,const double *nodes,const double *weights,int order){
    double c=q.cross,p=q.par,l=q.nb,hp=t.hp,he=t.he;
    double C=order<9?60.:180.,B=order<9?7.:11.;
    double d0=t.r-shift;
    if(c>0 && hp>B && hp<c-B){
        double a=hp/c, b=he-p*a, m=B*q.na/c;
        if(b>m && b<l-m){
            double f=(root2pi*root2pi)*std::exp(-.5*d0)/(c*l);
            return {f,f*a,f*b/l};
        }
    }
    double br[8]={0,1};int nb=2;
    if(std::abs(p)>1e-14){
        double cuts[6]={-B,0.,B,l-B,l,l+B};
        for(double cut:cuts){
            double a=(he-cut)/p;
            if(a>0 && a<1)br[nb++]=a;
        }
    }
    std::sort(br,br+nb);
    double f=0,fa=0,fb=0;
    for(int k=1;k<nb;k++){
        double lo=br[k-1],hi=br[k];
        if(hi<=lo)continue;
        double mid=.5*(lo+hi), v=he-p*mid;
        bool outside=v<0 || v>l;
        double base=v<0?0.:l;
        double q2=c*c+(outside?p*p:0.);
        double q1=hp*c+(outside?(he-base)*p:0.);
        double a=q2>1e-26?clip(q1/q2,lo,hi):mid;
        double d=d0+sq(hp-c*a)+(outside?sq(he-p*a-base):0.);
        if(d>C)continue;
        double slope=q2*a-q1;
        if(q2>1e-26){
            double avail=C-d;
            double range=avail/(std::abs(slope)+std::sqrt(std::max(0.,slope*slope+q2*avail))+1.e-300);
            if(slope>=0)hi=std::min(hi,a+range);
            if(slope<=0)lo=std::max(lo,a-range);
            double broad=std::sqrt(avail/q2);
            lo=std::max(lo,a-broad);hi=std::min(hi,a+broad);
        }
        double len=hi-lo;
        if(len<=0) continue;
        if(v>B && v<l-B && c*len>1e-7){
            Trunc part=line(hp-c*lo,c*len);
            double A=lo+len*part.mean;
            double g=len*part.mass*root2pi/l*std::exp(-.5*d);
            f+=g;fa+=g*A;fb+=g*(he-p*A)/l;continue;
        }
        // Resolve both the Gaussian peak and narrow smoothed edges of the inner integral.
        double rate=std::max(std::sqrt(q2),std::abs(p));
        int panels=std::max(1,(int)std::ceil(len*rate/(order<9?4.:5.)));
        if(v>B && v<l-B)panels=1;
        double width=len/panels;
        for(int b=0;b<panels;b++){
            double left=lo+b*width;
            for(int m=0;m<order;m++){
                double x=left+width*nodes[m], y=he-p*x;
                double diff=d0+sq(hp-c*x)+sq(y-clip(y,0.,l));
                if(diff>C)continue;
                Trunc T=line(y,l);
                double g=width*weights[m]*std::exp(-.5*diff)*T.mass;
                f+=g;fa+=g*x;fb+=g*T.mean;
            }
        }
    }
    return {f,fa,fb};
}
}
// For a segment in standardized coordinates, return shifted mass and
// unnormalized first and second moments. The second follows by integration by parts.
struct Moments { double m,x,xx; };
inline Moments edge(double h0,double h1,const double *axis,double norm,double shift,double C){
    double along=h0*axis[0]+h1*axis[1], off=h0*axis[1]-h1*axis[0];
    double d=sq(off)+sq(along-clip(along,0,norm))-shift;
    if(d>C)return {0,0,0};
    auto t=line(along,norm);
    double mass=std::exp(-.5*d)*t.mass;
    double right=std::exp(-.5*(sq(off)+sq(along-norm)-shift));
    double m1=mass*t.mean;
    double m2=(along*norm*m1+mass-right)/sq(norm);
    return {mass,m1,clip(m2,0.,m1)};
}
EXPORT int solve(int n,int l,int M,const double *W,const double *H,double sigma,double prob,
                 const double *nodes,const double *weights,int order,double *out,
                 const double *up,double *gradH,double *gradW){
    if(up && n!=2)return -4;
    if(l>MAXL || n>MAXN || n<1 || l<1 || sigma<=0 || !(prob>0 && prob<1))return -1;
    double w[MAXL][MAXN]={},e[MAXL][MAXN]={},norm[MAXL]={};
    for(int i=0;i<l;i++){
        for(int k=0;k<n;k++) {w[i][k]=W[k*l+i]/sigma;norm[i]+=sq(w[i][k]);}
        norm[i]=std::sqrt(norm[i]);
        if(norm[i]<1e-12)return -2;
        for(int k=0;k<n;k++)e[i][k]=w[i][k]/norm[i];
    }
    Pair pairs[MAXL*MAXL];int P=0;
    for(int i=0;i<l;i++)for(int j=0;j<i;j++){
        int a=norm[i]<norm[j]?i:j,b=a==i?j:i;
        Pair &q=pairs[P++];q.i=a;q.j=b;q.na=norm[a];q.nb=norm[b];q.par=0.;q.cross=0.;
        for(int k=0;k<n;k++)q.par+=w[a][k]*e[b][k];
        for(int k=0;k<n;k++){q.axis[k]=w[a][k]-q.par*e[b][k];q.cross+=sq(q.axis[k]);}
        q.cross=std::sqrt(q.cross);
        if(n==1 || q.cross<1e-12*q.na){q.cross=0.;for(int k=0;k<n;k++)q.axis[k]=0.;}
        else for(int k=0;k<n;k++)q.axis[k]/=q.cross;
    }
    double odds=prob/(1-prob),C=order<9?60.:180.;
    for(int m=0;m<M;m++){
        double h[MAXN],yh[MAXL]={},dist[MAXL],y[MAXL]={},d=0.;
        for(int k=0;k<n;k++){h[k]=H[m*n+k]/sigma;d+=sq(h[k]);}
        double best=d;
        for(int i=0;i<l;i++){
            for(int k=0;k<n;k++)yh[i]+=h[k]*e[i][k];
            dist[i]=std::max(0.,d-sq(yh[i]))+sq(yh[i]-clip(yh[i],0.,norm[i]));
            best=std::min(best,dist[i]);
        }
        Term terms[MAXL*MAXL];
        for(int a=0;a<P;a++){
            Pair &q=pairs[a];Term &t=terms[a];t.he=yh[q.j];t.hp=0.;
            for(int k=0;k<n;k++) t.hp+=q.axis[k]*h[k];
            t.r=(n==2 && q.cross>0)?0.:std::max(0.,d-t.he*t.he-t.hp*t.hp);
            t.d=t.r+nearest(t.hp,t.he,q);
            best=std::min(best,t.d);
        }
        double mass=d>best+C?0.:std::exp(-.5*(d-best));
        for(int i=0;i<l;i++)if(dist[i]<=best+C){
            Trunc v=line(yh[i],norm[i]);
            double f=odds*std::exp(-.5*(dist[i]-best))*v.mass;
            mass+=f;y[i]+=f*v.mean;
        }
        Integral store[MAXL*MAXL];
        for(int a=0;a<P;a++)if(terms[a].d<=best+C){
            Pair &q=pairs[a];
            Integral v=integrate(q,terms[a],best,nodes,weights,order);
            if(up)store[a]=v;
            mass+=odds*odds*v.mass;
            y[q.i]+=odds*odds*v.ma;y[q.j]+=odds*odds*v.mb;
        }
        if(!std::isfinite(mass) || mass<=0)return m+1;
        for(int i=0;i<l;i++)out[m*l+i]=y[i]/mass;
        if(!up)continue;
        // VJP for the normalized mean. With current output mu and upstream v,
        // integrate (v^T x - v^T mu) times the differential of the likelihood.
        // For full-rank pairs, grad_h phi = -W_S^{-T} grad_x phi.
        // Integration by parts requires only moments and the four boundary integrals.
        const double *v=up+m*l;
        double c=0; for(int i=0;i<l;i++)c-=v[i]*out[m*l+i];
        double factor=1./(mass*sigma);
        double *dh=gradH+m*2;
        for(int k=0;k<2;k++)dh[k]=(d>best+C?0.:-c*h[k]*std::exp(-.5*(d-best))*factor);
        for(int i=0;i<l;i++)if(dist[i]<=best+C){
            Moments a=edge(h[0],h[1],e[i],norm[i],best,C);
            double left=d>best+C?0.:std::exp(-.5*(d-best));
            double right=std::exp(-.5*(sq(h[0]-w[i][0])+sq(h[1]-w[i][1])-best));
            double r=(c+v[i])*right;
            for(int k=0;k<2;k++){
                double perp=h[k]-e[i][k]*yh[i],p=e[i][k]/norm[i];
                dh[k]+=factor*odds*(p*(v[i]*a.m-r+c*left)-perp*(c*a.m+v[i]*a.x));
                gradW[k*l+i]-=factor*odds*(p*(c*a.m+2*v[i]*a.x-r)-perp*(c*a.x+v[i]*a.xx));
            }
        }
        for(int a=0;a<P;a++)if(terms[a].d<=best+C){
            int idx[2]={pairs[a].i,pairs[a].j};
            Integral z=store[a];
            if(!z.mass)continue;
            int i=idx[0],j=idx[1];
            double det=w[i][0]*w[j][1]-w[i][1]*w[j][0];
            if(std::abs(det)<1e-9*norm[i]*norm[j])return -5;
            double dual[2][2]={{w[j][1]/det,-w[j][0]/det},{-w[i][1]/det,w[i][0]/det}};
            double mi[2]={z.ma,z.mb};
            double f=c*z.mass+v[i]*z.ma+v[j]*z.mb;
            for(int t=0;t<2;t++){
                int x=idx[t],y=idx[1-t];
                auto left=edge(h[0],h[1],e[y],norm[y],best,C);
                auto right=edge(h[0]-w[x][0],h[1]-w[x][1],e[y],norm[y],best,C);
                double fx=(c+v[x])*right.m+v[y]*right.x;
                double fd=fx-c*left.m-v[y]*left.x;
                double fy=(c+v[x])*right.x+v[y]*right.xx-c*left.x-v[y]*left.xx;
                for(int k=0;k<2;k++){
                    double mult=factor*odds*odds*dual[t][k];
                    dh[k]+=mult*(v[x]*z.mass-fd);
                    gradW[k*l+x]-=mult*(v[x]*mi[t]+f-fx);
                    gradW[k*l+y]-=mult*(v[x]*mi[1-t]-fy);
                }
            }
        }
    }
    return 0;
}
