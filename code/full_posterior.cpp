// Numerical posterior over every subset. Compile this file alone, it includes the pair integrator.
#include "pair_layer.cpp"
#include <cstdio>
namespace iso {
constexpr int L=6, S=64;
struct V {
    double x,y;
    V operator+(V a)const{return {x+a.x,y+a.y};}
    V operator-(V a)const{return {x-a.x,y-a.y};}
    V operator*(double a)const{return {x*a,y*a};}
    V &operator+=(V a){x+=a.x;y+=a.y;return *this;}
    double dot(V a)const{return x*a.x+y*a.y;}
    double norm2()const{return dot(*this);}
    double cross(V a)const{return x*a.y-y*a.x;}
};
struct Node {
    int n,i[L]; V dual[L],sum;
    Pair p;
    double lower[L],upper[L];
    bool slow;
};
struct Model{
    V w[L],u[L];
    Node a[S];
    double len[L],prior[S];
    int l,end,order;
    const double *nodes,*weights;
    Model(int l,const double *W,double sd,double prob,const double *nodes,const double *weights,int order):
        l(l),end(1<<l),order(order),nodes(nodes),weights(weights){
        for(int i=0;i<l;i++){
            w[i]={W[i]/sd,W[l+i]/sd};
            len[i]=std::sqrt(w[i].norm2()); u[i]=w[i]*(1/len[i]);
        }
        for(int mask=0;mask<end;mask++){
            Node &t=a[mask]; t.n=0;t.sum={};t.slow=false;
            double xx=0.,xy=0.,yy=0.;
            for(int i=0;i<l;i++)if(mask&(1<<i)){
                t.i[t.n++]=i;t.sum+=w[i];
                xx+=sq(w[i].x);xy+=w[i].x*w[i].y;yy+=sq(w[i].y);
            }
            prior[mask]=std::pow(prob/(1.-prob),t.n);
            if(t.n<2)continue;
            double det=0.;
            for(int m=0;m<t.n;m++){
                int i=t.i[m];t.lower[i]=0;t.upper[i]=0;
                for(int k=0;k<t.n;k++){
                    int j=t.i[k];double v=u[i].cross(w[j]);
                    t.lower[i]+=std::min(0.,v);t.upper[i]+=std::max(0.,v);
                    if(k>m)det+=sq(w[i].cross(w[j]));
                }
            }
            if(t.n==2){
                int i=t.i[0],j=t.i[1];
                if(len[i]>len[j])std::swap(i,j);
                Pair &p=t.p;p.i=i;p.j=j;p.na=len[i];p.nb=len[j];
                p.par=w[i].dot(u[j]);
                V axis={-u[j].y,u[j].x};
                if(axis.dot(w[i])<0)axis=axis*(-1);
                p.cross=axis.dot(w[i]);p.axis[0]=axis.x;p.axis[1]=axis.y;
                if(p.cross<1e-12*p.na)p.cross=0;
                t.slow=p.cross<.008*p.na;
                if(!t.slow){
                    double d=w[i].cross(w[j]);
                    t.dual[i]={w[j].y/d,-w[j].x/d};t.dual[j]={-w[i].y/d,w[i].x/d};
                }
            }else{
                for(int m=0;m<t.n;m++){
                    int i=t.i[m];
                    t.dual[i]={(yy*w[i].x-xy*w[i].y)/det,(xx*w[i].y-xy*w[i].x)/det};
                }
            }
        }
    }
    Term coords(V h, const Pair& p){
        Term t;t.he=h.dot(u[p.j]);t.hp=p.axis[0]*h.x+p.axis[1]*h.y;
        t.r=0.;t.d=nearest(t.hp,t.he,p);return t;
    }
    // Hard MAP support using marginalized evidence. Compare amplitude estimators
    // while holding the winning support fixed. Always include the empty support.
    int hard(V h,double *out){
        double best=h.norm2();
        Term terms[S];
        for(int m=1;m<end;m++){
            auto &t=a[m];auto &b=terms[m];
            if(t.n==1){
                int i=t.i[0];b.he=h.dot(u[i]);
                b.d=sq(h.cross(u[i]))+sq(b.he-clip(b.he,0.,len[i]));
            }else if(t.n==2)b=coords(h,t.p);
            else continue;
            best=std::min(best,b.d);
        }
        double mx=std::exp(-.5*(h.norm2()-best)),ma=0.,mb=0.,F=mx;
        int idx=0;
        double mean[L]={};
        for(int m=1;m<end;m++){
            Node &t=a[m];Term &b=terms[m];
            if(t.n>2||b.d>best+180.)continue;
            Integral r;
            if(t.n==1){
                int i=t.i[0];Trunc v=line(b.he,len[i]);
                double q=v.mass*std::exp(-.5*(b.d-best));
                r={q,q*v.mean,0.};mean[i]+=prior[m]*r.ma;
            }else{
                r=integrate(t.p,b,best,nodes,weights,order);
                mean[t.p.i]+=prior[m]*r.ma;mean[t.p.j]+=prior[m]*r.mb;
            }
            F+=prior[m]*r.mass;
            if(r.mass*prior[m]>mx){
                mx=r.mass*prior[m];idx=m;ma=r.ma/r.mass;mb=r.mb/r.mass;
            }
        }
        if(!(F>0.)||!std::isfinite(F))return -1;
        // [mixture mean, winning support mean, clipped pseudoinverse, support, confidence]
        for(int i=0;i<l;i++)out[i]=mean[i]/F;
        for(int i=l;i<3*l;i++)out[i]=0;
        out[3*l]=idx;out[3*l+1]=mx/F;
        Node &t=a[idx];
        if(t.n==1){
            int i=t.i[0];out[l+i]=ma;out[2*l+i]=clip(terms[idx].he/len[i],0.,1.);
        }else if(t.n==2){
            int i=t.p.i,j=t.p.j;
            out[l+i]=ma;out[l+j]=mb;
            if(t.p.cross>1e-10*t.p.na){
                double x=terms[idx].hp/t.p.cross;
                out[2*l+i]=clip(x,0.,1.);out[2*l+j]=clip((terms[idx].he-t.p.par*x)/t.p.nb,0.,1.);
            }else{
                double k=terms[idx].he/(sq(t.p.par)+sq(t.p.nb));
                out[2*l+i]=clip(k*t.p.par,0.,1.);out[2*l+j]=clip(k*t.p.nb,0.,1.);
            }
        }
        return 0;
    }
};
}
EXPORT int cap(int l,int n,const double *W,const double *H,double sd,double prob,const double *nodes,
    const double *weights,int order,double *out){
    if(l>6||l<2)return -1;
    iso::Model model(l,W,sd,prob,nodes,weights,order);
    for(int m=0;m<n;m++)if(model.hard({H[2*m]/sd,H[2*m+1]/sd},out+m*(3*l+2)))return m+1;
    return 0;
}

// Full two-coordinate posterior. Free columns and columns fixed to one
// index the faces of a cube. No support with k>2 is discarded by cardinality.
namespace iso {
constexpr int DIM=1+L+L*(L+1)/2;
constexpr int NODES=729;
inline int ix(int i,int j){if(i<j)std::swap(i,j);return 1+L+i*(i+1)/2+j;}
struct Field {
    double q;V g;  // Unnormalized moment and derivative w.r.t. h/sigma
    void add(Field f,double s) {q+=f.q*s;g+=f.g*s;}
};
struct State {int epoch=0;bool live;Field f[DIM];};
struct All:Model{
    int epoch=0;
    std::vector<State> memo;
    V pos[S],h;
    int basis[S];
    bool second;
    double dropped=0.;
    All(int l,const double *W,double sd,double prob,const double *nodes,const double *weights,int order,bool second):
     Model(l,W,sd,prob,nodes,weights,order),memo(NODES),second(second){
        for(int i=0;i<end;i++){
            int id=0,b=1;for(int j=0;j<l;j++,b*=3)if(i&(1<<j))id+=b;
            basis[i]=id;pos[i]=a[i].sum;
        }
    }
    void segment(V x,int i,Field *f){
        double y=u[i].dot(x),b=len[i],r=clip(y,0.,b);
        V off=x-u[i]*y;
        double d=off.norm2()+sq(y-r);
        if(d>178.){f[0]=f[1]=f[2]={};return;}
        Trunc q=line(y,b);
        double left=std::exp(-.5*x.norm2()),right=std::exp(-.5*(x-w[i]).norm2());
        double m=q.mass*std::exp(-.5*d),m1=m*q.mean,m2=(y*b*m1+m-right)/sq(b);
        f[0]={m,u[i]*((left-right)/b)-off*m};
        f[1]={m1,u[i]*((m-right)/b)-off*m1};
        f[2]={m2,u[i]*((2*m1-right)/b)-off*m2};
    }
    // Direct line integration is stable through exactly parallel pairs.
    void direct(const Pair &p,V x,Field *f){
        int i=p.i,j=p.j;
        int idx[]={0,1+i,1+j,ix(i,i),ix(i,j),ix(j,j)};
        for(int k:idx)f[k]={};
        double b[12]={0.,1.};int nb=2;
        double y=x.dot(u[j]),z=x.x*p.axis[0]+x.y*p.axis[1];
        auto cut=[&](double s){if(s>0. && s<1.)b[nb++]=s;};
        if(std::abs(p.par)>1e-12)
            for(double s:{-12.,0.,12.,p.nb-12.,p.nb,p.nb+12.})cut((y-s)/p.par);
        if(p.cross>1e-14)for(double v:{-12.,0.,12.})cut((z-v)/p.cross);
        std::sort(b,b+nb);
        for(int k=1;k<nb;k++){
            double lo=b[k-1],hi=b[k],mid=.5*(lo+hi),t=y-mid*p.par;
            if(hi<=lo||t< -12.||t>p.nb+12.||std::abs(z-mid*p.cross)>12.)continue;
            double rate=(t<12.||t>p.nb-12.)?p.na:p.cross;
            int panels=std::max(1,(int)std::ceil(rate*(hi-lo)/4.));
            double step=(hi-lo)/panels;
            for(int a=0;a<panels;a++)for(int q=0;q<order;q++){
                double r=lo+(a+nodes[q])*step,beta=weights[q]*step;
                Field v[3];segment(x-w[i]*r,j,v);
                f[0].add(v[0],beta);f[1+i].add(v[0],beta*r);f[1+j].add(v[1],beta);
                if(second){
                    f[ix(i,i)].add(v[0],beta*r*r);
                    f[ix(i,j)].add(v[1],beta*r);
                    f[ix(j,j)].add(v[2],beta);
                }
            }
        }
    }
    Field *state(int m,int fixed){
        State &st=memo[basis[m]+2*basis[fixed]];
        if(st.epoch==epoch)return st.live?st.f:nullptr;
        st.epoch=epoch;st.live=false;
        const Node &z=a[m];V x=h-pos[fixed];Field *f=st.f;
        if(z.n==1){
            Field e[3];int i=z.i[0];segment(x,i,e);
            if(e[0].q<=0)return nullptr;
            f[0]=e[0];f[1+i]=e[1];if(second)f[ix(i,i)]=e[2];
            st.live=true;return f;
        }
        // Each outward normal of the zonotope is perpendicular to a column.
        for(int j=0;j<z.n;j++){
            int i=z.i[j];double d=u[i].cross(x);
            if(d<z.lower[i]-12.||d>z.upper[i]+12.)return nullptr;
        }
        if(z.n==2){
            const Pair &p=z.p;Term t=coords(x,p);
            if(t.d>144.)return nullptr;
            if(z.slow){
                direct(p,x,f);st.live=f[0].q>0.;return st.live?f:nullptr;
            }
            Integral r=integrate(p,t,0.,nodes,weights,order);
            if(!(r.mass>0.))return nullptr;
            f[0].q=r.mass;f[1+p.i].q=r.ma;f[1+p.j].q=r.mb;
        }
        Field *left[L],*right[L];
        for(int k=0;k<z.n;k++){
            int i=z.i[k],s=m^(1<<i);
            left[i]=state(s,fixed);right[i]=state(s,fixed|(1<<i));
        }
        // For A=integral x^alpha phi(y-Wx) dx, integration by parts
        // gives W^T grad A from the faces and moments of lower degree.
        // (k+degree-2) A = sum upper faces + y.grad A + Laplacian A.
        // The Laplacian uses the same face formula applied to grad A.
        auto calc=[&](int a,int b){
            int degree=(a>=0)+(b>=0),idx=degree==0?0:(degree==1?1+a:ix(a,b));
            V grad={};double top=0.,lap=0.;
            for(int k=0;k<z.n;k++){
                int i=z.i[k];
                int al=(a==i)+(b==i);
                int other=i==a?b:a;
                int low=other>=0?1+other:0;
                int high=al==0?idx:(al==2?0:low);
                Field val={};
                if(right[i]){val=right[i][high];top+=val.q;val.q=-val.q;val.g=val.g*(-1);}
                if(!al){if(left[i])val.add(left[i][idx],1.);}
                else val.add(f[low],double(al));
                grad+=z.dual[i]*val.q;
                if(z.n>2)lap+=z.dual[i].dot(val.g);
            }
            f[idx].g=grad;
            if(z.n>2)f[idx].q=(top+x.dot(grad)+lap)/(z.n+degree-2);
            else if(degree==2)f[idx].q=z.dual[a].dot(x*f[1+b].q+f[1+b].g);
        };
        calc(-1,-1);
        if(f[0].q<=0.) {
            dropped=std::max(dropped,-f[0].q);
            return nullptr;
        }
        for(int k=0;k<z.n;k++)calc(z.i[k],-1);
        if(second)for(int j=0;j<z.n;j++)
            for(int k=0;k<=j;k++)calc(z.i[j],z.i[k]);
        st.live=true;
        return f;
    }

    int run(V x,double sd,double *out,double *detail,const double *v,double *dh,double *dw,double *gl,double *gs){
        ++epoch;h=x;
        Field empty={std::exp(-.5*x.norm2()),{}};
        empty.g=x*(-empty.q);
        Field *states[S];states[0]=&empty;
        double F=0.,max=-1.,p3=0.;int winner=0;
        for(int i=0;i<l;i++)out[i]=0.;
        for(int m=0;m<end;m++){
            Field *f=m?state(m,0):states[0];states[m]=f;
            double r=f?f[0].q*prior[m]:0.;
            if(detail)detail[l+4+m]=r;
            if(!f)continue;
            if(r>max){max=r;winner=m;}
            F+=r;if(a[m].n>2)p3+=r;
            for(int j=0;j<a[m].n;j++){
                int i=a[m].i[j];out[i]+=prior[m]*f[1+i].q;
            }
        }
        if(!(F>0.)||!std::isfinite(F))return -1;
        double c=0.;
        for(int i=0;i<l;i++){
            out[i]/=F;
            if(v)c-=v[i]*out[i];
            if(!std::isfinite(out[i])||out[i]<-1e-4||out[i]>1.0001)return -2;
        }
        if(detail){
            for(int i=0;i<l;i++)detail[i]=(winner&(1<<i))?states[winner][1+i].q/states[winner][0].q:0.;
            detail[l]=winner;detail[l+1]=max/F;detail[l+2]=p3/F;detail[l+3]=F;
            for(int i=0;i<end;i++)detail[l+4+i]/=F;
        }
        if(!v)return 0;
        V g={},gv[L]={};
        for(int m=0;m<end;m++){
            if(!states[m])continue;
            Field *f=states[m];const Node &z=a[m];double scale=prior[m]/F;
            Field b={};b.add(f[0],c);
            for(int j=0;j<z.n;j++){int i=z.i[j];b.add(f[1+i],v[i]);}
            g+=b.g*scale;
            *gl+=scale*z.n*b.q;
            for(int j=0;j<z.n;j++){
                int i=z.i[j];V a1=f[1+i].g*c;
                for(int k=0;k<z.n;k++){
                    int t=z.i[k];a1+=f[ix(i,t)].g*v[t];
                }
                gv[i]+=a1*(-scale);
            }
        }
        *gs-=g.dot(x);dh[0]=g.x/sd;dh[1]=g.y/sd;
        for(int i=0;i<l;i++){
            dw[i]+=gv[i].x/sd;dw[l+i]+=gv[i].y/sd;
            *gs-=gv[i].dot(w[i]);
        }
        return 0;
    }
};
}
EXPORT int allsets(int l,int n,const double *W,const double *H,double sd,double prob,const double *nodes,
    const double *weights,int order,double *out,double *detail,const double *up,double *dh,double *dw,double *gl,double *gs,double *drop){
    if(l>6||l<2||sd<=0.||prob<=0.||prob>=1.)return -1;
    iso::All model(l,W,sd,prob,nodes,weights,order,up!=nullptr);
    for(int m=0;m<n;m++){
        int status=model.run({H[2*m]/sd,H[2*m+1]/sd},sd,out+m*l,detail?detail+m*(l+4+(1<<l)):nullptr,
            up?up+m*l:nullptr,dh?dh+2*m:nullptr,dw,gl,gs);
        if(status)return (status==-1?1:-1)*(m+1);
    }
    *drop=model.dropped;
    return 0;
}
