#include <medusa/Medusa.hpp>
#include <Eigen/SparseCore>
#include <Eigen/SparseLU>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
using Vec = mm::Vec2d;
struct ScaleToRms {
    template<typename vec_t>
    static typename vec_t::scalar_t scale(const vec_t& center, const std::vector<vec_t>& support) {
        if (support.empty()) throw std::runtime_error("empty support for RMS scale");
        typename vec_t::scalar_t sum = 0;
        for (const auto& point : support) {
            const auto dx = point[0]-center[0], dy = point[1]-center[1];
            sum += dx*dx + dy*dy;
        }
        return std::sqrt(sum / static_cast<typename vec_t::scalar_t>(support.size()));
    }
};
using Approx = mm::RBFFD<mm::Polyharmonic<double, 5>, Vec, ScaleToRms>;
using Sparse = Eigen::SparseMatrix<double>;
using Trip = Eigen::Triplet<double>;
namespace fs = std::filesystem;
struct Node { long long id; double x,y; int kind; };
struct Point { double x,y,w; };
struct Result { std::array<double,32> err{}; };
static void need(bool ok, const std::string& what) { if (!ok) throw std::runtime_error(what); }
static double elapsed(Clock::time_point t) { return std::chrono::duration<double>(Clock::now()-t).count(); }
static std::ofstream output(const fs::path& p) {
    need(!fs::exists(p), "refusing to overwrite " + p.string());
    std::ofstream o(p); need(bool(o), "cannot create " + p.string()); o << std::setprecision(17); return o;
}
static bool visible(double ax,double ay,double bx,double by) {
    double vx=bx-ax,vy=by-ay, d=vx*vx+vy*vy;
    double t=d>0 ? -(ax*vx+ay*vy)/d : 0.; t=std::max(0.,std::min(1.,t));
    return std::hypot(ax+t*vx,ay+t*vy)>=.3-1e-12;
}
static std::vector<int> support(const std::vector<Node>& nodes,double x,double y,int k) {
    std::vector<std::pair<double,int>> v; v.reserve(nodes.size());
    for (int i=0;i<(int)nodes.size();++i) if (visible(x,y,nodes[i].x,nodes[i].y)) {
        double dx=nodes[i].x-x,dy=nodes[i].y-y; v.emplace_back(dx*dx+dy*dy,i);
    }
    std::sort(v.begin(),v.end(),[&](const auto& a,const auto& b) {
        return a.first<b.first || (a.first==b.first && nodes[a.second].id<nodes[b.second].id);
    });
    need((int)v.size()>=k,"insufficient visible support");
    std::vector<int> result; result.reserve(k); for (int j=0;j<k;++j) result.push_back(v[j].second); return result;
}
static std::vector<Vec> points(const std::vector<Node>& n,const std::vector<int>& ids) {
    std::vector<Vec> out; out.reserve(ids.size()); for (int i:ids) out.push_back(Vec(n[i].x,n[i].y)); return out;
}
static std::vector<Node> read_cloud(const fs::path& p) {
    std::ifstream in(p); need(bool(in),"cannot open cloud.tsv"); std::vector<Node> rows; std::set<long long> ids;
    Node a; while (in>>a.id>>a.x>>a.y>>a.kind) {
        need(std::isfinite(a.x)&&std::isfinite(a.y)&&ids.insert(a.id).second,"invalid node");
        double r=std::hypot(a.x,a.y); need(r>=.3-1e-10&&r<=1.+1e-10,"cloud outside annulus"); rows.push_back(a);
    }
    need(in.eof(),"malformed cloud.tsv"); int b=0; for(auto& n:rows) b+=(n.kind!=0);
    need(rows.size()==1504&&b==189,"cloud size or boundary count"); return rows;
}
static std::set<long long> read_mask(const fs::path& p,const std::vector<Node>& nodes) {
    std::ifstream in(p); need(bool(in),"cannot open high-mask.tsv");
    std::set<long long> known, interior, selected;
    for (const auto& n:nodes) { known.insert(n.id); if(n.kind==0) interior.insert(n.id); }
    long long id; while(in>>id) {
        need(known.count(id)&&interior.count(id)&&selected.insert(id).second,"unknown, boundary, or duplicate mask ID");
    }
    need(in.eof()&&selected.size()==626,"mask format or count"); return selected;
}
static std::vector<Point> read_query(const fs::path& p,int n) {
    std::ifstream in(p); need(bool(in),"cannot open query "+p.string()); std::vector<Point> q; Point v;
    while(in>>v.x>>v.y>>v.w) { need(std::isfinite(v.x)&&std::isfinite(v.y)&&std::isfinite(v.w)&&v.w>0.,"invalid query"); q.push_back(v); }
    need(in.eof()&&q.size()==(std::size_t)n*n,"query size or format"); return q;
}
static void analytic(double x,double y,std::array<double,32>& u,std::array<double,32>& f) {
    constexpr double a=.09, d=1-a, pi=3.141592653589793238462643383279502884;
    const double s=x*x+y*y,t=(2*s-1-a)/d, slope=2/d;
    const double b=(1-s)*(s-a)/(2*d*d),b1=(1+a-2*s)/(2*d*d),b2=-1/(d*d);
    const double g=1+std::sin(pi*t)/8.,g1=pi*std::cos(pi*t)/8.,g2=-pi*pi*std::sin(pi*t)/8.;
    const double v[4]={1,t,2*t*t-1,4*t*t*t-3*t};
    const double v1[4]={0,1,4*t,12*t*t-3}; const double v2[4]={0,0,4,24*t};
    int col=0; for (int m=6;m<=9;++m) {
        std::complex<double> z=std::pow(std::complex<double>(x,y),m);
        for (int phase=0;phase<2;++phase) for (int j=0;j<4;++j) {
            const double p=v[j]*g, p1=slope*(v1[j]*g+v[j]*g1), p2=slope*slope*(v2[j]*g+2*v1[j]*g1+v[j]*g2);
            const double h=b*p,h1=b1*p+b*p1,h2=b2*p+2*b1*p1+b*p2, harmonic=phase?z.imag():z.real();
            u[col]=h*harmonic; f[col]=-4*((m+1)*h1+s*h2)*harmonic; ++col;
        }
    }
}
static void write_dense(const fs::path& p,const Eigen::MatrixXd& m) {
    auto o=output(p); for(int i=0;i<m.rows();++i) { for(int j=0;j<m.cols();++j) {if(j)o<<'\t'; o<<m(i,j);} o<<'\n'; } need(bool(o),"write dense failed");
}
static void write_sparse(const fs::path& p,const Sparse& m) {
    auto o=output(p); for(int col=0;col<m.outerSize();++col) for(Sparse::InnerIterator it(m,col);it;++it) o<<it.row()<<'\t'<<it.col()<<'\t'<<it.value()<<'\n'; need(bool(o),"write matrix failed");
}
static Result evaluate(const fs::path& in,const fs::path& out,int rule,const std::vector<Node>& nodes,
                       const Eigen::MatrixXd& state,const std::vector<int>& active,int& q8,int& q6,double& seconds, bool uniform) {
    auto t=Clock::now(); auto q=read_query(in/("Q"+std::to_string(rule)+".tsv"),rule);
    auto po=output(out/("Q"+std::to_string(rule)+"-P.tsv"));
    auto pred=output(out/("Q"+std::to_string(rule)+"-prediction.tsv"));
    auto indexes=output(out/("Q"+std::to_string(rule)+"-indices.tsv"));
    for(std::size_t j=0;j<active.size();++j) indexes<<(j?"\t":"")<<active[j]; indexes<<'\n';
    Result result; q8=q6=0;
    for(std::size_t row=0;row<q.size();++row) {
        const auto& v=q[row]; bool high=uniform || v.x*v.x+v.y*v.y>=.7725; int degree=high?8:6,k=high?90:56; high?++q8:++q6;
        auto idx=support(nodes,v.x,v.y,k); auto pos=points(nodes,idx);
        Approx app{mm::Polyharmonic<double,5>(),mm::Monomials<Vec>(degree)};
        app.compute(Vec(v.x,v.y),pos); Eigen::VectorXd w=app.getShape(); need(w.size()==k&&w.allFinite(),"invalid query weights");
        for(int j=0;j<k;++j) po<<row<<'\t'<<idx[j]<<'\t'<<w[j]<<'\n';
        std::array<double,32> truth{},forcing{}; analytic(v.x,v.y,truth,forcing);
        for(std::size_t j=0;j<active.size();++j) {
            int c=active[j]; double value=0.; for(int k1=0;k1<k;++k1) value+=w[k1]*state(idx[k1],c);
            need(std::isfinite(value)&&std::isfinite(truth[c]),"nonfinite query value");
            if(j)pred<<'\t';pred<<value; double e=value-truth[c]; result.err[c]+=v.w*e*e;
        }
        pred<<'\n';
    }
    need(bool(po)&&bool(pred)&&bool(indexes),"query write error");
    for(int c:active) result.err[c]=std::sqrt(result.err[c]); seconds=elapsed(t); return result;
}
static std::string escape(std::string s) { std::string o; for(char c:s) { if(c=='"'||c=='\\')o+='\\'; if(c=='\n') {o+="\\n";continue;} if((unsigned char)c>=32)o+=c; } return o; }
int main(int argc,char** argv) {
    fs::path out; bool output_owned=false; auto start=Clock::now(); double cpu0=double(std::clock())/CLOCKS_PER_SEC;
    try {
        need(argc==4,"usage: validation input_dir output_dir mask|radial|uniform-q8"); fs::path in=argv[1]; out=argv[2];
        const std::string mode=argv[3]; need(mode=="mask"||mode=="radial"||mode=="uniform-q8","unknown mode");
        const bool uniform=mode=="uniform-q8";
        if(!fs::exists(out)) need(fs::create_directories(out),"cannot create output dir");
        need(fs::is_directory(out)&&fs::is_empty(out),"output directory must be empty"); output_owned=true;
        Eigen::setNbThreads(1); auto nodes=read_cloud(in/"cloud.tsv"); std::set<long long> mask; if(mode=="mask") mask=read_mask(in/"high-mask.tsv",nodes); int n=nodes.size();
        std::vector<Trip> trip; trip.reserve(n*132); Eigen::MatrixXd F=Eigen::MatrixXd::Zero(n,32); int high=0,low=0;
        auto astart=Clock::now();
        for(int i=0;i<n;++i) {
            const auto& node=nodes[i]; if(node.kind!=0) {trip.emplace_back(i,i,1.);continue;}
            bool h=mode=="mask" ? mask.count(node.id)!=0 : node.x*node.x+node.y*node.y>=.545; int degree=uniform?8:(h?10:6),k=uniform?90:(h?132:56); if(uniform) h=true; h?++high:++low;
            auto ids=support(nodes,node.x,node.y,k); auto pos=points(nodes,ids);
            Approx app{mm::Polyharmonic<double,5>(),mm::Monomials<Vec>(degree)};
            app.compute(Vec(node.x,node.y),pos); Eigen::VectorXd weights=-app.getShape(mm::Der2<2>(0,0))-app.getShape(mm::Der2<2>(1,1));
            need(weights.size()==k&&weights.allFinite(),"invalid physical weights"); for(int j=0;j<k;++j)trip.emplace_back(i,ids[j],weights[j]);
            std::array<double,32> u{},f{}; analytic(node.x,node.y,u,f); for(int c=0;c<32;++c) {need(std::isfinite(f[c]),"nonfinite RHS");F(i,c)=f[c];}
        }
        if(mode=="mask") need(high==626&&low==689,"physical row counts");
        Sparse A(n,n); A.setFromTriplets(trip.begin(),trip.end()); A.makeCompressed(); double assembly=elapsed(astart);
        write_sparse(out/"matrix.txt",A); write_dense(out/"rhs.tsv",F);
        std::vector<int> free_rows, inverse(n,-1); for(int i=0;i<n;++i)if(nodes[i].kind==0){inverse[i]=free_rows.size();free_rows.push_back(i);}
        std::vector<Trip> reduced_trip; for(int j=0;j<A.outerSize();++j)for(Sparse::InnerIterator it(A,j);it;++it)
            if(inverse[it.row()]>=0 && inverse[it.col()]>=0) reduced_trip.emplace_back(inverse[it.row()],inverse[it.col()],it.value());
        Sparse reduced(free_rows.size(),free_rows.size()); reduced.setFromTriplets(reduced_trip.begin(),reduced_trip.end()); reduced.makeCompressed();
        Eigen::MatrixXd Fr(free_rows.size(),32); for(int i=0;i<(int)free_rows.size();++i)Fr.row(i)=F.row(free_rows[i]);
        auto ft=Clock::now(); Eigen::SparseLU<Sparse> solver; solver.compute(reduced); need(solver.info()==Eigen::Success,"factorization failed"); double factor=elapsed(ft);
        auto st=Clock::now(); Eigen::MatrixXd Ur=solver.solve(Fr); need(solver.info()==Eigen::Success&&Ur.allFinite(),"solve failed");
        Eigen::MatrixXd U=Eigen::MatrixXd::Zero(n,32); for(int i=0;i<(int)free_rows.size();++i)U.row(free_rows[i])=Ur.row(i);
        Eigen::MatrixXd initial=U; write_dense(out/"initial.tsv",initial);
        Eigen::VectorXd rownorm=Eigen::VectorXd::Zero(n); for(int j=0;j<A.outerSize();++j)for(Sparse::InnerIterator it(A,j);it;++it)rownorm[it.row()]+=std::abs(it.value());
        double anorm=rownorm.maxCoeff(), max_initial_back=0,max_final_back=0,max_raw=0; int refined=0;
        auto metrics=[&](int c) {double raw=(A*U.col(c)-F.col(c)).lpNorm<Eigen::Infinity>(); double den=anorm*U.col(c).lpNorm<Eigen::Infinity>()+F.col(c).lpNorm<Eigen::Infinity>();return std::pair<double,double>{raw,den?raw/den:raw};};
        for(int c=0;c<32;++c) {
            auto m=metrics(c); need(std::isfinite(m.first)&&std::isfinite(m.second)&&m.second<=1e-10,"initial backward residual failure"); max_initial_back=std::max(max_initial_back,m.second);
            if(m.first>1e-10) {Eigen::VectorXd residual=F.col(c)-A*U.col(c), reduced_rhs(free_rows.size()); for(int i=0;i<(int)free_rows.size();++i)reduced_rhs[i]=residual[free_rows[i]]; Eigen::VectorXd delta=solver.solve(reduced_rhs); need(solver.info()==Eigen::Success&&delta.allFinite(),"refinement failed"); for(int i=0;i<(int)free_rows.size();++i)U(free_rows[i],c)+=delta[i]; ++refined;}
            m=metrics(c); need(std::isfinite(m.first)&&std::isfinite(m.second)&&m.first<=1e-10&&m.second<=1e-10,"final residual failure");
            max_raw=std::max(max_raw,m.first);max_final_back=std::max(max_final_back,m.second);
            for(int i=0;i<n;++i) if(nodes[i].kind!=0) need(U(i,c)==0.,"nonzero boundary");
        }
        double solve=elapsed(st); write_dense(out/"state.tsv",U);
        std::vector<int> all(32);for(int i=0;i<32;++i)all[i]=i;int n438=0,n436=0,n578=0,n576=0,n798=0,n796=0;double t43=0,t57=0,t79=0;
        auto q43=evaluate(in,out,43,nodes,U,all,n438,n436,t43,uniform); auto q57=evaluate(in,out,57,nodes,U,all,n578,n576,t57,uniform);
        std::vector<int> trigger;for(int c=0;c<32;++c)if(std::abs(q43.err[c]-q57.err[c])>5e-5)trigger.push_back(c);
        Result q79;if(!trigger.empty())q79=evaluate(in,out,79,nodes,U,trigger,n798,n796,t79,uniform);
        auto js=output(out/"native.json");js<<"{\n\"status\":\"ENGINEERING_COMPLETE_PENDING_EVIDENCE_REVIEW\",\"nodes\":"<<n<<(uniform?",\"physical_rows_q8\":":",\"physical_rows_q10\":")<<high<<",\"physical_rows_q6\":"<<low<<",\"Q43_rows_q8\":"<<n438<<",\"Q43_rows_q6\":"<<n436<<",\"Q57_rows_q8\":"<<n578<<",\"Q57_rows_q6\":"<<n576<<",\"Q79_rows_q8\":"<<n798<<",\"Q79_rows_q6\":"<<n796<<",\"max_initial_backward\":"<<max_initial_back<<",\"max_final_backward\":"<<max_final_back<<",\"max_final_raw\":"<<max_raw<<",\"refined\":"<<refined<<",\"Q43\":[";
        for(int c=0;c<32;++c)js<<(c?",":"")<<q43.err[c];js<<"],\"Q57\":[";for(int c=0;c<32;++c)js<<(c?",":"")<<q57.err[c];js<<"],\"Q79\":[";
        for(int c=0;c<32;++c){if(c)js<<',';if(std::find(trigger.begin(),trigger.end(),c)==trigger.end())js<<"null";else js<<q79.err[c];} js<<"],\"original_gate\":[";
        for(int c=0;c<32;++c) {bool fire=std::find(trigger.begin(),trigger.end(),c)!=trigger.end();bool pass=q43.err[c]<=1e-3&&q57.err[c]<=1e-3&&(!fire||(q79.err[c]<=1e-3&&std::abs(q79.err[c]-q57.err[c])<=5e-5));js<<(c?",":"")<<(pass?"true":"false");}
        js<<"],\"timing_seconds\":{\"assembly_wall\":"<<assembly<<",\"factor_wall\":"<<factor<<",\"solve_wall\":"<<solve<<",\"Q43_wall\":"<<t43<<",\"Q57_wall\":"<<t57<<",\"Q79_wall\":"<<t79<<",\"total_wall\":"<<elapsed(start)<<",\"total_cpu\":"<<(double(std::clock())/CLOCKS_PER_SEC-cpu0)<<"}}\n"; need(bool(js),"terminal write failure"); return 0;
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        if(output_owned&&fs::is_directory(out)&&!fs::exists(out/"native.json")) {std::ofstream f(out/"native.json");if(f)f<<"{\"status\":\"FAILED\",\"error\":\""<<escape(e.what())<<"\"}\n";}
        return 2;
    }
}
