// Native sparse postprocessing. C ABI used by runtime/compact.py.
// Output rows: center xyz, dimensions xyz, yaw, probability, class.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>
#ifdef __aarch64__
#include <arm_neon.h>
#endif

namespace {
struct Point { float x,y; };
Point operator-(Point a,Point b) {return {a.x-b.x,a.y-b.y};}
float cross(Point a,Point b) {return a.x*b.y-a.y*b.x;}
using Row=std::array<float,9>;
struct Box {
    Row row;
    Point corners[4];
    float rx,ry;
    explicit Box(Row r):row(r) {
        const float c=std::cos(r[6]),s=std::sin(r[6]);
        float a=r[3]*0.5f,b=r[4]*0.5f;
        rx=std::abs(c*a)+std::abs(s*b);
        ry=std::abs(s*a)+std::abs(c*b);
        for (int i=0;i<4;i++) {
            float x=i==1||i==2?a:-a, y=i>=2?b:-b;
            corners[i]={r[0]+x*c-y*s,r[1]+x*s+y*c};
        }
    }
};

float intersection(const Box& a,const Box& b) {
    const Row& u=a.row; const Row& v=b.row;
    if (std::abs(u[0]-v[0])>=a.rx+b.rx || std::abs(u[1]-v[1])>=a.ry+b.ry) return 0;
    if (u[6]==0 && v[6]==0)
        return (std::min(u[0]+a.rx,v[0]+b.rx)-std::max(u[0]-a.rx,v[0]-b.rx)) *
               (std::min(u[1]+a.ry,v[1]+b.ry)-std::max(u[1]-a.ry,v[1]-b.ry));
    // Clip one CCW rectangle against the four half planes of the other.
    Point p[16], q[16];
    std::copy_n(a.corners,4,p);
    int n=4;
    for (int k=0;k<4 && n>2;k++) {
        Point o=b.corners[k],edge=b.corners[(k+1)%4]-o;
        int m=0;
        for (int i=0;i<n;i++) {
            Point from=p[i],to=p[(i+1)%n];
            float f=cross(edge,from-o),t=cross(edge,to-o);
            if (f>=0) q[m++]=from;
            if ((f>=0)!=(t>=0)) {
                float z=f/(f-t);
                q[m++]={from.x+z*(to.x-from.x),from.y+z*(to.y-from.y)};
            }
        }
        std::copy_n(q,m,p);
        n=m;
    }
    float twice=0;
    for (int i=2;i<n;i++) twice+=cross(p[i-1]-p[0],p[i]-p[0]);
    return std::abs(twice)*0.5f;
}
float sigmoid(float x) {return 1.f/(1.f+std::exp(-x));}
void scale8(const int8_t* in,float scale,float* out) {
#ifdef __aarch64__
    int16x8_t v=vmovl_s8(vld1_s8(in));
    vst1q_f32(out,vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))),scale));
    vst1q_f32(out+4,vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(v))),scale));
#else
    for(int i=0;i<8;i++) out[i]=in[i]*scale;
#endif
}
float expectation(const int8_t* p,float scale) {
    float f[16]; scale8(p,scale,f); scale8(p+8,scale,f+8);
    float max=*std::max_element(f,f+16),sum=0,num=0;
    for(int i=0;i<16;i++) {float e=std::exp(f[i]-max);sum+=e;num+=i*e;}
    return num/sum;
}

// Layout is mirrored by compact.py. Grid is (origin_x, origin_y, step_x, step_y).
struct Head {
    int32_t kind,mode,scores,pay,bytes,width,height,first_class;
    // Keep the original descriptor stride for existing ctypes clients.
    float scale,reg,reserved,stride,grid[4],anchors[3][5],padding[16];
};
// The native entry point can also be called without the Python descriptor checks.
bool valid_layout(const Head& h) {
    if (h.bytes < 16 || h.bytes % 16 || h.scores < 1 || h.scores > 128) return false;
    if (h.kind == 0)
        return h.mode == 0 && h.scores == 1 && h.pay == 6 && h.bytes == 16;
    if (h.kind == 1) {
        if (h.pay != 64) return false;
    } else if (h.kind == 2) {
        if (h.pay < 8 || h.pay > 11) return false;
    } else return false;
    if (h.mode == 0) return h.bytes == 16 && h.scores + h.pay <= 12;
    return h.mode == 1 && h.bytes == 16 * (1 + (h.scores+15)/16 + (h.pay+15)/16);
}

struct Record {
    const Head* h;
    const int8_t *scores,*reg;
    int id,y,x,a;
};
uint32_t key(int h,int y,int x) {return unsigned(h)<<20 | unsigned(y)<<10 | unsigned(x);}
Row decode(const Record& r,float score,int cls) {
    const auto& h=*r.h;
    const auto p=r.reg;
    float x=h.grid[0]+r.x*h.grid[2],y=h.grid[1]+r.y*h.grid[3];
    Row box{0,0,0,0,0,0,0,score,float(cls+h.first_class)};
    if (h.kind==0) {
        // YOLOv5 single-class anchors. Native layout tx,ty,tw,th,obj,cls.
        auto s=[&](int i){return sigmoid(p[i]*h.scale)*2;};
        box[0]=(r.x+s(0)-.5f)*h.stride;
        box[1]=(r.y+s(1)-.5f)*h.stride;
        box[3]=s(2)*s(2)*h.anchors[r.a][0];
        box[4]=s(3)*s(3)*h.anchors[r.a][1];
    } else if (h.kind==1) {
        float l=expectation(p,h.reg),t=expectation(p+16,h.reg);
        float right=expectation(p+32,h.reg),b=expectation(p+48,h.reg);
        box[0]=(r.x+.5f+(right-l)*.5f)*h.stride;
        box[1]=(r.y+.5f+(b-t)*.5f)*h.stride;
        box[3]=(l+right)*h.stride;
        box[4]=(t+b)*h.stride;
    } else if (h.kind==2) {
        float f[8]; scale8(p,h.reg,f);
        box[0]=x+f[0]*h.grid[2]; box[1]=y+f[1]*h.grid[3]; box[2]=f[2];
        for(int j=0;j<3;j++) box[3+j]=std::exp(f[3+j]);
        box[6]=std::atan2(f[6],f[7]);
    }
    return box;
}

int suppress_boxes(std::vector<Box>& boxes,float iou,int agnostic,int topk,int max_det,float* out) {
    std::stable_sort(boxes.begin(),boxes.end(),[](const Box& a,const Box& b){return a.row[7]>b.row[7];});
    if (boxes.size()>size_t(topk)) boxes.erase(boxes.begin()+topk,boxes.end());
    std::vector<const Box*> kept;
    for(const Box& a:boxes) {
        bool suppress=false;
        for(auto b:kept) {
            if(!agnostic && a.row[8]!=b->row[8]) continue;
            float area=intersection(a,*b);
            if(area>iou*(a.row[3]*a.row[4]+b->row[3]*b->row[4]-area+1e-6f)) {suppress=true;break;}
        }
        if(!suppress) {
            std::copy_n(a.row.begin(),9,out+9*kept.size());
            kept.push_back(&a);
            if(int(kept.size())==max_det) break;
        }
    }
    return int(kept.size());
}
}  // namespace

extern "C" int anf_postprocess(const int8_t* buf,int size,const Head* heads,int nh,
                                float conf,float iou,int multi,int agnostic,int topk,
                                int max_det,float* out) try {
    if (size<0 || size%16 || nh<1 || nh>8 || topk<1 || max_det<1) return -1;
    if (!heads || (size && (!buf || !out))) return -1;
    for (int i = 0; i < nh; ++i)
        if (!valid_layout(heads[i])) return -3;
    std::vector<Record> records;
    std::unordered_map<uint32_t,const int8_t*> heat;
    for(int pos=0;pos<size;) {
        auto p=buf+pos;
        uint32_t header;
        std::memcpy(&header,p,4);
        int id=(header>>27)&7, a=(header>>20)&7, y=header&1023, x=(header>>10)&1023;
        if (id>=nh || (header&0x07800000u)) return -2;
        auto& h=heads[id];
        if (h.mode!=int(header>>30) || h.bytes>size-pos || x>=h.width || y>=h.height ||
            a>=(h.kind==0?3:1)) return -3;
        const int8_t* sc=p+(h.mode==1?16:4);
        const int8_t* reg=sc+(h.mode==1?((h.scores+15)/16)*16:h.scores);
        if (h.kind==0) {reg=p+4;sc=p+9;}
        if (h.kind==2) heat[key(id,y,x)]=sc;
        records.push_back({&h,sc,reg,id,y,x,a});
        pos+=h.bytes;
    }
    std::vector<Box> boxes;
    for(const auto& r:records) {
        const Head& h=*r.h;
        int n=h.kind==0?1:h.scores;
        bool all=h.kind==2 || multi;
        int start=all?0:int(std::max_element(r.scores,r.scores+n)-r.scores);
        for(int c=start;c<(all?n:start+1);c++) {
            float prob=sigmoid(r.scores[c]*h.scale);
            if(h.kind==0) prob*=sigmoid(r.reg[4]*h.scale);
            if(prob<conf) continue;
            if(h.kind==2) {
                bool peak=true;
                for(int dy=-1;dy<=1 && peak;dy++) for(int dx=-1;dx<=1;dx++) {
                    int y=r.y+dy,x=r.x+dx;
                    if(x<0 || x>=h.width || y<0 || y>=h.height) continue;
                    auto it=heat.find(key(r.id,y,x));
                    if(it!=heat.end() && it->second[c]>r.scores[c]) {peak=false;break;}
                }
                if(!peak) continue;
            }
            boxes.emplace_back(decode(r,prob,c));
        }
    }
    return suppress_boxes(boxes,iou,agnostic,topk,max_det,out);
} catch (...) {return -4;}
