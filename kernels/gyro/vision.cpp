// The panel uses Strata's --serve file protocol. Keep v9 text kernels and
// use the production CPU Pixtral implementation for its image file requests.
#include "nc_mmproj.hpp"
#include "ncx_vision_cpu.hpp"
#include "ncx_vision.hpp"
#include "ncx_pack.hpp"
#include <list>
#include <fstream>
#include <memory>
#include <cstring>
namespace strata::nemochonk {
struct NcMmprojEncoder::PersistentCuda {
    ncxv::CpuVision cpu;
    std::vector<uint16_t> br;
    struct Picture { NcImageHash key; PictureRef ref; };
    // Budget covers all 250k rows in a single request, allocated on demand.
    static constexpr size_t budget = 1536ull * 1024 * 1024;
    size_t bytes = 0;
    std::list<Picture> cache;
};
NcMmprojEncoder::~NcMmprojEncoder(){unload();}
void NcMmprojEncoder::unload_locked(){
    loaded_.store(false); delete cuda_ctx_; cuda_ctx_=nullptr;
}
void NcMmprojEncoder::unload(){std::lock_guard<std::mutex> l(gpu_mu_);unload_locked();}
bool NcMmprojEncoder::load(const std::string& path,int,std::string& err){
    std::lock_guard<std::mutex> l(gpu_mu_);unload_locked();
    auto ctx=std::make_unique<PersistentCuda>();
    const char* model=std::getenv("GYRO_GGUF");
    NcGgufDir dir;
    if(!model || !dir.open(model,err))return false;
    auto t=dir.find("token_embd.weight");
    if(!t){err="Missing token embeddings";return false;}
    const size_t rb=nc_qtype_row_bytes(t->qtype,3072);
    std::vector<uint8_t> row(rb);
    std::vector<float> f(3072);
    if(!rb || !dir.read_slice("token_embd.weight",12*rb,row.data(),rb,err) ||
       !nc_dq::dequant_row_f32(t->qtype,row.data(),f.data(),3072))return false;
    for(float a:f) ctx->br.push_back(nc_dq::f32_to_bf16_rn(a));
    ncx::Pack pack;
    ctx->cpu.threads=24;ctx->cpu.round_bf16=false;
    if(!pack.open(path,err)||!ctx->cpu.load(pack,err))return false;
    std::fprintf(stderr,"[gyro9] Vision %s 24 threads FP32, cache=LRU-1536MiB, %zu bytes\n",ncx_vision_cpu_isa(),ctx->cpu.ram_bytes());
    cuda_ctx_=ctx.release();loaded_.store(true);
    return true;
}
bool NcMmprojEncoder::encode_image_file(const std::string& path,std::vector<uint16_t>& out,int& n,std::string& err)const{
    PictureRef pic;
    if(!encode_picture(path,pic,err))return false;
    out=pic->rows;
    n=(int)(out.size()/3072);
    return true;
}
bool NcMmprojEncoder::encode_picture(const std::string& path,PictureRef& pic,std::string& err)const{
    std::lock_guard<std::mutex> l(gpu_mu_);
    if(!cuda_ctx_){err="Vision unavailable";return false;}
    auto& ctx=*cuda_ctx_;
    std::ifstream in(path,std::ios::binary|std::ios::ate);
    auto len=in.tellg();
    if(len<=0 || len>64*1024*1024){err="Invalid image length";return false;}
    std::vector<uint8_t> raw((size_t)len);in.seekg(0);
    if(!in.read((char*)raw.data(),len)){err="Cannot read image";return false;}
    auto key=nc_sha256(raw.data(),raw.size());
    for(auto it=ctx.cache.begin(); it!=ctx.cache.end(); ++it) if(it->key==key){
        pic=it->ref;
        ctx.cache.splice(ctx.cache.end(),ctx.cache,it);
        std::fprintf(stderr,"[gyro9] Vision cache hit (%zu entries)\n",ctx.cache.size());
        return true;
    }
    int h=0,w=0;std::vector<float> x;
    if(!ncx_load_image_rgb(path,0,0,x,&h,&w,1540)||h<28||w<28||h%28||w%28){
        err="Invalid picture";return false;
    }
    double ms[4]={};std::vector<uint16_t> y;
    if(!ctx.cpu.encode(x.data(),h,w,y,ms,err))return false;
    int gh=h/28,gw=w/28;
    if(y.size()!=(size_t)gh*gw*3072){err="Bad Pixtral shape";return false;}
    auto fresh=std::make_shared<PanelPicture>();
    auto& out=fresh->rows;
    const int n=gh*(gw+1)-1;
    out.clear();out.reserve((size_t)n*3072);
    for(int i=0;i<gh;i++){
        auto r=y.begin()+i*gw*3072;
        out.insert(out.end(),r,r+gw*3072);
        if(i+1<gh)out.insert(out.end(),ctx.br.begin(),ctx.br.end());
    }
    // nc_main adds the final IMG_END directly.
    const size_t size=out.size()*sizeof(uint16_t);
    fresh->digest=nc_sha256(reinterpret_cast<const uint8_t*>(out.data()),size);
    pic=fresh;
    if(size<=ctx.budget){
        while(!ctx.cache.empty() && ctx.bytes+size>ctx.budget){
            ctx.bytes-=ctx.cache.front().ref->rows.size()*sizeof(uint16_t);
            ctx.cache.pop_front();
        }
        ctx.cache.push_back({key,pic});
        ctx.bytes+=size;
    }
    fprintf(stderr,"[gyro9] Vision %dx%d %.1f ms, %d rows\n",w,h,ms[3],n);
    return true;
}
// Only the local Python Strata server should supply decoded attachment paths.
bool NcMmprojEncoder::probe_image_bytes(const uint8_t*,size_t,int&,std::string& err)const{err="Use --serve";return false;}
bool NcMmprojEncoder::encode_image_bytes(const uint8_t*,size_t,std::vector<uint16_t>&,int&,std::string& err,bool*)const{err="Use --serve";return false;}
bool NcMmprojEncoder::encode_image_url(const std::string&,std::vector<uint16_t>&,int&,std::string& err)const{err="Use --serve";return false;}
}
