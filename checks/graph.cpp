#include <hnswlib/hnswlib.h>
#include <omp.h>
#include <fstream>
#include <chrono>
#include <iostream>
#include <vector>
#include <sys/resource.h>
#include <cstdint>
using namespace std;
constexpr int D=384, N=1000000, Q=3558, K=5, batch=50000;
const vector<size_t> depths{16,24,32,48,64,96,128,256,512,1024,2048};
template<class T> vector<T> readbuf(string path,size_t n,size_t header=0){
    ifstream in(path,ios::binary|ios::ate);
    if(!in || (size_t)in.tellg()!=header+n*sizeof(T)) throw runtime_error("size "+path);
    in.seekg(header);
    vector<T> buf(n);
    if(!in.read((char*)buf.data(),n*sizeof(T)))throw runtime_error("read "+path);
    return buf;
}
int main(int argc,char**argv) {
    if(argc!=3)return 2;
    int seed=stoi(argv[1]); if(seed!=11 && seed!=23 && seed!=37)return 3;
    string s="s"+to_string(seed);
    omp_set_dynamic(0); omp_set_num_threads(12);
    auto order=readbuf<int32_t>(s+"/order.i32",N);
    auto x=readbuf<float>(string(argv[2])+"/fp32.npy",N*D,128);
    auto q=readbuf<float>(string(argv[2])+"/fp32_q.npy",Q*D,128);
    auto start=chrono::steady_clock::now();
    auto log=[&](string label,int count){
        struct rusage usage;getrusage(RUSAGE_SELF,&usage);
        cout<<s<<" "<<label<<" "<<count<<" elapsed_s "<<chrono::duration<double>(chrono::steady_clock::now()-start).count()<<" peak_KiB "<<usage.ru_maxrss<<endl;
    };
    hnswlib::InnerProductSpace space(D);
    hnswlib::HierarchicalNSW<float> index(&space,N,32,200,seed);
    index.addPoint(&x[order[0]*D],order[0]);
    log("start",1);
    for(int b=0;b<N;b+=batch){
        int lo=max(1,b);
        #pragma omp parallel for schedule(dynamic,1)
        for(int i=lo;i<b+batch;i++){
            int j=order[i];
            index.addPoint(&x[j*D],j);
        }
        if(index.getCurrentElementCount()!=size_t(b+batch))return 4;
        log("built",b+batch);
    }
    vector<int32_t> ids(Q*K);
    ofstream out(s+"/hits.tmp",ios::binary|ios::trunc);
    for(size_t ef: depths){
        index.setEf(ef);
        #pragma omp parallel for schedule(dynamic,8)
        for(int i=0;i<Q;i++){
            auto heap=index.searchKnn(&q[i*D],K);
            if(heap.size()!=K)abort();
            for(int j=K-1;j>=0;j--){
                ids[i*K+j]=int32_t(heap.top().second);
                heap.pop();
            }
        }
        out.write((const char*)ids.data(),ids.size()*sizeof(int32_t));out.flush();
        if(!out)return 5;
        log("searched",ef);
    }
    out.close();if(!out)return 6;
    return rename((s+"/hits.tmp").c_str(),(s+"/hits.i32").c_str())==0?0:7;
}
