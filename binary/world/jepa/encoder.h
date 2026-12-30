#pragma once
#include "../io.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <vector>

namespace world::jepa {

using Code=uint32_t;
inline constexpr unsigned dims=32;

// Rows are literal observations. Each recording contributes one column, with
// equal potential mass per available sensor. A recording number is only a
// grouping key. It never supplies a feature or a random seed.
struct Encoder {
private:
    using i64=int64_t;
    using u64=uint64_t;
    using Bytes=std::vector<uint8_t>;
    using Wide=std::array<i64,dims>;
    using Point=std::array<int16_t,dims>;
    static constexpr unsigned stride=256+65536, atoms=6*stride, limit=512;
    static constexpr unsigned phases[3]={1,3,2}, base[4]={0,stride,4*stride,6*stride};
    static constexpr i64 amp=8192, unit=65536, mass=i64(1)<<40;
    static constexpr uint32_t magic=0x31434e45; // ENC1
    static_assert(dims==32 && sizeof(Point)==64);
    // Peak storage in fit: <= 771 MiB for counts, 97 MiB for weighted
    // sums, 25 MiB for the current directions, 4 MiB for degrees and flags.
    struct Column {
        std::vector<uint32_t> count=std::vector<uint32_t>(atoms);
        std::array<uint32_t,3> total{};
        Wide probe{};
        i64 scale(unsigned k) const { return total[k] ? mass/total[k] : 0; }
    };
    struct Split {
        Wide cut{};
        Code active=0;
        unsigned contexts=0,distinct=0,largest=0;
        Code apply(const Wide& x) const {
            Code b=0;
            for(unsigned d=0;d<dims;++d) b|=Code(x[d]>cut[d])<<d;
            return b&active;
        }
        void fit(const std::vector<Wide>& samples) {
            contexts=unsigned(samples.size());
            if(!contexts) return;
            std::vector<i64> v(contexts);
            // Closest balanced split between *distinct* values. Never break a
            // tie by recording ID, and leave constant dimensions disabled.
            for(unsigned d=0;d<dims;++d) {
                for(unsigned j=0;j<contexts;++j) v[j]=samples[j][d];
                std::sort(v.begin(),v.end());
                unsigned best=0;
                for(unsigned j=1;j<contexts;++j) {
                    unsigned balance=std::min(j,contexts-j);
                    if(v[j-1]==v[j] || balance<=best) continue;
                    best=balance;
                    cut[d]=v[j-1]+(v[j]-v[j-1])/2;
                    active|=Code(1)<<d;
                }
            }
            std::map<Code,unsigned> freq;
            for(const auto& x:samples) largest=std::max(largest,++freq[apply(x)]);
            distinct=unsigned(freq.size());
        }
    };
    std::map<uint32_t,Column> columns;
    std::vector<Point> values;
    std::vector<uint8_t> seen;
    std::array<Split,3> splits{};
    unsigned recordings=0,directions=0;
    bool ready=false;

    static void check(bool ok) {
        if(!ok) throw std::runtime_error("invalid shared encoder state");
    }
    static i64 absolute(i64 n) { return n<0?-n:n; }
    // Symmetric nearest rounding, including negative half-way cases.
    static i64 ratio(i64 x,i64 scale,i64 den) {
        const auto m=__int128_t(absolute(x))*scale;
        const auto q=i64((m+den/2)/den);
        return x<0?-q:q;
    }
    static unsigned pairIndex(unsigned offset,unsigned prev,unsigned now) {
        return offset+256+(prev<<8)+now;
    }
    static uint32_t probe(unsigned i) {
        // Deterministic signed starting directions on the atom dictionary.
        // Only their conditional expectations survive the first walk.
        u64 x=u64(i)+0x9e3779b97f4a7c15ull;
        x=(x^(x>>30))*0xbf58476d1ce4e5b9ull;
        x=(x^(x>>27))*0x94d049bb133111ebull;
        return uint32_t(x^(x>>31));
    }
    // Evaluate D_c^-1 M^T. At most three balanced channels of mass <=2^40,
    // each multiplied by a coordinate of magnitude <=2^13. Retain ten
    // fractional bits for centering before integer orthogonalization.
    void toContexts() {
        for(auto& entry:columns) {
            auto& col=entry.second;
            i64 weight=0;
            Wide sums{};
            for(unsigned k=0;k<3;++k) if(col.total[k]) {
                const auto w=col.scale(k);
                weight+=w*col.total[k];
                for(unsigned a=base[k];a<base[k+1];++a) if(col.count[a]) {
                    const auto m=w*col.count[a];
                    for(unsigned d=0;d<dims;++d) sums[d]+=m*values[a][d];
                }
            }
            for(unsigned d=0;d<dims;++d) col.probe[d]=ratio(sums[d],1024,weight);
        }
        // Remove the constant direction. Subtract earlier projections twice
        // to prevent one high-variance direction taking every bit. Empty or
        // numerically dependent probes stay zero, never replaced by raw IDs.
        directions=0;
        for(unsigned d=0;d<dims;++d) {
            auto center=[&]() {
                i64 sum=0,peak=0;
                for(const auto& e:columns) sum+=e.second.probe[d];
                i64 mean=ratio(sum,1,recordings);
                for(auto& e:columns) {
                    auto& x=e.second.probe[d]; x-=mean;
                    peak=std::max(peak,absolute(x));
                }
                return peak;
            };
            const auto initial=center();
            for(unsigned pass=0;pass<2;++pass) {
                for(unsigned j=0;j<d;++j) {
                    i64 dot=0,norm=0;
                    for(const auto& e:columns) {
                        const auto& v=e.second.probe;
                        dot+=v[d]*v[j];norm+=v[j]*v[j];
                    }
                    if(!norm) continue;
                    for(auto& e:columns) {
                        auto& v=e.second.probe;
                        v[d]-=ratio(v[j]*dot,1,norm);
                    }
                }
                center();
            }
            auto peak=center();
            const bool keep=peak && peak*1024>initial && directions+1<recordings;
            directions+=keep;
            for(auto& e:columns) {
                auto& x=e.second.probe[d];
                x=keep?ratio(x,amp,peak):0;
            }
        }
    }
    // Evaluate D_r^-1 M. At most 512 * 2^40 * 8192 = 2^62 per sum.
    // No per-edge division, so proportional rows have identical projections.
    void toAtoms() {
        std::vector<Wide> sums(atoms);
        std::vector<i64> degree(atoms);
        for(const auto& entry:columns) {
            const auto& col=entry.second;
            for(unsigned k=0;k<3;++k) if(col.total[k]) {
                const auto w=col.scale(k);
                for(unsigned a=base[k];a<base[k+1];++a) if(col.count[a]) {
                    const auto m=w*col.count[a];
                    degree[a]+=m;
                    for(unsigned d=0;d<dims;++d) sums[a][d]+=m*col.probe[d];
                }
            }
        }
        for(unsigned a=0;a<atoms;++a) {
            seen[a]=degree[a]!=0;
            for(unsigned d=0;d<dims;++d)
                values[a][d]=degree[a]?int16_t(ratio(sums[a][d],1,degree[a])):0;
        }
    }
    static Wide average(Wide sum,i64 n) {
        for(auto& v:sum) v=ratio(v,unit,n);
        return sum;
    }
    void splitCodes() {
        for(unsigned k=0;k<3;++k) {
            std::vector<Wide> samples;
            for(const auto& entry:columns) {
                const auto& col=entry.second;
                if(!col.total[k]) continue;
                Wide sum{};
                for(unsigned a=base[k];a<base[k+1];++a) if(col.count[a])
                    for(unsigned d=0;d<dims;++d) sum[d]+=i64(col.count[a])*values[a][d];
                samples.push_back(average(sum,col.total[k]));
            }
            splits[k].fit(samples);
        }
    }
    unsigned occupied(unsigned k) const {
        return unsigned(std::count(seen.begin()+base[k],seen.begin()+base[k+1],uint8_t(1)));
    }
public:
    void add(unsigned kind,const Bytes& bytes,uint32_t context) {
        check(!ready && kind<3 && bytes.size()<=UINT32_MAX/2u);
        if(bytes.empty()) return;
        check(columns.size()<limit || columns.count(context));
        auto& col=columns[context];
        auto count=uint32_t(2*bytes.size()-1);
        check(col.total[kind]<=UINT32_MAX-count);
        col.total[kind]+=count;
        unsigned offset=base[kind];
        for(size_t j=0;j<bytes.size();++j) {
            ++col.count[offset+bytes[j]];
            if(j) ++col.count[pairIndex(offset,bytes[j-1],bytes[j])];
            offset+=stride;
            if(offset==base[kind+1]) offset=base[kind];
        }
    }
    void fit() {
        check(!ready && !columns.empty());
        recordings=unsigned(columns.size());
        values.resize(atoms);seen.resize(atoms);
        for(unsigned a=0;a<atoms;++a) {
            auto seed=probe(a);
            for(unsigned d=0;d<dims;++d) values[a][d]=((seed>>d)&1)?amp:-amp;
        }
        for(unsigned round=0;round<2;++round) {
            toContexts();
            toAtoms();
        }
        splitCodes();
        columns.clear();
        ready=true;
    }
    // Number of input positions with a known phase-specific single byte.
    uint32_t supported(unsigned kind,const Bytes& bytes) const {
        check(ready && kind<3 && bytes.size()<=UINT32_MAX);
        unsigned offset=base[kind];
        uint32_t known=0;
        for(auto b:bytes) {
            known+=seen[offset+b];
            offset+=stride;
            if(offset==base[kind+1]) offset=base[kind];
        }
        return known;
    }
    Code encode(unsigned kind,const Bytes& bytes) const {
        check(ready && kind<3 && bytes.size()<=UINT32_MAX);
        Wide sum{};
        i64 n=0;
        unsigned offset=base[kind];
        // Unobserved rows have zero vectors and zero weight. An unseen pair
        // therefore falls back to its single. No pairs cross packet boundaries.
        for(size_t j=0;j<bytes.size();) {
            std::array<int32_t,dims> local{}; // <=2*32768*8192
            const size_t end=std::min(bytes.size(),j+32768);
            for(;j<end;++j) {
                unsigned s=offset+bytes[j];
                n+=seen[s];
                for(unsigned d=0;d<dims;++d) local[d]+=values[s][d];
                if(j) {
                    unsigned p=pairIndex(offset,bytes[j-1],bytes[j]);
                    n+=seen[p];
                    for(unsigned d=0;d<dims;++d) local[d]+=values[p][d];
                }
                offset+=stride;
                if(offset==base[kind+1]) offset=base[kind];
            }
            for(unsigned d=0;d<dims;++d) sum[d]+=local[d];
        }
        return n?splits[kind].apply(average(sum,n)):0;
    }
    void info(std::ostream& out) const {
        check(ready);
        out<<"encoder_contexts "<<recordings<<" directions "<<directions<<"\n";
        for(unsigned k=0;k<3;++k) {
            const auto& s=splits[k];
            out<<"encoder_kind "<<"TIS"[k]<<" contexts "<<s.contexts
               <<" atoms "<<occupied(k)<<" active_bits "<<__builtin_popcount(s.active)
               <<" distinct_codes "<<s.distinct<<" largest_count "<<s.largest
               <<" collapsed "<<(s.distinct<2)<<"\n";
        }
    }
    // Only the fitted atom vectors, thresholds and aggregate counts survive.
    // Sorted exact indices avoid serializing IDs, examples or count matrices.
    void save(std::ostream& out) const {
        check(ready);
        write(out,magic);write(out,uint32_t(recordings));write(out,uint32_t(directions));
        for(unsigned k=0;k<3;++k) {
            const auto& s=splits[k];
            write(out,uint32_t(s.contexts));write(out,uint32_t(s.distinct));
            write(out,uint32_t(s.largest));write(out,s.active);
            for(auto x:s.cut) write(out,uint32_t(x+amp*unit));
            write(out,uint32_t(occupied(k)));
            for(unsigned a=base[k];a<base[k+1];++a) if(seen[a]) {
                write(out,uint32_t(a));
                for(auto x:values[a]) write(out,uint16_t(x+amp));
            }
        }
    }
    void load(std::istream& in) {
        check(!ready && columns.empty() && read<uint32_t>(in)==magic);
        recordings=read<uint32_t>(in);directions=read<uint32_t>(in);
        check(recordings && recordings<=limit && directions<=dims && directions<recordings);
        values.assign(atoms,Point{});seen.assign(atoms,0);
        for(unsigned k=0;k<3;++k) {
            auto& s=splits[k];
            s.contexts=read<uint32_t>(in);s.distinct=read<uint32_t>(in);
            s.largest=read<uint32_t>(in);s.active=read<Code>(in);
            check(s.contexts<=recordings && s.distinct<=s.contexts && s.largest<=s.contexts &&
                  (s.distinct>1)==bool(s.active) && unsigned(__builtin_popcount(s.active))<=directions);
            for(auto& x:s.cut) {
                x=i64(read<uint32_t>(in))-amp*unit;
                check(absolute(x)<=amp*unit);
            }
            auto n=read<uint32_t>(in);
            check(n<=base[k+1]-base[k] && bool(n)==bool(s.contexts) &&
                  bool(n)==bool(s.largest) && bool(n)==bool(s.distinct));
            unsigned next=base[k];
            for(unsigned j=0;j<n;++j) {
                auto a=read<uint32_t>(in);
                check(a>=next && a<base[k+1]);
                next=a+1; seen[a]=1;
                for(auto& x:values[a]) {
                    i64 v=i64(read<uint16_t>(in))-amp;
                    check(absolute(v)<=amp);
                    x=int16_t(v);
                }
            }
        }
        ready=true;
    }
};
} // namespace world::jepa
