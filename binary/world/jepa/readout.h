#pragma once
#include "../state.h"
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace world::jepa {

// Optional decoder of *already predicted* target bits. No reference to the
// encoder or predictor, no shared training state, no byte-loss feedback.
struct Readout {
private:
    using u32=uint32_t;
    using i64=int64_t;
    using u64=uint64_t;
    using Hist=std::array<u32,256>;
    static constexpr unsigned phases[3]={1,3,2},offset[3]={0,1,4},bits=32;
    static constexpr u32 magic=0x31445243,one=65536,extra=7;
    static constexpr u32 grid=(UNIT-256)<<extra;
    static_assert(UNIT==(1u<<24) && grid<INT32_MAX);
    static void check(bool ok) {
        if(!ok) throw std::runtime_error("invalid latent readout");
    }
    // P(byte | bit=0) uses the complement of the positive counts.
    // Even 647,511 full 32x32 RGB frames give <2^30 bytes per lane.
    struct Row {
        Hist bins{};
        u32 total=0;
        void add(const Row& x) {
            total+=x.total;
            for(unsigned b=0;b<256;++b) bins[b]+=x.bins[b];
        }
        void save(std::ostream& out) const {
            for(auto c:bins) write(out,c);
        }
        void load(std::istream& in,const Row* maximum=nullptr) {
            total=0;
            for(unsigned b=0;b<256;++b) {
                auto v=read<u32>(in);
                check(v<=UINT32_MAX-total && (!maximum || v<=maximum->bins[b]));
                bins[b]=v;
                total+=v;
            }
        }
    };
    struct Lane {
        Row all;
        std::array<Row,bits> ones;
        // Cache the all-zero forecast and bitwise CDF differences once.
        mutable bool valid=false;
        mutable std::array<i64,256> base{};
        mutable std::array<std::array<int32_t,256>,bits> delta{};
        static i64 cdf(u32 count,u32 n,i64 fallback) {
            return n?i64(u64(count)*grid/n):fallback;
        }
        void prepare() const {
            if(valid) return;
            base.fill(0);
            for(unsigned j=0;j<bits;++j) {
                const auto& pos=ones[j];
                u32 total=0,yes=0;
                for(unsigned b=0;b<256;++b) {
                    total+=all.bins[b]; yes+=pos.bins[b];
                    auto marginal=cdf(total,all.total,(b+1)*(grid/256));
                    auto zero=cdf(total-yes,all.total-pos.total,marginal);
                    auto first=cdf(yes,pos.total,marginal);
                    base[b]+=zero*one;
                    delta[j][b]=int32_t(first-zero);
                }
            }
            valid=true;
        }
    };
    std::vector<Lane> lanes=std::vector<Lane>(6);
public:
    void add(unsigned kind,u32 targetCode,const std::vector<uint8_t>& targetPacket) {
        check(kind<3 && targetPacket.size()<=UINT32_MAX);
        std::array<Row,3> packet{};
        unsigned i=0;
        for(auto x:targetPacket) {
            ++packet[i].bins[x];++packet[i].total;
            if(++i==phases[kind]) i=0;
        }
        for(i=0;i<phases[kind];++i)
            check(packet[i].total<=UINT32_MAX-lanes[offset[kind]+i].all.total);
        for(i=0;i<phases[kind];++i) {
            auto& lane=lanes[offset[kind]+i];
            lane.all.add(packet[i]);
            for(u32 code=targetCode;code;code&=code-1)
                lane.ones[__builtin_ctz(code)].add(packet[i]);
            lane.valid=false;
        }
    }
    Dist law(unsigned kind,unsigned phase,const std::array<u32,bits>& q) const {
        check(kind<3 && phase<phases[kind]);
        const auto& lane=lanes[offset[kind]+phase];
        lane.prepare();
        auto sums=lane.base;
        for(unsigned j=0;j<bits;++j) {
            check(q[j]<=one);
            if(!q[j]) continue;
            const auto& d=lane.delta[j];
            for(unsigned b=0;b<256;++b) sums[b]+=i64(q[j])*d[b];
        }
        // Each boundary is the mean of 32 convex mixtures at Q16 precision.
        // Keep seven guard bits and truncate only the final cumulative sum.
        // Largest intermediate <= 32 * 65536 * grid < 2^52.
        Dist result{};
        u32 lo=0;
        for(unsigned b=0;b<256;++b) {
            u32 hi=b+1+u32(sums[b]>>(extra+16+5));
            result[b]=hi-lo;
            lo=hi;
        }
        return result;
    }
    void save(std::ostream& out) const {
        write(out,magic);
        for(const auto& lane:lanes) {
            lane.all.save(out);
            for(const auto& row:lane.ones) row.save(out);
        }
    }
    void load(std::istream& in) {
        check(read<u32>(in)==magic);
        std::vector<Lane> next(6);
        for(auto& lane:next) {
            lane.all.load(in);
            for(auto& row:lane.ones) row.load(in,&lane.all);
        }
        lanes.swap(next);
    }
};
} // namespace world::jepa
