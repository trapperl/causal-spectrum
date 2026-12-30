#pragma once
#include "../state.h"

namespace world::grow {

// Sorted by byte. The count before any occupied byte is < 2^24, even
// when the last count brings the row total exactly to 2^24.
struct Row {
private:
    static_assert(UNIT==(1u<<24), "prefix packing requires 24 bits");
    struct Cell {
        uint32_t key, hits;
        unsigned byte() const { return key>>24; }
        uint32_t before() const { return key&(UNIT-1); }
    };
    static_assert(sizeof(Cell)==8, "unexpected count storage");
    std::vector<Cell> cells;
    friend struct Law;

    static size_t capacityFor(size_t count) {
        if(!count) return 0;
        size_t n=1;
        while(n<count) n*=2;
        return n;
    }
    size_t index(unsigned b) const {
        if(b>=256) throw std::out_of_range("byte outside alphabet");
        if(cells.size()==256) return b;
        const uint32_t key=uint32_t(b)<<24;
        return size_t(std::lower_bound(cells.begin(),cells.end(),key,
            [](const Cell& c,uint32_t k){return c.key<k;})-cells.begin());
    }
    void halve() {
        uint32_t prefix=0;
        for(auto& c:cells) {
            c.key=(c.key&0xff000000u)|prefix;
            c.hits=(c.hits+1)/2;
            prefix+=c.hits;
        }
    }
public:
    uint32_t total() const {
        return cells.empty()?0:cells.back().before()+cells.back().hits;
    }
    uint32_t count(unsigned b) const {
        const size_t i=index(b);
        return i<cells.size() && cells[i].byte()==b ? cells[i].hits : 0;
    }
    // Number of observations strictly below b. The right endpoint is 256.
    uint32_t prefix(unsigned b) const {
        if(b==256) return total();
        const size_t i=index(b);
        return i==cells.size()?total():cells[i].before();
    }
    void add(unsigned b) {
        const size_t i=index(b);
        const bool fresh=i==cells.size() || cells[i].byte()!=b;
        // Reserve before touching the counts. After that no operation allocates.
        if(fresh && cells.size()==cells.capacity())
            cells.reserve(capacityFor(cells.size()+1));
        if(total()==UNIT) halve();
        if(fresh) {
            const auto start=i==cells.size()?total():cells[i].before();
            cells.insert(cells.begin()+i,Cell{(uint32_t(b)<<24)|start,1});
        } else {
            ++cells[i].hits;
        }
        for(size_t j=i+1;j<cells.size();++j) ++cells[j].key;
    }
    uint64_t bytes() const { return cells.capacity()*sizeof(Cell); }
    bool equivalent(const Row& r) const {
        // No support is unknown, including when both rows are empty.
        if(cells.empty() || cells.size()!=r.cells.size()) return false;
        const uint64_t n=total(), m=r.total();
        for(size_t i=0;i<cells.size();++i) {
            const Cell &a=cells[i], &b=r.cells[i];
            if(a.byte()!=b.byte() || a.hits*m!=b.hits*n) return false;
        }
        return true;
    }
    void save(std::ostream& out) const {
        write(out,uint16_t(cells.size()));
        for(auto c:cells) {
            write(out,uint8_t(c.byte()));
            write(out,c.hits);
        }
    }
    static Row load(std::istream& in) {
        Row r;
        const auto n=read<uint16_t>(in);
        if(n>256) throw std::runtime_error("oversize grow row");
        r.cells.reserve(capacityFor(n));
        uint32_t sum=0;
        for(unsigned i=0;i<n;++i) {
            const auto b=read<uint8_t>(in);
            const auto hits=read<uint32_t>(in);
            if((i && b<=r.cells.back().byte()) || !hits || hits>UNIT-sum)
                throw std::runtime_error("invalid grow row");
            r.cells.push_back({(uint32_t(b)<<24)|sum,hits});
            sum+=hits;
        }
        return r;
    }
};

// Borrowed path from root to most specific row. Hold rows in place and
// unchanged until the consumer has finished scoring or drawing.
struct Law {
private:
    std::array<const Row*,16> path{};
    unsigned depth=0;
    // For parent prefix P and empirical prefix C, reserve one unit per byte,
    // then apply cumulative integer apportionment to L*C + 8*P.
    // floor((L-256)*x/L) = x - ceil(x/65536). Here x <= 2^48 + 2^27.
    static uint32_t edge(unsigned b,uint32_t C,uint32_t P,uint32_t n) {
        const uint64_t x=uint64_t(UNIT)*C+8ull*P;
        return b+uint32_t((x-((x+65535)>>16))/(n+8));
    }
    uint32_t boundary(unsigned b) const {
        uint32_t P=b*(UNIT/256);
        for(unsigned j=0;j<depth;++j) {
            const auto& r=*path[j];
            P=edge(b,r.prefix(b),P,r.total());
        }
        return P;
    }
public:
    void push(const Row& row) {
        if(!row.total()) return;
        if(depth==path.size()) throw std::length_error("grow law depth");
        path[depth++]=&row;
    }
    uint32_t mass(unsigned b) const {
        if(b>=256) throw std::out_of_range("byte outside alphabet");
        uint32_t lo=b*(UNIT/256), hi=lo+UNIT/256;
        for(unsigned j=0;j<depth;++j) {
            const auto& r=*path[j];
            const size_t i=r.index(b);
            const auto n=r.total();
            if(i==r.cells.size()) {
                lo=edge(b,n,lo,n);
                hi=edge(b+1,n,hi,n);
            } else {
                const auto c=r.cells[i];
                const uint32_t C=c.before();
                lo=edge(b,C,lo,n);
                hi=edge(b+1,C+(c.byte()==b?c.hits:0),hi,n);
            }
        }
        return hi-lo;
    }
    Dist dist() const {
        Dist q=uniform();
        for(unsigned j=0;j<depth;++j) {
            const auto& r=*path[j];
            const auto n=r.total();
            size_t i=0;
            uint32_t C=0,P=0,lo=0;
            for(unsigned b=0;b<256;++b) {
                if(i<r.cells.size() && r.cells[i].byte()==b) C+=r.cells[i++].hits;
                P+=q[b];
                const auto hi=edge(b+1,C,P,n);
                q[b]=hi-lo;
                lo=hi;
            }
        }
        return q;
    }
    uint8_t draw(uint32_t ticket) const {
        if(ticket>=UNIT) throw std::out_of_range("grow law ticket");
        unsigned lo=0, hi=256;
        while(hi-lo>1) {
            const unsigned mid=(lo+hi)/2;
            if(boundary(mid)<=ticket) lo=mid;
            else hi=mid;
        }
        return uint8_t(lo);
    }
};
} // namespace world::grow
