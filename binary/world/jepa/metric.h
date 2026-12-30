#pragma once
#include <algorithm>
#include <cstdint>
#include <ostream>
#include <stdexcept>

namespace world::jepa {

// One independent unit for computing uncertainty is the recording pair.
// Its two assignments share context. A tie counts as half a correct answer.
struct Paired {
private:
    using I=int64_t;
    static constexpr I unit=250000;
    I n=0;
    struct Moments {
        I sum=0,squares=0;
        void push(I x) {sum+=x;squares+=x*x;}
    };
    Moments learned,carry,raw,vsCarry,vsRaw;
    static I floorDiv(I x,I d) {return x/d-(x%d<0);}
    static I nearest(I x,I d) {return x<0?-((-x+d/2)/d):(x+d/2)/d;}
    static I rootUp(I x) {
        I lo=0,hi=I(1)<<30;
        while(lo<hi) {
            I mid=(lo+hi)/2;
            if(mid*mid<x) lo=mid+1;
            else hi=mid;
        }
        return lo;
    }
    void print(std::ostream& out,const char* name,Moments m,bool difference) const {
        const I center=unit*m.sum;
        out<<" "<<name<<"_ppm "<<nearest(center,n);
        if(n<2) return; // no sample variance from a single recording pair
        // Normal interval in ppm. For integer outcomes x_i in [-4,4],
        // D = n sum(x_i^2) - sum(x_i)^2 <= 16 n^2 <= 640000.
        // 1.96 SE = 490000 sqrt(D/(n-1))/n. All products fit signed
        // 64 bits. Round endpoints outward, then intersect with support.
        const I d=n*m.squares-m.sum*m.sum;
        const I radius=rootUp((490000LL*490000*d+n-2)/(n-1));
        const I lower=std::max<I>(difference?-1000000:0,floorDiv(center-radius,n));
        const I upper=std::min<I>(1000000,-floorDiv(-center-radius,n));
        out<<" "<<name<<"_lo_ppm "<<lower<<" "<<name<<"_hi_ppm "<<upper;
    }
public:
    void add(int x,int y,int z) {
        if(x<0 || x>4 || y<0 || y>4 || z<0 || z>4)
            throw std::out_of_range("pair score outside 0..4");
        if(n>=200) throw std::length_error("too many recording pairs");
        ++n;learned.push(x);carry.push(y);raw.push(z);
        vsCarry.push(x-y);vsRaw.push(x-z);
    }
    void report(std::ostream& out,bool haveCarry,bool haveRaw) const {
        out<<"groups "<<n;
        if(!n) return;
        print(out,"learned",learned,false);
        if(haveCarry) print(out,"carry",carry,false);
        if(haveRaw) print(out,"raw",raw,false);
        if(haveCarry) print(out,"learned_minus_carry",vsCarry,true);
        if(haveRaw) print(out,"learned_minus_raw",vsRaw,true);
    }
};
} // namespace world::jepa
