#pragma once
#include <istream>
#include <ostream>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace world {
template<class T> inline void write(std::ostream& out, const T& x) {
    static_assert(std::is_integral<T>::value && std::is_unsigned<T>::value,"unsigned integer");
    unsigned char b[sizeof(T)];
    for (size_t k=0; k<sizeof(T); ++k) b[k]=static_cast<unsigned char>(x>>(8*k));
    out.write(reinterpret_cast<const char*>(b),sizeof(T));
    if (!out) throw std::runtime_error("world checkpoint write failed");
}
template<class T> inline T read(std::istream& in) {
    static_assert(std::is_integral<T>::value && std::is_unsigned<T>::value,"unsigned integer");
    unsigned char b[sizeof(T)];
    in.read(reinterpret_cast<char*>(b),sizeof(T));
    if (!in) throw std::runtime_error("world checkpoint truncated");
    T v=0;
    for(size_t k=0;k<sizeof(T);++k) v |= T(b[k])<<(8*k);
    return v;
}
inline void count(std::ostream& out,size_t n){ write(out,uint64_t(n)); }
inline size_t sizeOf(std::istream& in,uint64_t max){
    uint64_t n=read<uint64_t>(in);
    if(n>max || n>SIZE_MAX) throw std::runtime_error("invalid world count");
    return size_t(n);
}
} // namespace world
