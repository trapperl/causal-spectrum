#pragma once
// Linux. Sequential stream only. The checksum detects accidental corruption.
// The payload parser must independently bound all lengths and allocations.
#include <algorithm>
#include <array>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <istream>
#include <ostream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace world::grow {
namespace checkpoint_detail {
static_assert(sizeof(off_t)>=8,"grow checkpoints require 64-bit offsets");
using Header=std::array<char,12>;
constexpr Header legacy{'C','S','W','O','R','L','D','8',1,0,0,0};
constexpr Header header{'C','S','W','O','R','L','D','8',2,0,0,0};
constexpr uint64_t maxFile=uint64_t(8)<<30;
constexpr size_t trailerSize=16;
constexpr uint64_t maxBody=maxFile-header.size()-trailerSize;
using Buffer=std::array<char,65536>;
using Trailer=std::array<unsigned char,trailerSize>;

[[noreturn]] inline void ioError(const char* message) {
    throw std::system_error(errno,std::generic_category(),message);
}
inline void checkPath(const std::string& path) {
    if(path.empty() || path.size()>=PATH_MAX || path.find('\0')!=std::string::npos)
        throw std::invalid_argument("invalid grow checkpoint path");
}
struct File {
    int fd;
    explicit File(int n):fd(n) { if(fd<0) ioError("open grow checkpoint"); }
    File(const File&)=delete;
    File& operator=(const File&)=delete;
    ~File() { if(fd>=0) ::close(fd); }
    void sync() const {
        while(::fsync(fd)<0) if(errno!=EINTR) ioError("sync grow checkpoint");
    }
    void closeChecked() {
        const int n=fd;
        fd=-1;
        if(::close(n)<0) ioError("close grow checkpoint");
    }
};
inline void writeAll(int fd,const void* data,size_t size) {
    auto p=static_cast<const char*>(data);
    while(size) {
        const auto n=::write(fd,p,size);
        if(n<0 && errno==EINTR) continue;
        if(n<0) ioError("write grow checkpoint");
        if(!n) throw std::runtime_error("short grow checkpoint write");
        p+=n;
        size-=size_t(n);
    }
}
inline void readAll(int fd,void* data,size_t size) {
    auto p=static_cast<char*>(data);
    while(size) {
        const auto n=::read(fd,p,size);
        if(n<0 && errno==EINTR) continue;
        if(n<0) ioError("read grow checkpoint");
        if(!n) throw std::runtime_error("truncated grow checkpoint");
        p+=n;
        size-=size_t(n);
    }
}
inline uint64_t fileSize(int fd) {
    struct stat s{};
    if(::fstat(fd,&s)<0) ioError("stat grow checkpoint");
    if(!S_ISREG(s.st_mode) || s.st_size<0 || uint64_t(s.st_size)>maxFile ||
       uint64_t(s.st_size)<header.size()+trailerSize)
        throw std::runtime_error("invalid grow checkpoint size or type");
    return uint64_t(s.st_size);
}
struct Digest {
    uint64_t hash=14695981039346656037ull;
    explicit Digest(const Header& h=header) { update(h.data(),h.size()); }
    void update(const char* p,size_t size) {
        // FNV-1a modulo 2^64 over header and payload.
        for(size_t i=0;i<size;++i) hash=(hash^uint8_t(p[i]))*1099511628211ull;
    }
    Trailer trailer(uint64_t size) const {
        Trailer t{};
        for(unsigned i=0;i<8;++i) {
            t[i]=uint8_t(size>>(8*i));
            t[8+i]=uint8_t(hash>>(8*i));
        }
        return t;
    }
};
struct Output final:std::streambuf {
    int fd;
    Digest digest;
    uint64_t size=0;
    Buffer buf;
    explicit Output(int n,const Header& h=header):fd(n),digest(h) { setp(buf.data(),buf.data()+buf.size()); }
    int sync() override {
        const size_t len=size_t(pptr()-pbase());
        if(len>maxBody-size) throw std::length_error("grow checkpoint exceeds 8 GiB");
        writeAll(fd,buf.data(),len);
        digest.update(buf.data(),len);
        size+=len;
        setp(buf.data(),buf.data()+buf.size());
        return 0;
    }
    int_type overflow(int_type ch) override {
        sync();
        if(!traits_type::eq_int_type(ch,traits_type::eof())) {
            *pptr()=traits_type::to_char_type(ch);
            pbump(1);
        }
        return traits_type::not_eof(ch);
    }
};
struct Input final:std::streambuf {
    int fd;
    uint64_t remaining;
    Digest digest;
    Buffer buf;
    Input(int n,uint64_t size,const Header& h):fd(n),remaining(size),digest(h) {
        setg(buf.data(),buf.data(),buf.data());
    }
    int_type underflow() override {
        if(gptr()<egptr()) return traits_type::to_int_type(*gptr());
        if(!remaining) return traits_type::eof();
        const size_t len=size_t(std::min<uint64_t>(remaining,buf.size()));
        readAll(fd,buf.data(),len);
        digest.update(buf.data(),len);
        remaining-=len;
        setg(buf.data(),buf.data(),buf.data()+len);
        return traits_type::to_int_type(*gptr());
    }
    bool done() const { return !remaining && gptr()==egptr(); }
};
inline void verifyTail(int fd,const Digest& d,uint64_t size) {
    Trailer t{};
    readAll(fd,t.data(),t.size());
    if(t!=d.trailer(size) || fileSize(fd)!=header.size()+size+t.size())
        throw std::runtime_error("invalid grow checkpoint trailer");
}
inline Header readHeader(int fd,const Header& expected=header) {
    Header h{};
    readAll(fd,h.data(),h.size());
    if(h!=expected && !(expected==header && h==legacy)) throw std::runtime_error("invalid checkpoint header");
    return h;
}
inline Header verify(int fd,uint64_t size,const Header& expected=header) {
    const auto h=readHeader(fd,expected);
    Digest d(h);
    Buffer buf;
    for(uint64_t left=size;left;) {
        const size_t len=size_t(std::min<uint64_t>(left,buf.size()));
        readAll(fd,buf.data(),len);
        d.update(buf.data(),len);
        left-=len;
    }
    verifyTail(fd,d,size);
    return h;
}
} // namespace checkpoint_detail

// Refuse existing names, including dangling symlinks. linkat performs the
// final no-replace test atomically even if another writer won during emit.
template<class F> void saveFile(const std::string& path,F emit,
                               const checkpoint_detail::Header& format=checkpoint_detail::header) {
    using namespace checkpoint_detail;
    checkPath(path);
    const auto slash=path.find_last_of('/');
    const std::string folder=slash==std::string::npos?".":path.substr(0,slash+1);
    const std::string name=slash==std::string::npos?path:path.substr(slash+1);
    if(name.empty() || name=="." || name=="..")
        throw std::invalid_argument("invalid grow checkpoint name");
    File dir(::open(folder.c_str(),O_DIRECTORY|O_RDONLY|O_CLOEXEC));
    struct stat existing{};
    if(!::fstatat(dir.fd,name.c_str(),&existing,AT_SYMLINK_NOFOLLOW))
        throw std::runtime_error("grow checkpoint already exists");
    if(errno!=ENOENT) ioError("check grow checkpoint path");
    std::string temp;
    int fd=-1;
    for(unsigned i=0;i<256;++i) {
        temp=".grow-part-"+std::to_string(::getpid())+"-"+std::to_string(i);
        if(temp==name) continue;
        fd=::openat(dir.fd,temp.c_str(),O_CREAT|O_EXCL|O_WRONLY|O_CLOEXEC|O_NOFOLLOW,0600);
        if(fd>=0 || errno!=EEXIST) break;
    }
    File file(fd);
    try {
        writeAll(fd,format.data(),format.size());
        Output buffer(fd,format);
        std::ostream out(&buffer);
        out.exceptions(std::ios::badbit|std::ios::failbit);
        emit(out);
        out.flush();
        if(!out) throw std::runtime_error("grow checkpoint write failed");
        const auto tail=buffer.digest.trailer(buffer.size);
        writeAll(fd,tail.data(),tail.size());
        file.sync();
        file.closeChecked();
        if(::linkat(dir.fd,temp.c_str(),dir.fd,name.c_str(),0)<0)
            ioError("install grow checkpoint");
    } catch(...) {
        ::unlinkat(dir.fd,temp.c_str(),0);
        throw;
    }
    if(::unlinkat(dir.fd,temp.c_str(),0)<0) ioError("unlink grow checkpoint temporary");
    dir.sync();
}

template<class F> void loadFile(const std::string& path,F consume,
                               const checkpoint_detail::Header& format=checkpoint_detail::header) {
    using namespace checkpoint_detail;
    checkPath(path);
    File file(::open(path.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK|O_NOCTTY));
    const uint64_t size=fileSize(file.fd)-header.size()-trailerSize;
    const auto h=verify(file.fd,size,format);
    if(::lseek(file.fd,0,SEEK_SET)<0) ioError("rewind grow checkpoint");
    if(readHeader(file.fd,format)!=h) throw std::runtime_error("changed checkpoint header");
    Input buffer(file.fd,size,h);
    std::istream in(&buffer);
    in.exceptions(std::ios::badbit);
    // A model reader must distinguish the two layouts. Only current-format
    // payloads can be passed to a reader without a revision parameter.
    if constexpr(std::is_invocable_v<F&,std::istream&,unsigned>) {
        consume(in,unsigned(h[8]));
    } else {
        if(h!=format) throw std::runtime_error("legacy grow checkpoint requires revision reader");
        consume(in);
    }
    if(in.fail() || !buffer.done()) throw std::runtime_error("grow checkpoint payload mismatch");
    verifyTail(file.fd,buffer.digest,size);
    file.closeChecked();
}
} // namespace world::grow
